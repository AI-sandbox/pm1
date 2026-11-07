from typing import List, Tuple

import torch.nn as nn
import torch as t
import torch.nn.functional as F
from dataclasses import dataclass

from jaxtyping import Float

@dataclass
class ImgDecoderConfig:
    d_model: int = 768
    d_img: int = 224 ####299
    patch: int = 16
    seq_img: int = 2
    token_to_img_idx: List[int] | None = None

    d_dec: int = 512
    depth: int = 6
    n_heads: int = 8
    mlp_ratio: float = 4.0
    dropout: float = 0.0
    refine: bool = True
    refine_ch: int = 64
    refine_blocks: int = 2

class ResBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.gn1 = nn.GroupNorm(8, ch)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1)
        self.gn2 = nn.GroupNorm(8, ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: t.Tensor) -> t.Tensor:
        h = self.act(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return self.act(x + h)

class ImgDecoder(nn.Module):
    def __init__(self, cfg: ImgDecoderConfig):
        super().__init__()
        self.cfg = cfg
        self.tokens_per_img = 1
        self.input_grid = 1
        if cfg.token_to_img_idx is None:
            self.register_buffer("token_to_img_idx", None, persistent=False)
        else:
            token_to_img_idx = t.as_tensor(cfg.token_to_img_idx, dtype=t.long)
            if token_to_img_idx.ndim != 1:
                raise ValueError(f"token_to_img_idx must be 1D, got shape {tuple(token_to_img_idx.shape)}")
            if token_to_img_idx.numel() == 0:
                raise ValueError("token_to_img_idx must not be empty")
            if token_to_img_idx.min().item() < 0 or token_to_img_idx.max().item() >= cfg.seq_img:
                raise ValueError(
                    f"token_to_img_idx values must be in [0, {cfg.seq_img}), got "
                    f"[{token_to_img_idx.min().item()}, {token_to_img_idx.max().item()}]"
                )
            counts = t.bincount(token_to_img_idx, minlength=cfg.seq_img)
            if (counts <= 0).any():
                raise ValueError("Each reconstructed image slot must receive at least one token")
            if not t.equal(counts, counts.new_full((cfg.seq_img,), int(counts[0].item()))):
                raise ValueError(
                    "Grouped image decoding expects the same number of tokens for each image slot"
                )
            self.tokens_per_img = int(counts[0].item())
            grid = int(round(self.tokens_per_img ** 0.5))
            if grid * grid != self.tokens_per_img:
                raise ValueError(
                    f"Grouped image decoding requires square token grids, got {self.tokens_per_img} tokens per image"
                )
            self.input_grid = grid
            self.register_buffer("token_to_img_idx", token_to_img_idx, persistent=False)

        assert cfg.d_img % cfg.patch == 0, "img_size must be divisible by patch"
        self.grid = cfg.d_img // cfg.patch
        self.n_patches = self.grid * self.grid
        self.patch_dim = 3 * cfg.patch * cfg.patch

        # project per-image embedding to decoder width
        self.to_dec = nn.Linear(cfg.d_model, cfg.d_dec)

        # learned pos emb for patch tokens
        self.pos = nn.Parameter(t.zeros(1, self.n_patches, cfg.d_dec))
        nn.init.trunc_normal_(self.pos, std=0.02)

        # transformer decoder over patch tokens (batch_first=True keeps shapes sane)
        layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_dec,
            nhead=cfg.n_heads,
            dim_feedforward=int(cfg.d_dec * cfg.mlp_ratio),
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=cfg.depth)
        self.norm = nn.LayerNorm(cfg.d_dec)

        # patch -> pixels
        self.to_pixels = nn.Linear(cfg.d_dec, self.patch_dim)

        # optional conv refine in pixel space
        if cfg.refine:
            ch = cfg.refine_ch
            self.refine_net = nn.Sequential(
                nn.Conv2d(3, ch, 3, padding=1),
                nn.GroupNorm(8, ch),
                nn.SiLU(inplace=True),
                *[ResBlock(ch) for _ in range(cfg.refine_blocks)],
                nn.Conv2d(ch, 3, 3, padding=1),
            )
        else:
            self.refine_net = None

    def unpatchify(self, patches: t.Tensor) -> t.Tensor:
        """
        patches: (B, N, 3*P*P)
        returns: (B, 3, H, W)
        """
        B, N, D = patches.shape
        P = self.cfg.patch
        G = self.grid
        assert N == G * G and D == 3 * P * P

        x = patches.view(B, G, G, 3, P, P)             # (B, Gh, Gw, 3, P, P)
        x = x.permute(0, 3, 1, 4, 2, 5).contiguous()   # (B, 3, Gh, P, Gw, P)
        x = x.view(B, 3, G * P, G * P)                 # (B, 3, H, W)
        return x

    def _group_tokens_by_image(self, z: t.Tensor) -> t.Tensor:
        B, S, D = z.shape
        if self.token_to_img_idx is None:
            if S != self.cfg.seq_img:
                raise AssertionError(f"Expected seq_img={self.cfg.seq_img}, got {S}")
            return z.view(B * self.cfg.seq_img, 1, D)

        idx = self.token_to_img_idx.to(device=z.device)
        if idx.numel() != S:
            raise AssertionError(
                f"Expected {idx.numel()} image tokens for grouped decoding, got {S}"
            )

        grouped = []
        for img_idx in range(self.cfg.seq_img):
            positions = (idx == img_idx).nonzero(as_tuple=False).flatten()
            if positions.numel() != self.tokens_per_img:
                raise AssertionError(
                    f"Expected {self.tokens_per_img} tokens for image slot {img_idx}, got {positions.numel()}"
                )
            grouped.append(z.index_select(dim=1, index=positions))

        z_grouped = t.stack(grouped, dim=1)  # B seq_img tokens_per_img d_model
        return z_grouped.view(B * self.cfg.seq_img, self.tokens_per_img, D)

    def forward(self, z: t.Tensor) -> t.Tensor:
        """
        z: (B, seq_img, d_model), or grouped image tokens when token_to_img_idx is set
        returns: (B, seq_img, 3, d_img, d_img)
        """
        B, S, D = z.shape
        tok = self._group_tokens_by_image(z)               # (B*seq_img, T, d_model)
        tok = self.to_dec(tok)                             # (B*seq_img, T, d_dec)

        if tok.shape[1] == 1:
            tok = tok.expand(-1, self.n_patches, -1)
        else:
            tok = tok.view(B * self.cfg.seq_img, self.input_grid, self.input_grid, self.cfg.d_dec)
            tok = tok.permute(0, 3, 1, 2).contiguous()
            tok = F.interpolate(tok, size=(self.grid, self.grid), mode="bilinear", align_corners=False)
            tok = tok.permute(0, 2, 3, 1).contiguous().view(B * self.cfg.seq_img, self.n_patches, self.cfg.d_dec)

        tok = tok + self.pos

        tok = self.blocks(tok)
        tok = self.norm(tok)

        patches = self.to_pixels(tok)                # (B*S, N, 3*P*P)
        img = self.unpatchify(patches)              # (B*S, 3, H, W)

        # refine & clamp to [0,1]
        if self.refine_net is not None:
            img = img + self.refine_net(img)

        img = img.view(B, self.cfg.seq_img, 3, self.cfg.d_img, self.cfg.d_img)
        return img
