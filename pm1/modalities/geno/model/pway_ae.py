import torch.nn as nn
import torch as t
from jaxtyping import Float, Int
from dataclasses import dataclass
import torch.nn.functional as F
from typing import Optional

from .base_models import GtoPAttnPool, PtoGAttnPool, FourierPosEnc, ResidualMLP, SNPAttnPool, PhenoHead

@dataclass
class PwayAEConfig:
    n_genes: int = 3584
    n_pways: int = 298
    d_g: int = 128
    d_zg: int = 128
    d_zp: int = 128
    nheads: int = 8
    p_drop: float = 0.2
    p_drop_snp: float = 0.2
    p_drop_gene: float = 0.2
    d_snp: int = 128
    n_classes: int = 2  # ordinal decomposition: P(y >= 1), P(y >= 2)
    n_snp_layers: int = 1
    n_g2p_layers: int = 1
    n_p2g_layers: int = 1
    n_pheno: int = 9

    def __post_init__(self):
        self.d_g_in = self.d_g * self.d_snp


class PwayAE(nn.Module):
    def __init__(
        self,
        cfg: PwayAEConfig,
        p2g_map: Int[t.Tensor, "n_pways n_genes"],
        phead_trainable: bool = False,
        rel_pways: bool = False,
        pway2pheno_map: Optional[t.Tensor] = None,
    ):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("p2g_map", p2g_map.float()) # 1 if g in P, else 0

        self.allele_emb = nn.Linear(4, cfg.d_snp)
        self.snp_pos_emb = FourierPosEnc(d_snp=cfg.d_snp)

        self.g_emb = nn.Embedding(cfg.n_genes, cfg.d_zg)
        self.g_snp_emb = nn.Embedding(cfg.n_genes, cfg.d_snp)
        # pway_emb lives in gene space; G2P attention runs at d_zg
        self.pway_emb = nn.Embedding(cfg.n_pways, cfg.d_zg)

        # SNP → gene (d_snp)
        self.snp_layers = nn.ModuleList([
            SNPAttnPool(d=cfg.d_snp, nheads=cfg.nheads, p_drop=cfg.p_drop)
            for _ in range(cfg.n_snp_layers)
        ])
        # project gene embeddings up through the hierarchy
        self.dsnp_to_dzg = nn.Linear(cfg.d_snp, cfg.d_zg) if cfg.d_snp != cfg.d_zg else nn.Identity()
        self.dzg_to_dzp = nn.Linear(cfg.d_zg, cfg.d_zp) if cfg.d_zg != cfg.d_zp else nn.Identity()

        # gene → pathway (runs in gene space d_zg)
        self.g2p_layers = nn.ModuleList([
            GtoPAttnPool(d=cfg.d_zg, nheads=cfg.nheads, p_drop=cfg.p_drop)
            for _ in range(cfg.n_g2p_layers)
        ])

        # project pathway bottleneck back to gene space for decoding
        self.dzp_to_dzg = nn.Linear(cfg.d_zp, cfg.d_zg) if cfg.d_zp != cfg.d_zg else nn.Identity()

        # pathway → gene (runs in gene space d_zg)
        self.p2g_layers = nn.ModuleList([
            PtoGAttnPool(d=cfg.d_zg, nheads=cfg.nheads, p_drop=cfg.p_drop)
            for _ in range(cfg.n_p2g_layers)
        ])

        # decode g
        self.snp_dec = nn.Sequential(
            ResidualMLP(cfg.d_zg, 2*cfg.d_zg, cfg.p_drop),
            nn.LayerNorm(cfg.d_zg),
            nn.Linear(cfg.d_zg, cfg.d_g * cfg.n_classes)
        )

        self.rel_pways = rel_pways
        self.phead_trainable = phead_trainable
        self.pheads = nn.ModuleList([
            PhenoHead(d_zp=cfg.d_zp, p_drop=cfg.p_drop)
            for _ in range(cfg.n_pheno)
        ])

    @classmethod
    def get_ord_logits(cls, x: Float[t.Tensor, "b g seq 2"]) -> Float[t.Tensor, "b g seq 2"]:
        ge1 = t.sigmoid(x[..., 0])
        delta = F.softplus(x[..., 1])
        ge2 = t.sigmoid(x[..., 0] - delta)

        return t.stack([ge1, ge2], dim=-1)

    @classmethod
    def get_probs(cls, x: Float[t.Tensor, "b g seq 2"], eps: float = 1e-4):
        p0 = 1 - x[..., 0]
        p1 = x[..., 0] - x[..., 1]
        p2 = x[..., 1]

        raw_probs = t.stack([p0, p1, p2], dim=-1)
        probs = raw_probs.clamp(min=eps, max=1.0 - eps)
        return probs / probs.sum(dim=-1, keepdim=True).clamp_min(eps)

    def embed(
        self,
        x: Int[t.Tensor, "b g d_g"],
        pos: Float[t.Tensor, "b g d_g"],
        mask: Int[t.Tensor, "b g d_g"],
    ):
        _, _, seq = x.shape
        assert seq == self.cfg.d_g, f"Expected seq={self.cfg.d_g}, got {seq}"

        is_missing = (x == -1)
        x_filled = t.where(is_missing, t.full_like(x, 3), x).long()

        feats = F.one_hot(x_filled, num_classes=4).float()
        x_emb = self.allele_emb(feats)  # b g d_g d_snp
        x_emb_pos = self.snp_pos_emb(pos)  # b g d_g d_snp
        x_emb = x_emb + x_emb_pos * mask.float().unsqueeze(-1)
        return x_emb

    def encode(
        self,
        x: Int[t.Tensor, "b g d_g"],
        pos: Float[t.Tensor, "b g d_g"],
        mask: Int[t.Tensor, "b g d_g"],
    ):
        B, _, _ = x.shape
        h_snp = self.embed(x, pos, mask)

        h_g = self.g_snp_emb.weight.unsqueeze(0).expand(B, -1, -1)  # b g d_snp
        for layer in self.snp_layers:
            h_g = layer(h_snp, h_g, mask.bool())
        h_g = self.dsnp_to_dzg(h_g)  # b g d_zg

        h_p = self.pway_emb.weight.unsqueeze(0).expand(B, -1, -1)  # b p d_zg
        for layer in self.g2p_layers:
            h_p = layer(h_g, h_p, self.p2g_map)
        z_p = self.dzg_to_dzp(h_p)  # b p d_zp
        return z_p

    def decode(
        self,
        z_p: Float[t.Tensor, "b p d_zp"],
        pway2pheno_map: t.Tensor = None,
        detach_phead: bool = False,
        return_pheno: bool = True,
    ):
        B, _, _ = z_p.shape
        h_g = self.g_emb.weight.unsqueeze(0).expand(B, -1, -1)  # b g d_zg
        h_p = self.dzp_to_dzg(z_p)  # b p d_zg
        for layer in self.p2g_layers:
            h_g = layer(h_p, h_g, self.p2g_map)

        logits_flat = self.snp_dec(h_g)  # b g (d_g * n_classes)

        raw_logits = logits_flat.view(
            logits_flat.shape[0],
            logits_flat.shape[1],
            self.cfg.d_g,
            self.cfg.n_classes,
        )
        ord_logits = PwayAE.get_ord_logits(raw_logits)  # b g d_g 2

        if not return_pheno:
            return ord_logits, None

        z_p_in = z_p.detach() if (detach_phead or not self.phead_trainable) else z_p
        if self.rel_pways and pway2pheno_map is not None:
            plogits = t.cat([
                h(z_p_in[:, pway2pheno_map[:, j].bool(), :])
                for j, h in enumerate(self.pheads)
            ], dim=-1)  # b n_pheno
        else:
            plogits = t.cat([h(z_p_in) for h in self.pheads], dim=-1)  # b n_pheno
        return ord_logits, plogits

    def forward(
        self,
        x: Int[t.Tensor, "b g d_g"],
        pos: Float[t.Tensor, "g d_g"],
        mask: Int[t.Tensor, "b g d_g"],
        pway2pheno_map: t.Tensor = None,
        detach_phead: bool = False,
    ):
        pos = pos.unsqueeze(0)
        z_p = self.encode(x, pos, mask)

        ord_logits, plogits = self.decode(z_p, pway2pheno_map, detach_phead=detach_phead)
        probs = PwayAE.get_probs(ord_logits)  # b g d_g 3
        preds = t.argmax(probs, dim=-1)  # b g d_g

        return preds, ord_logits, plogits