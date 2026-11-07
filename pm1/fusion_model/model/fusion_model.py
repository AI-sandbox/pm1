from dataclasses import dataclass, field
from typing import Dict, List, Literal, Tuple
from .rope_encoder import RoPETransformerEncoder

import torch as t
import random
import logging
import torch.nn as nn


log = logging.getLogger(__name__)

@dataclass
class FusionConfig:
    modalities: List[str] = field(default_factory=lambda: ["geno", "pheno", "img"])
    latent_dims: Dict[str, int] = field(
        default_factory=lambda: {"geno": 2048, "pheno": 2048, "img": 1024}
    )
    seq_lens: Dict[str, int] = field(
        default_factory=lambda: {"geno": 22, "pheno": 1, "img": 2}
    )
    d_model: int = 512
    nhead: int = 8
    num_layers: int = 6
    d_mlp_mult: int = 4
    act: Literal["relu", "gelu"] = "gelu"
    pos_embed_init_range: float = 0.2
    input_noise_std: float = 0.0  
    model_dropout_p: float = 0.1
    input_dropout_p: float = 0.0
    corruption_probs: Dict[str, float] = field(
        default_factory=lambda: {
            "none": 0.0, 
            "noise": 0.0,
            "dropout": 1.0, 
            "both": 0.0
        }
    )
    rope_base: int = 10_000
    use_cls: bool = False
    use_mod_embed: bool = True

    @property
    def d_mlp(self) -> int:
        return self.d_mlp_mult * self.d_model

    @property
    def seq(self) -> int:
        "total number of tokens fed to the transformer"
        return sum(self.seq_lens[m] for m in self.modalities) + int(self.use_cls)

class Fusion(nn.Module):
    def __init__(self, cfg: FusionConfig) -> None:
        super().__init__()
        self.cfg = cfg

        self.dropout = nn.Dropout(p=cfg.input_dropout_p)

        if self.cfg.use_cls: # CLS token – stays unmasked so at least one token is visible
            self.cls_token = nn.Parameter(t.zeros(cfg.d_model))
            nn.init.normal_(self.cls_token, std=0.02)

        # embeddings
        self.loss_mask_token = nn.Parameter(t.zeros(cfg.d_model))
        self.missing_mask_token = nn.Parameter(t.zeros(cfg.d_model))
        nn.init.normal_(self.loss_mask_token, std=0.02)
        nn.init.normal_(self.missing_mask_token, std=0.02)

        self.pos_embed = nn.Embedding(self.cfg.seq, cfg.d_model)
        nn.init.uniform_(self.pos_embed.weight, -cfg.pos_embed_init_range, cfg.pos_embed_init_range)

        if cfg.use_mod_embed:
            # One type per modality + one extra for the CLS token (if used)
            n_mod_types = len(cfg.modalities) + int(cfg.use_cls)
            self.mod_embed = nn.Embedding(n_mod_types, cfg.d_model)
            nn.init.uniform_(self.mod_embed.weight, -cfg.pos_embed_init_range, cfg.pos_embed_init_range)

        # main network
        self.proj: nn.ModuleDict = nn.ModuleDict()
        for mod in self.cfg.modalities:
            d_mod = cfg.latent_dims[mod]
            self.proj[mod] = nn.Linear(d_mod, cfg.d_model, bias=False)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.cfg.d_model,
            nhead=self.cfg.nhead,
            dim_feedforward=self.cfg.d_mlp,
            dropout=self.cfg.model_dropout_p,
            activation=self.cfg.act,
            batch_first=True,
            norm_first=True # pre-norm: more stable gradients
        )
        self.fusion_model = nn.TransformerEncoder(encoder_layer, self.cfg.num_layers)
        #self.fusion_model = RoPETransformerEncoder(
        #    num_layers=self.cfg.num_layers, 
        #    d_model=self.cfg.d_model,
        #    nhead=self.cfg.nhead,
        #    dim_feedforward=self.cfg.d_mlp,
        #    p_drop=self.cfg.model_dropout_p,
        #    act=self.cfg.act,
        #)

        self.norm = nn.ModuleDict({
            mod: nn.LayerNorm(cfg.d_model) for mod in self.cfg.modalities
        })

        self.unproj: nn.ModuleDict = nn.ModuleDict()
        for mod in self.cfg.modalities:
            d_mod = cfg.latent_dims[mod]
            self.unproj[mod] = nn.Linear(cfg.d_model, d_mod, bias=False)

    def forward(
        self,
        x: Dict[str, t.Tensor],
        loss_mask: Dict[str, t.Tensor] | None, # true  ⇢  predict this token
        missing_mask: Dict[str, t.Tensor] | None, # true  ⇢  no data available for this token
        return_tokens: bool = False,
    ) -> Tuple[Dict[str, t.Tensor], Dict[str, t.Tensor] | None, t.Tensor | None]:
        B = next(iter(x.values())).size(0)
        if loss_mask is None:
            loss_mask = {
                m: t.zeros((B, self.cfg.seq_lens[m]), dtype=t.bool, device=x[m].device)
                for m in self.cfg.modalities
            }
        if missing_mask is None:
            missing_mask = {
                m: t.zeros((B, self.cfg.seq_lens[m]), dtype=t.bool, device=x[m].device)
                for m in self.cfg.modalities
            }
        
        if self.training:
            choice = random.choices(
                population=list(self.cfg.corruption_probs.keys()),
                weights=list(self.cfg.corruption_probs.values()),
                k=1
            )[0]
            noise_on = choice in ("noise", "both")
            drop_on = choice in ("dropout", "both")
        else:
            noise_on = drop_on = False

        # encode & project each modality to d_model:
        zs: List[t.Tensor] = [] # projected sequences
        attn_masks: List[t.Tensor] = [] # attention masks
        for mod in self.cfg.modalities:
            z = x[mod]
            if noise_on and self.cfg.input_noise_std > 0.0:
                z = z + t.randn_like(z) * self.cfg.input_noise_std

            z = self.proj[mod](z)
            if drop_on and self.cfg.input_dropout_p > 0.0:
                z = self.dropout(z)

            mod_lm = loss_mask[mod].unsqueeze(-1) # B, seq_mod, 1
            z = t.where(mod_lm, self.loss_mask_token.view(1, 1, -1), z)
            
            mod_mm = missing_mask[mod].unsqueeze(-1) # B, seq_mod, 1
            z = t.where(mod_mm, self.missing_mask_token.view(1, 1, -1), z)
            
            zs.append(z)

            attn_masks.append(missing_mask[mod])
            
        z = t.cat(zs, dim=1) # B seq d_model
        attn_mask = t.cat(attn_masks, dim=1) # B seq

        if self.cfg.use_cls:
            cls_tok = self.cls_token.view(1, 1, -1).expand(B, 1, -1)
            z = t.cat([cls_tok, z], dim=1)
            cls_pad = t.zeros((B, 1), dtype=t.bool, device=attn_mask.device)
            attn_mask = t.cat([cls_pad, attn_mask], dim=1)

        # add positional + (optionally) modality-type embeddings
        pos_ids = t.arange(self.cfg.seq, device=z.device)
        z = z + self.pos_embed(pos_ids).unsqueeze(0)

        if self.cfg.use_mod_embed:
            mod_ids_list: List[int] = []
            if self.cfg.use_cls:
                mod_ids_list.append(len(self.cfg.modalities))  # CLS gets its own type
            for i, mod in enumerate(self.cfg.modalities):
                mod_ids_list.extend([i] * self.cfg.seq_lens[mod])
            mod_ids = t.tensor(mod_ids_list, dtype=t.long, device=z.device)
            z = z + self.mod_embed(mod_ids).unsqueeze(0)

        z_hat = self.fusion_model(z, src_key_padding_mask=attn_mask)

        # CLS representation (B, d_model)
        if self.cfg.use_cls:
            z_cls = z_hat[:, 0]
            mod_start_idx = 1
        else:
            z_cls = None
            mod_start_idx = 0   
        z_hat = z_hat[:, mod_start_idx:]

        # Split back into modalities & decode:
        z_pool_per_mod : Dict[str, t.Tensor] = {}
        z_unproj_per_mod : Dict[str, t.Tensor] = {}
        z_tok_per_mod: Dict[str, t.Tensor] = {}
        idx = 0
        for mod in self.cfg.modalities:
            seq_mod = self.cfg.seq_lens[mod]
            mod_z_hat = self.norm[mod](z_hat[:, idx:idx+seq_mod])

            z_unproj_per_mod[mod] = self.unproj[mod](mod_z_hat)

            if return_tokens:
                z_tok_per_mod[mod] = mod_z_hat  # [B, seq_mod, d_model]

            # pool available seq per modality
            mod_lm = loss_mask[mod].bool()
            mod_mm = missing_mask[mod].bool()
            valid = ~mod_mm & ~mod_lm
            pool_pos = valid.unsqueeze(-1).to(mod_z_hat.dtype)

            mod_pool_sum = (mod_z_hat * pool_pos).sum(dim=1) # b d_emb
            n_pool_pos = pool_pos.sum(dim=1).clamp(min=1.0) # b 1
            z_pool_per_mod[mod] = mod_pool_sum / n_pool_pos # b d_emb

            idx += seq_mod

        if return_tokens:
            return z_unproj_per_mod, z_pool_per_mod, z_cls, z_tok_per_mod
        return z_unproj_per_mod, z_pool_per_mod, z_cls