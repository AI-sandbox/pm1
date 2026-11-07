from dataclasses import dataclass, field
from typing import Dict, Tuple, List, Optional

import torch as t
import torch.nn as nn

from .fusion_model import Fusion, FusionConfig
from .geno_decoder import GenoDecoder, GenoDecoderConfig
from .img_decoder import ImgDecoder, ImgDecoderConfig
from .pheno_decoder import PhenoDecoder, PhenoDecoderConfig

import logging
log = logging.getLogger(__name__)

def log_latents(z, descr: str):
    mu = z.mean(dim=(0, 1)).abs().mean()
    std = z.std(dim=(0, 1)).mean()

    log.info(
        f"[{descr}] latents mean mu={mu:.4f}, mean std={std:.4f}; "
    )

@dataclass
class PM1Config:
    mod_ids: List[str]
    fusion_cfg: FusionConfig
    geno_cfg: GenoDecoderConfig
    pheno_cfg: PhenoDecoderConfig
    img_cfg: ImgDecoderConfig
    pred_cls: bool = field(default=False)
    single_pheno_decoder: bool = field(default=False)
    emb_standard_stats: Dict[str, Dict[str, t.Tensor]] | None = None

class PM1(nn.Module):
    def __init__(
        self,
        cfg: PM1Config,
        *,
        freeze_fusion: bool = False,
        decoders_to_freeze: Optional[List[str]] = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg

        self._has_stats = cfg.emb_standard_stats is not None
        if self._has_stats:
            self.register_buffer("geno_emb_mean", t.as_tensor(cfg.emb_standard_stats["geno"]["mean"]))
            self.register_buffer("geno_emb_std",  t.as_tensor(cfg.emb_standard_stats["geno"]["std"]))
            self.register_buffer("pheno_emb_mean", t.as_tensor(cfg.emb_standard_stats["pheno"]["mean"]))
            self.register_buffer("pheno_emb_std",  t.as_tensor(cfg.emb_standard_stats["pheno"]["std"]))
            self.register_buffer("img_emb_mean", t.as_tensor(cfg.emb_standard_stats["img"]["mean"]))
            self.register_buffer("img_emb_std",  t.as_tensor(cfg.emb_standard_stats["img"]["std"]))

        self.fusion_model = Fusion(self.cfg.fusion_cfg)

        self.decoders = nn.ModuleDict({
            "geno": GenoDecoder(self.cfg.geno_cfg),
            "pheno": PhenoDecoder(self.cfg.pheno_cfg),
            "img": ImgDecoder(self.cfg.img_cfg),
        })

        if cfg.pred_cls:
            from .pred_head import PredHead

            self.head = PredHead(d_in=cfg.fusion_cfg.d_model, d_hidden=cfg.fusion_cfg.d_model // 2, p_drop=self.cfg.fusion_cfg.model_dropout_p)

        if cfg.single_pheno_decoder:
            from .pred_head import PredHead

            self.decoders["pheno"] = PredHead(d_in=512, d_hidden=cfg.fusion_cfg.d_model // 2, p_drop=self.cfg.fusion_cfg.model_dropout_p)

        if freeze_fusion:
            for p in self.fusion_model.parameters():
                p.requires_grad = False

        if decoders_to_freeze is not None:
            print(f"Freezing decoders for mods: {decoders_to_freeze}")
            for mod_id in self.cfg.mod_ids:
                if mod_id in decoders_to_freeze:
                    dec = self.decoders[mod_id]
                    for p in dec.parameters():
                        p.requires_grad = False

    def _inv_std(self, z_std: t.Tensor, mean: t.Tensor, std: t.Tensor, eps: float = 1e-6):
        return z_std * (std + eps) + mean

    def forward(
        self,
        z: Dict[str, t.Tensor],
        loss_mask: Dict[str, t.Tensor] = None,
        data_mask: Dict[str, t.Tensor] = None,
        *,
        decode: bool = True,
        return_tokens: bool = False,
    ) -> Tuple[Dict[str, t.Tensor], Dict[str, t.Tensor], Dict[str, t.Tensor], t.Tensor]:
        #log_latents(z["geno"], "geno fusion-in")
        #log_latents(z["pheno"], "pheno fusion-in")
        #log_latents(z["img"], "img fusion-in")

        fusion_out = self.fusion_model(z, loss_mask, data_mask, return_tokens=return_tokens)
        if return_tokens:
            z_hat_proj, z_pool, z_cls_hat, z_tok = fusion_out
        else:
            z_hat_proj, z_pool, z_cls_hat = fusion_out
            z_tok = None

        #log_latents(z_hat_proj["geno"], "geno fusion-out")
        #log_latents(z_hat_proj["pheno"], "pheno fusion-out")
        #log_latents(z_hat_proj["img"], "img fusion-out")

        if self._has_stats:
            z_hat_proj["geno"] = self._inv_std(z_hat_proj["geno"], self.geno_emb_mean, self.geno_emb_std)
            z_hat_proj["pheno"] = self._inv_std(z_hat_proj["pheno"], self.pheno_emb_mean, self.pheno_emb_std)
            z_hat_proj["img"] = self._inv_std(z_hat_proj["img"], self.img_emb_mean, self.img_emb_std)

        #log_latents(z_hat_proj["geno"], "geno inv std")
        #log_latents(z_hat_proj["pheno"], "pheno inv std")
        #log_latents(z_hat_proj["img"], "img inv std")

        if decode:
            x_hat = {
                mod: self.decoders[mod](z_hat_proj[mod]) for mod in self.cfg.mod_ids
            }
        else:
            x_hat = None

        z_cls_out = self.head(z_cls_hat) if self.cfg.pred_cls else z_cls_hat
        if return_tokens:
            return x_hat, z_pool, z_cls_out, z_tok
        return x_hat, z_pool, z_cls_out