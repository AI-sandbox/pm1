import pickle
from dataclasses import dataclass
from pathlib import Path

import torch as t
import torch.nn as nn
from jaxtyping import Float

from ...modalities.geno.model.pway_ae import PwayAE, PwayAEConfig


@dataclass
class GenoDecoderConfig:
    model_cfg: PwayAEConfig
    ptog_map_path: str

class GenoDecoder(nn.Module):
    def __init__(
        self, 
        cfg: GenoDecoderConfig
    ):
        super().__init__()

        meta_path = Path(cfg.ptog_map_path)
        with open(meta_path, "rb") as f:
            meta = pickle.load(f)
        self.gene_lens = t.tensor(meta["gene_lens"], dtype=t.int32)
        ptog_map = t.from_numpy(meta["ptog_map"])

        self.model = PwayAE(cfg.model_cfg, ptog_map, mode="vae", phead_trainable=False)
        # do not compute gradients on encoder
        for module_name in ("allele_emb", "snp_pos_emb", "g_snp_emb", "pway_emb", "snp_layers", "g2p_layers", "pheads"):
            module = getattr(self.model, module_name, None)
            if module is not None:
                module.requires_grad_(False)
        if hasattr(self.model, "p_stats"):
            self.model.p_stats.requires_grad_(False)

    def forward(self, z_p: Float[t.Tensor, "b seq d_model"]) -> Float[t.Tensor, "b seq d_out"]: 
        ord_logits, _ = self.model.decode(z_p, return_pheno=False) # b g max_seq 2

        return ord_logits
