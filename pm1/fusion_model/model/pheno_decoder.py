import torch as t
import torch.nn as nn
from dataclasses import dataclass
from typing import List

from ...modalities.pheno.category_ac import CategoryAutoComplete


@dataclass
class PhenoDecoderConfig:
    latent_dim: int         # per-category latent dim (e.g. 128)
    categories: List[dict]  # from build_category_info, sorted by slug
    n_depth: int
    n_multiples: int
    total_phenos: int       # total raw pheno features (e.g. 3409)
    verbose: bool = False


class PhenoDecoder(nn.Module):
    def __init__(self, config: PhenoDecoderConfig):
        super().__init__()
        self.config = config
        self.model = CategoryAutoComplete(
            categories=config.categories,
            latent_dim=config.latent_dim,
            n_depth=config.n_depth,
            n_multiples=config.n_multiples,
            verbose=config.verbose,
        )
        source_indices = [
            idx
            for cat in config.categories
            for idx in cat["source_indices"]
        ]
        if sorted(source_indices) != list(range(config.total_phenos)):
            raise ValueError(
                "PhenoDecoder expects category source_indices to be a permutation "
                "of all phenotype columns."
            )
        self.register_buffer(
            "restore_idx",
            t.argsort(t.tensor(source_indices, dtype=t.long)),
            persistent=False,
        )
        
    @t.compiler.disable
    def forward(self, z: t.Tensor) -> t.Tensor:
        # z: [B, n_cats, latent_dim]  — one token per category
        chunks = [
            self.model.models[cat['slug']].decode_embedding(z[:, i, :])  # [B, n_i]
            for i, cat in enumerate(self.config.categories)
        ]
        # DDP broadcasts buffers before each forward. With multiple forwards before one
        # backward, autograd must save a per-forward copy of this index tensor.
        restore_idx = self.restore_idx.detach().clone()
        out = t.cat(chunks, dim=1)[:, restore_idx]
        return out.unsqueeze(1)  # [B, 1, total_phenos]
