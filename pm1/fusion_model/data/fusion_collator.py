import torch as t
from typing import List

from .fusion_dataset import FusionStore

class FusionCollator:
    def __init__(self, store: FusionStore):
        self.store = store

    def __call__(self, idxs: List[int]):
        idxs = t.as_tensor(idxs, dtype=t.long)

        return {
            "geno": self.store.geno.get_batch(idxs),
            "pheno": self.store.pheno.get_batch(idxs),
            "img": self.store.img.get_batch(idxs),
        }