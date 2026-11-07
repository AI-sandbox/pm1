import pickle
from typing import List, Literal, Optional
import numpy as np
import numpy.typing as npt

import torch as t
import logging
from torch.utils.data import Dataset

from .mod_dataset import ModalityConfig, ModalityData, PwayData, PhenoData

logger = logging.getLogger(__name__)

class FusionStore:
    def __init__(
        self,
        sample_ids_path: str,
        geno_cfg: ModalityConfig,
        pheno_cfg: ModalityConfig,
        img_cfg: ModalityConfig,
        splits: List[str] | None = None,
        skip_raw_mods: List[str] = [],
        skip_emb_mods: List[str] = [],
        ukb_only: bool = False,
    ):
        """File format: pkl dict with two keys: sample_ids, latents where every sample_id in sample_ids is a string 'dataset_dataset-id'"""
        self.sample_ids_path = sample_ids_path

        self.sample_ids_per_split = {}
        with open(self.sample_ids_path, "rb") as f:
            data = pickle.load(f)
            if splits is None:
                splits = list(data.keys())
            else:
                splits = [f"{split}_sample_ids" for split in splits]
            for split in splits:
                sids = data[split]
                if ukb_only:
                    sids = np.asarray([s for s in sids if str(s).startswith("ukb_")], dtype=object)
                self.sample_ids_per_split[split] = sids

        if ukb_only:
            total_before = sum(len(data[s]) for s in splits)
            total_after = sum(len(v) for v in self.sample_ids_per_split.values())
            logger.info(f"[FusionStore] ukb_only=True: kept {total_after}/{total_before} samples across splits")

        self.global_sample_ids = np.concatenate([sids for sids in self.sample_ids_per_split.values()], axis=0)
        if len(self.global_sample_ids) != len(np.unique(self.global_sample_ids)):
            raise ValueError("Duplicate sample IDs found after concatenation!")

        self.global_idx_to_sample_id = {idx: id for idx, id in enumerate(self.global_sample_ids)}
        self.global_sample_id_to_idx = {id: idx for idx, id in self.global_idx_to_sample_id.items()}

        self.geno = PwayData(geno_cfg, self.global_sample_ids, skip_raw=(geno_cfg.id in skip_raw_mods), skip_emb=(geno_cfg.id in skip_emb_mods))
        self.pheno = PhenoData(pheno_cfg, self.global_sample_ids, skip_raw=(pheno_cfg.id in skip_raw_mods), skip_emb=(pheno_cfg.id in skip_emb_mods))
        self.img = ModalityData(img_cfg, self.global_sample_ids, skip_raw=(img_cfg.id in skip_raw_mods), skip_emb=(img_cfg.id in skip_emb_mods))

        for mod in [self.geno, self.pheno, self.img]:
            mod.missing.share_memory_()
            if getattr(mod, "raw_missing", None) is not None:
                mod.raw_missing.share_memory_()
            mod.raw_idxs.share_memory_()
            if getattr(mod, "emb_idxs", None) is not None:
                mod.emb_idxs.share_memory_()

            if mod.cfg.emb_load_mode == "tensor" and (not mod.cfg.skip_emb):
                mod.emb_data.share_memory_()
            if (mod.cfg.raw_load_mode == "tensor") and (not mod.cfg.skip_raw):
                mod.raw_data.share_memory_()

    def __len__(self):
        return len(self.global_sample_ids)

    def filter_sample_ids_all_mods(self, sample_ids: npt.NDArray, mods: List[Literal["geno", "pheno", "img"]]) -> npt.NDArray:
        idxs = np.fromiter(
            (self.global_sample_id_to_idx[sid] for sid in sample_ids),
            dtype=np.int64,
            count=len(sample_ids),
        )
        gidx = t.from_numpy(idxs).long()
        
        # global missing masks: [N_global, seq_len]
        keep_t = t.ones(gidx.numel(), dtype=t.bool, device=self.geno.missing.device)

        if "geno" in mods:
            geno_ok = ~self.geno.missing.index_select(0, gidx).all(dim=1)
            keep_t &= geno_ok
        if "pheno" in mods:
            pheno_ok = ~self.pheno.missing.index_select(0, gidx).all(dim=1)
            keep_t &= pheno_ok
        if "img" in mods:
            img_ok = ~self.img.missing.index_select(0, gidx).all(dim=1)
            keep_t &= img_ok

        keep = keep_t.cpu().numpy().astype(bool)
        return sample_ids[keep]

    def get_split(
        self,
        split: Literal["train", "val", "test"],
        standardize: bool = False,
        no_missing_mods: Optional[List[Literal["geno", "pheno", "img"]]] = None
    ) -> "FusionSplit":
        sample_ids = self.sample_ids_per_split[f"{split}_sample_ids"]
        if no_missing_mods is not None:
            before = len(sample_ids)
            sample_ids = self.filter_sample_ids_all_mods(sample_ids, no_missing_mods)
            after = len(sample_ids)
            logger.info(f"[FusionStore] require_all_modalities for mods {no_missing_mods}: kept {after}/{before} ({after/before:.2%})")

        return FusionSplit(
            sample_ids=sample_ids,
            store=self,
            standardize=standardize
        )

    def get_sample_weights(self, sample_idxs: npt.NDArray, target_idxs: npt.NDArray):
        return self.pheno.get_sample_weights(sample_idxs, target_idxs)

class FusionSplit(Dataset):
    def __init__(
        self, 
        sample_ids: npt.NDArray,
        store: FusionStore, 
        standardize: bool = False
    ):
        self.sample_ids = sample_ids
        self.store = store
        self.standardize = standardize
        self.standard_stats = {}

        self.idxs = np.fromiter(
            (self.store.global_sample_id_to_idx[sid] for sid in self.sample_ids),
            dtype=np.int32,
            count=len(self.sample_ids),
        )
        
        if self.standardize:
            for mod in [self.store.geno, self.store.pheno, self.store.img]:
                if not mod.cfg.skip_emb:
                    mod.standardize(self.idxs)
                    self.standard_stats[mod.cfg.id] = mod.get_standard_stats()

    def __len__(self):
        return len(self.sample_ids)

    def __getitem__(self, idx: int):
        return self.idxs[idx]

    def get_standard_stats(self):
        return self.standard_stats

    def get_sample_weights(self, target_idxs: npt.NDArray):
        return self.store.get_sample_weights(self.idxs, target_idxs)
