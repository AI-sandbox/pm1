import logging
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np
import numpy.typing as npt
import torch as t
from jaxtyping import Bool, Float, Int32

from . import utils

logger = logging.getLogger(__name__)


def expand_eye_seq_ids(
    raw_seq_ids: List[str],
    *,
    token_pool_grid: int,
) -> list[str]:
    if token_pool_grid < 1:
        raise ValueError(f"token_pool_grid must be >= 1, got {token_pool_grid}")
    if token_pool_grid == 1:
        return [str(raw_seq_id) for raw_seq_id in raw_seq_ids]

    seq_ids: list[str] = []
    for raw_seq_id in raw_seq_ids:
        eye_name = str(raw_seq_id)
        for row in range(token_pool_grid):
            for col in range(token_pool_grid):
                seq_ids.append(f"{eye_name}_r{row:02d}c{col:02d}")
    return seq_ids


def build_seq_to_raw_seq_index(
    seq_ids: List[str] | None,
    raw_seq_ids: List[str] | None,
    *,
    mod_id: str,
) -> list[int] | None:
    if seq_ids is None or raw_seq_ids is None:
        return None

    seq_ids = [str(seq_id) for seq_id in seq_ids]
    raw_seq_ids = [str(raw_seq_id) for raw_seq_id in raw_seq_ids]
    if seq_ids == raw_seq_ids:
        return list(range(len(seq_ids)))

    seq_to_raw_idx: list[int] = []
    for seq_id in seq_ids:
        matches = [
            idx for idx, raw_seq_id in enumerate(raw_seq_ids)
            if seq_id == raw_seq_id or seq_id.startswith(f"{raw_seq_id}_")
        ]
        if len(matches) != 1:
            raise ValueError(
                f"Could not align embedding seq_id {seq_id!r} to raw_seq_ids {raw_seq_ids!r} "
                f"for modality {mod_id}"
            )
        seq_to_raw_idx.append(matches[0])

    return seq_to_raw_idx


@dataclass
class ModalityConfig:
    id: str
    seq_ids: List[str] | None
    raw_data_path: str
    emb_data_path: str
    d_mod: List[Tuple[int]] | None
    d_emb: int
    mask_prob: float
    imputation_val: float
    emb_dtype: Literal["bfloat16", "float32", "int64"]
    raw_dtype: Literal["bfloat16", "float32", "int64"]
    mask_mode: Literal["per_sequence", "per_modality"]
    seq_len: Optional[int] = None
    raw_seq_ids: List[str] | None = None
    raw_seq_len: Optional[int] = None
    token_pool_grid: Optional[int] = None
    seq_to_raw_seq_idx: List[int] | None = None
    ptog_map: npt.NDArray | None = None
    emb_load_mode: Literal["tensor", "mmap"] = "tensor"
    raw_load_mode: Literal["tensor", "mmap"] = "mmap"
    target_id: Optional[str] = None
    skip_raw: bool = False
    skip_emb: bool = False

    def __post_init__(self):
        if self.seq_ids is None and self.raw_seq_ids is not None:
            self.seq_ids = expand_eye_seq_ids(
                self.raw_seq_ids,
                token_pool_grid=int(self.token_pool_grid or 1),
            )

        if self.seq_ids is not None:
            self.seq_len = len(self.seq_ids)
        else:
            assert self.seq_len is not None

        if self.raw_seq_ids is not None:
            self.raw_seq_len = len(self.raw_seq_ids)
        elif self.raw_seq_len is None:
            self.raw_seq_len = self.seq_len

        self.seq_to_raw_seq_idx = build_seq_to_raw_seq_index(
            self.seq_ids,
            self.raw_seq_ids,
            mod_id=self.id,
        )

        seq_mask_prob = self.mask_prob / self.seq_len
        self.seq_mask_probs = t.tensor([seq_mask_prob] * self.seq_len, dtype=t.float32)

        if self.d_mod is not None:
            self.d_mod = [
                tuple(d) if isinstance(d, (list, tuple)) else (d,)
                for d in self.d_mod
            ]

        self.emb_dtype = utils.get_dtype(self.emb_dtype)
        self.raw_dtype = utils.get_dtype(self.raw_dtype)

class ModalityData:
    # Bound the temporary gather size when standardizing long token sequences.
    _STANDARDIZE_CHUNK_SIZE = 2048

    def __init__(
        self,
        cfg: ModalityConfig,
        ds_sample_ids: npt.NDArray,
        *,
        skip_raw: bool = False,
        skip_emb: bool = False
    ):
        self.cfg = cfg
        self.cfg.skip_raw = skip_raw
        self.cfg.skip_emb = skip_emb

        self.raw_idxs: Int32[t.Tensor, "n_ds"] | None = None
        self.raw_data: t.Tensor | None = None
        self.missing: Bool[t.Tensor, "n_ds seq_len"] | None = None
        self.raw_missing: Bool[t.Tensor, "n_ds raw_seq_len"] | None = None
        self.emb_data: Float[t.Tensor, "n_ds seq_len d_emb"] | None = None
        self.emb_idxs: Int32[t.Tensor, "n_ds"] | None = None
        self.mean: Float[t.Tensor, "seq_len"] | None = None
        self.std: Float[t.Tensor, "seq_len"] | None = None
        self.is_standardized: bool = False
        self.normalize_on_access: bool = False

        self._raw_buf = None # worker-local cache

        self._load_raw_data(ds_sample_ids)
        self._load_emb_data(ds_sample_ids)

    def _load_raw_data(self, ds_sample_ids: npt.NDArray):
        meta_path = Path(self.cfg.raw_data_path)
        with open(meta_path, "rb") as f:
            meta = pickle.load(f)

        shape = tuple(meta["shape"])
        dtype = np.dtype(meta["dtype"])
        self.cfg.raw_load_mode = meta.get("load_mode", "mmap")

        seq = shape[1]
        if self.cfg.raw_seq_len is None:
            self.cfg.raw_seq_len = int(seq)
        elif not self.cfg.skip_raw:
            assert int(seq) == int(self.cfg.raw_seq_len), f"raw seq_len mismatch: meta {seq} vs cfg {self.cfg.raw_seq_len}"

        sample_ids = np.asarray(meta["sample_ids"], dtype=object)

        missing = meta["missing"]
        global_idxs, global_missing = utils.align_ids(ds_sample_ids, sample_ids, missing)

        self.raw_idxs = t.as_tensor(global_idxs, dtype=t.long)
        self.raw_missing = t.as_tensor(global_missing, dtype=t.bool)

        if not self.cfg.skip_raw:
            data_path = Path(meta["data_path"])
            raw_np = np.memmap(data_path, mode="r", dtype=dtype, shape=shape, order="C")
            raw = t.from_numpy(raw_np)
            if self.cfg.raw_load_mode == "tensor":
                raw = raw.clone()
            self.raw_data = raw

            if self.raw_data.dtype != self.cfg.raw_dtype:
                raise ValueError(
                    f"raw mmap has wrong dtype. Expected {self.cfg.raw_dtype}, got {self.raw_data.dtype}"
                )

    def _load_emb_data(self, ds_sample_ids: npt.NDArray, format_prefix: Optional[str] = None):
        emb_meta_path = Path(self.cfg.emb_data_path)
        if (not self.cfg.skip_emb) and ("{}" not in self.cfg.emb_data_path) and emb_meta_path.exists():
            try:
                with open(emb_meta_path, "rb") as f:
                    meta = pickle.load(f)
            except Exception:
                meta = None

            if (
                isinstance(meta, dict)
                and {"data_path", "shape", "dtype", "sample_ids"}.issubset(meta.keys())
            ):
                emb_path = Path(meta["data_path"])
                emb_shape = tuple(meta["shape"])
                emb_dtype = np.dtype(meta["dtype"])

                _, P, D = emb_shape
                assert D == int(self.cfg.d_emb), f"d_emb mismatch: meta {D} vs cfg {self.cfg.d_emb}"
                assert P == int(self.cfg.seq_len), f"seq_len mismatch: meta {P} vs cfg {self.cfg.seq_len}"

                emb_np = np.memmap(emb_path, mode="r", dtype=emb_dtype, shape=emb_shape, order="C")
                mmap_t = t.from_numpy(emb_np[:] if self.cfg.emb_load_mode == "tensor" else emb_np)

                if mmap_t.dtype != self.cfg.emb_dtype:
                    raise ValueError(
                        f"embedding mmap has wrong dtype. Expected {self.cfg.emb_dtype}, got {mmap_t.dtype}"
                    )

                self.emb_data = mmap_t
                sample_ids = np.asarray(meta["sample_ids"], dtype=object)
                global_idxs, _ = utils.align_ids(ds_sample_ids, sample_ids)
                self.emb_idxs = t.as_tensor(global_idxs, dtype=t.long)
                self.missing = self.emb_idxs.lt(0).unsqueeze(1).expand(-1, self.cfg.seq_len).clone()

                self.is_standardized = bool(meta.get("standardized", False))
                if self.is_standardized:
                    train_mu = meta.get("train_mu")
                    train_std = meta.get("train_std")
                    if train_mu is not None and train_std is not None:
                        self.mean = t.as_tensor(train_mu, dtype=t.float32)
                        self.std = t.as_tensor(train_std, dtype=t.float32)
                return

        if not self.cfg.skip_emb:
            n_ds = len(ds_sample_ids)
            emb_data = t.zeros((n_ds, self.cfg.seq_len, self.cfg.d_emb), dtype=self.cfg.emb_dtype)
            emb_missing = t.ones((n_ds, self.cfg.seq_len), dtype=t.bool)

            for i, seq_id in enumerate(self.cfg.seq_ids):
                if format_prefix is not None:
                    # Replace the mask-identity token ("no_mask") in the template
                    # with format_prefix, then fill the category {} slot with seq_id.
                    # e.g. "pheno_latents_no_mask_{}.pkl" + "HC434" + "sensory"
                    #   →  "pheno_latents_HC434_sensory.pkl"
                    tpl = self.cfg.emb_data_path.replace("no_mask", format_prefix, 1)
                    seq_path = tpl.format(seq_id)
                else:
                    seq_path = self.cfg.emb_data_path.format(seq_id)
                with open(seq_path, "rb") as f:
                    seq = pickle.load(f)
                    seq_sample_ids = np.asarray(seq["sample_ids"], dtype=object)
                    aligned_embs = utils.align_embs(
                        ds_sample_ids, seq_sample_ids, seq["data"], self.cfg.emb_dtype
                    )
                    _, seq_missing = utils.align_ids(ds_sample_ids, seq_sample_ids)
                    emb_data[:, i, :] = aligned_embs
                    emb_missing[:, i] = seq_missing.squeeze(-1)

            self.emb_data = emb_data
            self.missing = emb_missing
        elif self.raw_missing is not None:
            self.missing = self.raw_missing.clone()

    def standardize(self, train_idxs: npt.NDArray):
        if self.is_standardized:
            logger.warning(f"{self.cfg.id} embeddings already standardized!")
            return

        if self.cfg.skip_emb:
            raise ValueError(f"Cannot standardize embeddings when 'skip_emb' is set to True for mod {self.cfg.id}")

        # Compute train-set moments in chunks to avoid materializing a large
        # copy of the selected embeddings when seq_len is large.
        train_idxs = t.as_tensor(train_idxs, dtype=t.long)
        d_emb = int(self.cfg.d_emb)
        seq_len = int(self.cfg.seq_len)
        total_count = 0
        emb_sum = t.zeros((d_emb,), dtype=t.float64)
        emb_sumsq = t.zeros((d_emb,), dtype=t.float64)

        for idx_chunk in train_idxs.split(self._STANDARDIZE_CHUNK_SIZE):
            chunk_missing = self.missing.index_select(0, idx_chunk)
            chunk = self._get_emb_unstandardized(idx_chunk, chunk_missing).to(dtype=t.float32)
            emb_sum += chunk.sum(dim=(0, 1), dtype=t.float64)
            emb_sumsq += chunk.square().sum(dim=(0, 1), dtype=t.float64)
            total_count += int(chunk.shape[0]) * seq_len

        if total_count == 0:
            raise ValueError(f"No training samples available to standardize modality {self.cfg.id}")

        mu = (emb_sum / total_count).to(dtype=t.float32)
        var = (emb_sumsq / total_count) - mu.to(dtype=t.float64).square()
        sig = var.clamp_min(1e-8).sqrt().to(dtype=t.float32)

        if self.emb_idxs is None:
            self.emb_data.sub_(mu.view(1, 1, -1).to(dtype=self.emb_data.dtype))
            self.emb_data.div_(sig.view(1, 1, -1).to(dtype=self.emb_data.dtype))
            self.normalize_on_access = False
        else:
            self.normalize_on_access = True

        self.mean = mu
        self.std = sig

        self.is_standardized = True

    def _get_raw(self, idxs: Int32[t.Tensor, "B"], missing_mask: Bool[t.Tensor, "B raw_seq_len"]) -> t.Tensor:
        B = idxs.numel()
        d = self.cfg.d_mod[0]
        raw_seq_len = int(self.cfg.raw_seq_len)

        if self._raw_buf is None or self._raw_buf.shape[0] < B:
            self._raw_buf = t.empty((B, raw_seq_len, *d), dtype=self.cfg.raw_dtype)

        out = self._raw_buf[:B]
        out.fill_(self.cfg.imputation_val)

        raw_idxs = self.raw_idxs.index_select(0, idxs)  # B
        present = raw_idxs.ge(0)

        if present.any():
            gathered = self.raw_data.index_select(0, raw_idxs[present])  # B seq *d
            out[present] = gathered

        if missing_mask.any():
            out[missing_mask] = self.cfg.imputation_val

        return out

    def _expand_raw_to_emb_seq(self, raw: t.Tensor) -> t.Tensor:
        if raw.ndim < 2 or raw.shape[1] == int(self.cfg.seq_len):
            return raw
        if self.cfg.seq_to_raw_seq_idx is None:
            raise ValueError(
                f"Cannot align raw sequence length {raw.shape[1]} to embedding sequence length "
                f"{self.cfg.seq_len} for modality {self.cfg.id}"
            )
        seq_to_raw_idx = t.as_tensor(self.cfg.seq_to_raw_seq_idx, dtype=t.long, device=raw.device)
        return raw.index_select(1, seq_to_raw_idx)

    def _get_emb_unstandardized(self, idxs: Int32[t.Tensor, "B"], missing_mask: Bool[t.Tensor, "B seq_len"]) -> t.Tensor:
        if self.emb_idxs is None:
            emb = self.emb_data.index_select(0, idxs)
        else:
            B = idxs.numel()
            P = self.cfg.seq_len
            D = self.cfg.d_emb
            emb = t.empty((B, P, D), dtype=self.cfg.emb_dtype)
            emb.fill_(self.cfg.imputation_val)

            emb_idxs = self.emb_idxs.index_select(0, idxs)
            present = emb_idxs.ge(0)
            if present.any():
                emb[present] = self.emb_data.index_select(0, emb_idxs[present])

        if missing_mask.any():
            emb[missing_mask] = self.cfg.imputation_val
        return emb

    def _get_emb(self, idxs: Int32[t.Tensor, "B"], missing_mask: Bool[t.Tensor, "B seq_len"]) -> t.Tensor:
        emb = self._get_emb_unstandardized(idxs, missing_mask)
        if self.normalize_on_access:
            emb.sub_(self.mean.view(1, 1, -1).to(dtype=emb.dtype))
            emb.div_(self.std.view(1, 1, -1).to(dtype=emb.dtype))
        return emb

    def get_batch(self, idxs: t.Tensor) -> Dict[str, Any]:
        assert idxs.dtype == t.long and idxs.ndim == 1

        missing_source = self.missing if self.missing is not None else self.raw_missing
        if missing_source is None:
            raise ValueError(f"No missing mask available for modality {self.cfg.id}")

        missing_mask = missing_source.index_select(0, idxs) # B seq
        raw_missing_mask = self.raw_missing.index_select(0, idxs) if self.raw_missing is not None else None
        emb = self._get_emb(idxs, missing_mask) if not self.cfg.skip_emb else None
        raw = self._get_raw(idxs, raw_missing_mask) if not self.cfg.skip_raw else None
        #if raw is not None:
        #    raw = self._expand_raw_to_emb_seq(raw)

        out = {
            "missing_mask": missing_mask,        # B seq
            "emb": emb, # B seq d_emb
            "raw": raw, # B seq d_emb
        }
        if raw_missing_mask is not None:
            out["raw_missing_mask"] = raw_missing_mask
        return out

    def get_standard_stats(self):
        assert self.is_standardized, "Data has to be standardized to get standard stats"
        return {"mean": self.mean, "std": self.std}

class PhenoData(ModalityData):
    def __init__(
        self,
        cfg: ModalityConfig,
        ds_sample_ids: npt.NDArray,
        *,
        skip_raw: bool = False,
        skip_emb: bool = False
    ):
        self.isna: Bool[t.Tensor, "n_ds 1 d_pheno"] | None = None
        self.resid_data: t.Tensor | None = None
        self.covar_data: t.Tensor | None = None
        super().__init__(cfg, ds_sample_ids, skip_raw=skip_raw, skip_emb=skip_emb)

    def _load_raw_data(self, ds_sample_ids: npt.NDArray):
        super()._load_raw_data(ds_sample_ids)

        meta_path = Path(self.cfg.raw_data_path)
        with open(meta_path, "rb") as f:
            meta = pickle.load(f)

        sample_ids = np.asarray(meta["sample_ids"], dtype=object)

        isna = meta["isna"]
        _, global_isna = utils.align_ids(ds_sample_ids, sample_ids, isna)
        self.isna = t.as_tensor(global_isna, dtype=t.bool)

        if not self.cfg.skip_raw and "resid_data_path" in meta:
            print("Found residualized data")
            shape = tuple(meta["shape"])
            dtype = np.dtype(meta["dtype"])
            resid_np = np.memmap(meta["resid_data_path"], mode="r", dtype=dtype, shape=shape, order="C")
            resid = t.from_numpy(resid_np)
            if self.cfg.raw_load_mode == "tensor":
                resid = resid.clone()
            self.resid_data = resid

        if not self.cfg.skip_raw and "covar_data_path" in meta:
            print("Found covariate prediction data")
            shape = tuple(meta["shape"])
            dtype = np.dtype(meta["dtype"])
            covar_np = np.memmap(meta["covar_data_path"], mode="r", dtype=dtype, shape=shape, order="C")
            covar = t.from_numpy(covar_np)
            if self.cfg.raw_load_mode == "tensor":
                covar = covar.clone()
            self.covar_data = covar

    def _load_emb_data(self, ds_sample_ids: npt.NDArray):
        super()._load_emb_data(ds_sample_ids, format_prefix=self.cfg.target_id)

    def _get_raw(self, idxs: Int32[t.Tensor, "B"], missing_mask: Bool[t.Tensor, "B raw_seq_len"]) -> Dict[str, Any]:
        raw = super()._get_raw(idxs, missing_mask)
        isna_mask = self.isna.index_select(0, idxs).to(device=raw.device)

        out = {"raw": raw, "isna_mask": isna_mask}

        raw_idxs = self.raw_idxs.index_select(0, idxs)
        present = raw_idxs.ge(0)

        if self.resid_data is not None:
            resid = t.zeros_like(raw)
            if present.any():
                resid[present] = self.resid_data.index_select(0, raw_idxs[present])
            if missing_mask is not None and missing_mask.any():
                resid[missing_mask] = self.cfg.imputation_val
            out["resid"] = resid

        if self.covar_data is not None:
            covar = t.zeros_like(raw)
            if present.any():
                covar[present] = self.covar_data.index_select(0, raw_idxs[present])
            if missing_mask is not None and missing_mask.any():
                covar[missing_mask] = self.cfg.imputation_val
            out["covar"] = covar

        return out

    def get_batch(self, idxs: t.Tensor) -> Dict[str, Any]:
        assert idxs.dtype == t.long and idxs.ndim == 1
        missing_source = self.missing if self.missing is not None else self.raw_missing
        if missing_source is None:
            raise ValueError(f"No missing mask available for modality {self.cfg.id}")
        missing_mask = missing_source.index_select(0, idxs)  # B seq_len
        raw_missing_mask = self.raw_missing.index_select(0, idxs) if self.raw_missing is not None else None

        emb = self._get_emb(idxs, missing_mask) if not self.cfg.skip_emb else None
        raw_pack = self._get_raw(idxs, raw_missing_mask) if not self.cfg.skip_raw else {}

        out = {
            "missing_mask": missing_mask,
            "emb": emb,
            **raw_pack,
        }
        if raw_missing_mask is not None:
            out["raw_missing_mask"] = raw_missing_mask
        return out

    def get_sample_weights(self, idxs: npt.NDArray, target_idxs: npt.NDArray):
        assert self.raw_data is not None, "Raw data must be initialized for getting sampling weights"
        assert self.isna is not None, "Isna must be initialized for getting sampling weights"

        idxs_t = t.as_tensor(idxs, dtype=t.long)
        raw_missing_mask = self.raw_missing.index_select(0, idxs_t) if self.raw_missing is not None else None
        data = self._get_raw(idxs_t, raw_missing_mask)
        raw = data["raw"]           # N 1 P
        isna = data["isna_mask"]    # N 1 P

        target_idxs = t.as_tensor(target_idxs, dtype=t.long, device=raw.device)
        raw_target = raw[:, 0, target_idxs]    # N T
        isna_target = isna[:, 0, target_idxs]  # N T

        valid = ~isna_target
        valid_raw_target = raw_target[valid]
        is_binary = ((valid_raw_target == 0.0) | (valid_raw_target == 1.0)).all().item()
        if not is_binary:
            unique_vals = t.unique(valid_raw_target)
            logger.warning(f"Non-binary phenotype values found in target_idxs, unique values: {unique_vals.cpu().numpy()}")

        positives = (raw_target == 1.0) & valid
        return positives.sum(dim=1).to(dtype=t.float32)

class PwayData(ModalityData):
    def __init__(
        self,
        cfg: ModalityConfig,
        ds_sample_ids: npt.NDArray,
        *,
        skip_raw: bool = False,
        skip_emb: bool = False
    ):
        self._gene_mask_buf = None  # worker-local cache
        super().__init__(cfg, ds_sample_ids, skip_raw=skip_raw, skip_emb=skip_emb)

    @staticmethod
    def _decompress(comp: t.Tensor, seq_len: int) -> t.Tensor:
        """Vectorised 2‑bit → int32 decompression.

        Args:
            comp: (b, n_comp) uint8 tensor with 4 SNPs packed per byte.
            seq_len: original (unpadded) SNP sequence length.

        Returns:
            (b, seq_len) int32 tensor with values in {0,1,2,3}.
        """
        if comp.dtype != t.uint8:
            raise ValueError(f"Expected uint8 packed input, got {comp.dtype}")
        if comp.ndim != 3:
            raise ValueError(f"Expected comp.ndim==3 (B,G,n_comp), got {comp.shape}")

        B, G, n_comp = comp.shape
        out_len = n_comp * 4
        decomp = t.empty((B, G, out_len), dtype=t.int32, device=comp.device)

        # bit ops happen in uint8, assign into int32
        decomp[..., 3::4] = (comp & 0b11).to(t.int32)
        decomp[..., 2::4] = ((comp >> 2) & 0b11).to(t.int32)
        decomp[..., 1::4] = ((comp >> 4) & 0b11).to(t.int32)
        decomp[..., 0::4] = (comp >> 6).to(t.int32)

        return decomp[..., :seq_len]

    def _load_emb_data(self, ds_sample_ids: npt.NDArray):
        if self.cfg.skip_emb:
            return
        emb_meta_path = Path(self.cfg.emb_data_path)
        with open(emb_meta_path, "rb") as f:
            meta = pickle.load(f)

        emb_path = Path(meta["data_path"])
        emb_shape = tuple(meta["shape"])  # (n_samples, P, d_emb)
        emb_dtype = np.dtype(meta["dtype"])

        _, P, D = emb_shape
        assert D == int(self.cfg.d_emb), f"d_emb mismatch: meta {D} vs cfg {self.cfg.d_emb}"
        assert P == int(self.cfg.seq_len), f"seq_len mismatch: meta {P} vs cfg {self.cfg.seq_len}"

        if not self.cfg.skip_emb:
            emb_np = np.memmap(emb_path, mode="r", dtype=emb_dtype, shape=emb_shape, order="C")
            mmap_t = t.from_numpy(emb_np[:] if self.cfg.emb_load_mode == "tensor" else emb_np)

            if mmap_t.dtype != self.cfg.emb_dtype:
                raise ValueError(f"Pway emb has wrong dtype. Expected {self.cfg.emb_dtype}, got {mmap_t.dtype}")

            self.emb_data = mmap_t

            global_idxs, _ = utils.align_ids(ds_sample_ids, meta["sample_ids"])
            self.emb_idxs = t.as_tensor(global_idxs, dtype=t.long)

            self.is_standardized = bool(meta["standardized"])
            if self.is_standardized:
                self.mean = meta["train_mu"]
                self.std = meta["train_std"]

                if self.cfg.emb_load_mode == "tensor":
                    comp_mean = self.emb_data.mean()  # D
                    comp_std = self.emb_data.std(unbiased=False).clamp_min(1e-8)  # D

                    logger.info(
                        f"Pway embeddings marked standardized. Got: "
                        f"max|mean|={comp_mean:.4f}, max|std|={comp_std:.4f}"
                    )

    def _load_raw_data(self, ds_sample_ids: npt.NDArray):
        meta_path = Path(self.cfg.raw_data_path)
        with open(meta_path, "rb") as f:
            meta = pickle.load(f)

        data_path = Path(meta["data_path"])
        dtype = np.dtype(meta["dtype"])
        shape = tuple(meta["shape"])  # (n_samples, G, max_seq)

        _, G, comp_seq = shape
        self.G = G
        self.max_seq = int(meta["max_seq"])
        if dtype != np.uint8:
            raise ValueError(f"Expected compressed npy dtype uint8, got {dtype}")
        assert comp_seq * 4 >= self.max_seq
        assert self.max_seq % 4 == 0

        self.gene_lens = t.tensor(meta["gene_lens"], dtype=t.int32)
        seq = t.arange(self.max_seq, dtype=t.int32)
        self.gene_mask = (seq.unsqueeze(0) < self.gene_lens.unsqueeze(1)) # G max_seq

        self.cfg.ptog_map = np.asarray(meta["ptog_map"], dtype=np.int64)

        mmap_sample_ids = np.asarray(meta["sample_ids"], dtype=object)
        aligned_idxs, aligned_missing = utils.align_ids(ds_sample_ids, mmap_sample_ids)

        self.raw_idxs = t.as_tensor(aligned_idxs, dtype=t.long)
        self.missing = t.as_tensor(aligned_missing, dtype=t.bool).repeat(1, self.cfg.seq_len) # N seq

        if not self.cfg.skip_raw:
            gene_np = np.load(data_path, mmap_mode="r")
            if self.cfg.raw_load_mode == "tensor":
                gene_np = np.array(gene_np)  # copy into RAM
            self.raw_data = t.from_numpy(gene_np)


    def standardize(self, train_idxs: npt.NDArray):
        if self.cfg.skip_emb:
            logger.warning(f"Cannot standardize embeddings when 'skip_emb' is set to True for mod {self.cfg.id}")

        assert self.is_standardized, "Data has to be standardized"

    def _get_emb(self, idxs: Int32[t.Tensor, "B"], missing_mask: Bool[t.Tensor, "B seq_len"]) -> t.Tensor:
        B = idxs.numel()
        P = self.cfg.seq_len
        D = self.cfg.d_emb

        emb = t.empty((B, P, D), dtype=self.cfg.emb_dtype)
        emb.fill_(self.cfg.imputation_val)

        emb_idxs = self.emb_idxs.index_select(0, idxs)
        present = emb_idxs.ge(0)
        if present.any():
            emb[present] = self.emb_data.index_select(0, emb_idxs[present])

        if missing_mask.any():
            emb[missing_mask] = self.cfg.imputation_val

        return emb

    def _get_raw(
        self,
        idxs: Int32[t.Tensor, "B"],
        missing_mask: Bool[t.Tensor, "B seq_len"],
    ) -> List[t.Tensor]:
        B = idxs.numel()
        present = ~missing_mask.any(dim=1)

        if self._raw_buf is None or self._raw_buf.shape[0] < B:
            self._raw_buf = t.empty((B, self.G, self.max_seq), dtype=self.cfg.raw_dtype)

        X = self._raw_buf[:B]
        X.fill_(self.cfg.imputation_val)

        if present.any():
            sample_idxs = self.raw_idxs.index_select(0, idxs)
            gathered = self.raw_data.index_select(0, sample_idxs[present])
            gathered = self._decompress(gathered, seq_len=self.max_seq)
            X[present] = gathered

        if self._gene_mask_buf is None or self._gene_mask_buf.shape[0] < B:
            self._gene_mask_buf = self.gene_mask.unsqueeze(0).expand(B, -1, -1).clone()
        gene_mask = self._gene_mask_buf[:B]

        return {
            "raw": X, # B G max_seq
            "raw_mask": gene_mask, # B G max_seq
        }

    def get_batch(self, idxs: t.Tensor) -> Dict[str, Any]:
        assert idxs.dtype == t.long and idxs.ndim == 1
        missing_mask = self.missing.index_select(0, idxs)   # B seq

        emb = self._get_emb(idxs, missing_mask) if not self.cfg.skip_emb else {} # B seq d_emb
        raw_pack = self._get_raw(idxs, missing_mask) if not self.cfg.skip_raw else {}  # dict with raw + masks

        return {
            "missing_mask": missing_mask,
            "emb": emb,
            **raw_pack,
        }
