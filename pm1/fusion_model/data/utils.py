from typing import Tuple

import numpy as np
import numpy.typing as npt
import torch as t


def align_ids(
    ds_sample_ids: npt.NDArray,
    mod_sample_ids: npt.NDArray,
    mod_missing: npt.NDArray | None = None
) -> Tuple[t.Tensor, t.Tensor]:
    mod_id_to_idx = {sid: i for i, sid in enumerate(mod_sample_ids)}
    get_raw_idx = mod_id_to_idx.get

    N = len(ds_sample_ids)
    idxs = t.full((N,), -1, dtype=t.long)

    for ds_idx, ds_sid in enumerate(ds_sample_ids):
        raw_idx = get_raw_idx(ds_sid)
        if raw_idx is not None:
            idxs[ds_idx] = raw_idx

    present = idxs.ge(0)

    if mod_missing is None:
        missing = t.ones((N, 1), dtype=t.bool)
        missing[present] = False
        return idxs, missing

    mod_missing_t = t.as_tensor(mod_missing, dtype=t.bool)  # N_mod S or N_mod S D
    trailing = mod_missing_t.shape[1:]                      # S or S D

    missing = t.ones((N, *trailing), dtype=t.bool)

    if present.any():
        gathered = mod_missing_t.index_select(0, idxs[present])
        missing[present] = gathered 

    return idxs, missing

def align_embs(
    ds_sample_ids: npt.NDArray,
    emb_sample_ids: npt.NDArray,
    embs: t.Tensor | npt.NDArray, # n_emb, *trailing
    emb_dtype: t.dtype
) -> t.Tensor:
    if isinstance(embs, np.ndarray):
        embs = t.from_numpy(embs)

    emb_id_to_idx = {sid: i for i, sid in enumerate(emb_sample_ids)}
    get_emb_idx = emb_id_to_idx.get

    N = len(ds_sample_ids)
    trailing = embs.shape[1:]
    aligned_embs = t.zeros((N, *trailing), dtype=emb_dtype)
    for ds_idx, ds_sid in enumerate(ds_sample_ids):
        emb_idx = get_emb_idx(ds_sid)
        if emb_idx is not None:
            aligned_embs[ds_idx] = embs[emb_idx]

    return aligned_embs

def get_dtype(d) -> t.dtype:
    if d == "bfloat16":
        return t.bfloat16
    elif d == "float16":
        return t.float16
    elif d == "float32":
        return t.float32
    elif d == "int32":
        return t.int32
    elif d == "int64":
        return t.int64
    elif d == "float64":
        return t.float64
    elif d == "uint8":
        return t.uint8
    else:
        raise ValueError(f"Unsupported dtype: {d}")