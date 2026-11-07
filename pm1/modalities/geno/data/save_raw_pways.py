"""Pack per-gene SNP windows into the fixed-shape geno store PM1 reads as GENO_DATA_PATH.

Step 2 of the genotype pipeline. Takes ``raw_gene_data.pkl`` (from
``pm1.modalities.geno.data.gene_to_snps``), crops/pads every gene to ``d_g`` SNPs exactly like
``PwayDataset`` and writes a ``(n_samples, n_genes, d_g // 4)`` uint8 array (4 SNPs / byte,
padding = 3) plus a metadata pickle.

Example:
    uv run python -m pm1.modalities.geno.data.save_raw_pways \
        --out_dir /path/to/geno_data/pway_128 \
        --pway_path /path/to/all_significant_pathways.tsv \
        --gene_data_path /path/to/geno_data/raw_gene_data.pkl

Reads env var SAMPLE_IDS_PATH (pickle with ``{train,val,test}_sample_ids``, ``"ukb_<IID>"`` strings).

Outputs in ``out_dir``:
    gene_u8.npy          packed genotypes, shape (N, G, d_g // 4), uint8
    gene_meta_data.pkl   metadata (sample_ids, gene_ids, gene_lens, max_seq, ptog_map, pathway_ids,
                         data_path, shape, dtype, ...) -> set GENO_DATA_PATH to this file

Genes longer than ``d_g`` SNPs keep their central ``d_g`` SNPs (``--trunc_mode center``, as in the paper).
``--trunc_mode pval`` instead keeps the ``d_g`` SNPs with the strongest GWAS signal and needs ``--gwas_dir``
with regenie outputs ``chr{chrom}_{pheno}.regenie``.
"""
import os
import pickle
from pathlib import Path
from typing import Literal

import numpy as np
import torch as t
from dotenv import load_dotenv
from fire import Fire
from torch.utils.data import DataLoader
from tqdm import tqdm

from .pway_set import PwayDataset

_DEFAULT_PHENO_IDS = [
    "HC434", "BIN_FC1006148", "BIN_FC2006148", "BIN_FC4006148",
    "HC299", "HC1578", "HC326", "HC710", "HC1584",
]


def _compute_trunc_indices(
    ds: PwayDataset,
    gwas_dir: Path,
    pheno_ids: list[str],
    chroms: list[int],
    max_seq: int,
) -> dict:
    """For genes with more SNPs than max_seq, select top-max_seq by max log10p across phenotypes (positional order preserved)."""
    import polars as pl

    long_gene_vids = {
        g: ds.gene_data[g]["variant_ids"]
        for g, glen in zip(ds.genes, ds.gene_lens)
        if int(glen) > max_seq
    }
    if not long_gene_vids:
        print("  pval trunc: no genes exceed max_seq — trunc_mode=pval has no effect")
        return {}

    needed: set[str] = {v for vids in long_gene_vids.values() for v in vids}
    print(f"  pval trunc: {len(long_gene_vids)} genes > max_seq={max_seq}, {len(needed):,} variants to score")

    vid_max_log10p: dict[str, float] = {v: 0.0 for v in needed}
    for chrom in tqdm(chroms, desc="  scoring variants for pval trunc"):
        for pheno in pheno_ids:
            fpath = gwas_dir / f"chr{chrom}_{pheno}.regenie"
            if not fpath.exists():
                continue
            df = (
                pl.read_csv(fpath, separator=" ", null_values=["NA"])
                .select(["ID", "LOG10P"])
                .filter(pl.col("ID").is_in(needed))
            )
            for row in df.iter_rows(named=True):
                vid, lp = row["ID"], row["LOG10P"]
                if lp is not None:
                    vid_max_log10p[vid] = max(vid_max_log10p[vid], float(lp))

    trunc_indices: dict[str, np.ndarray] = {}
    for g, vids in long_gene_vids.items():
        lps = np.array([vid_max_log10p.get(v, 0.0) for v in vids])
        top_idx = np.argpartition(lps, -max_seq)[-max_seq:]
        trunc_indices[g] = np.sort(top_idx)  # restore positional order

    return trunc_indices



load_dotenv()

def _load_all_sample_ids(sample_ids_path: str | Path) -> np.ndarray:
    with open(sample_ids_path, "rb") as f:
        data = pickle.load(f)

    # Be robust to different splits
    parts = []
    for k in ["train_sample_ids", "val_sample_ids", "test_sample_ids"]:
        if k in data and data[k] is not None:
            parts.append(np.asarray(data[k], dtype=object))

    if not parts:
        raise KeyError(
            f"No known sample id keys found in {sample_ids_path}. "
            "Expected train_sample_ids/val_sample_ids/test_sample_ids."
        )

    all_sids = np.concatenate(parts, axis=0)
    return all_sids

def _pack_4snps_to_uint8(x: np.ndarray) -> np.ndarray:
    """
    Pack values in {0,1,2,3} along last axis (length multiple of 4) into uint8:
    out[..., i] = 64*x[...,4i] + 16*x[...,4i+1] + 4*x[...,4i+2] + x[...,4i+3]
    """
    if x.dtype != np.uint8:
        x = x.astype(np.uint8, copy=False)

    L = x.shape[-1]
    if L % 4 != 0:
        raise ValueError(f"Last dimension must be multiple of 4, got {L}")

    x4 = x.reshape(*x.shape[:-1], L // 4, 4)
    w = np.array([64, 16, 4, 1], dtype=np.uint8)
    # safe in uint16 during sum, then cast back
    packed = (x4.astype(np.uint16) * w.astype(np.uint16)).sum(axis=-1).astype(np.uint8)
    return packed

def main(
    out_dir: str,
    pway_path: str,
    gene_data_path: str,
    d_g: int = 128,
    bs: int = 256,
    pff: int = 4,
    n_workers: int = 4,
    store_format: Literal["mmap", "npy_u8"] = "npy_u8",  # "mmap" or "npy_u8"
    gwas_dir: str | None = None,
    gwas_pheno_ids: list[str] = _DEFAULT_PHENO_IDS,
    gwas_chroms: list[int] = list(range(1, 23)),
    trunc_mode: str = "center",  # "center" or "pval"
):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_meta_path = out_dir / "gene_meta_data.pkl"
    
    if store_format == "mmap":
        out_data_path = out_dir / "gene.mmap"
    else:
        out_data_path = out_dir / "gene_u8.npy"

    # Load sample IDs
    print("Loading sample_ids...")
    sample_ids_path = os.getenv("SAMPLE_IDS_PATH")
    if sample_ids_path is None:
        raise RuntimeError("SAMPLE_IDS_PATH env var is not set.")
    all_sids = _load_all_sample_ids(sample_ids_path)

    if trunc_mode not in ("center", "pval"):
        raise ValueError(f"trunc_mode must be 'center' or 'pval', got '{trunc_mode}'")
    if gwas_dir is None and trunc_mode == "pval":
        raise ValueError("--gwas_dir (regenie outputs) is required with --trunc_mode pval.")

    print("Loading data...")
    ds = PwayDataset(all_sids, max_seq=d_g, pway_path=pway_path, gene_data_path=gene_data_path)

    n_samples = len(ds)
    assert ds.max_seq == d_g

    # For pval mode: scan GWAS to rank SNPs, set trunc_indices before collate_fn is captured
    if trunc_mode == "pval":
        print("Computing pval-based trunc indices ...")
        trunc_indices = _compute_trunc_indices(ds, Path(gwas_dir), gwas_pheno_ids, gwas_chroms, d_g)
        ds.trunc_indices = trunc_indices
    else:
        trunc_indices = {}

    dl = DataLoader(
        ds,
        batch_size=bs,
        num_workers=n_workers,
        prefetch_factor=pff,
        persistent_workers=True,
        shuffle=False,
        collate_fn=ds.get_collate_fn()  # captures ds.trunc_indices at this point
    )

    if store_format == "mmap":
        print(f"Creating memmap at: {out_data_path}")
        X_out = np.memmap(
            out_data_path,
            mode="w+",
            dtype=np.int8,
            shape=(n_samples, ds.G, ds.max_seq),
            order="C",
        )
        out_shape = (int(n_samples), int(ds.G), int(ds.max_seq))
        out_dtype = "int8"
        pad_val = int(ds.pad_val)  # whatever dataset uses
        compression = None
        packed_max_seq = None
    else:
        if d_g % 4 != 0:
            raise ValueError(f"d_g must be divisible by 4 for packing, got d_g={d_g}")
        packed_max_seq = d_g // 4

        print(f"Creating .npy array at: {out_data_path}")
        # open_memmap writes a valid .npy file header + data (random-write friendly)
        X_out = np.lib.format.open_memmap(
            out_data_path,
            mode="w+",
            dtype=np.uint8,
            shape=(n_samples, ds.G, packed_max_seq),
        )
        out_shape = (int(n_samples), int(ds.G), int(packed_max_seq))
        out_dtype = "uint8"
        pad_val = 3
        compression = "pack_4snps_per_uint8"

    write_pos = 0
    it = tqdm(dl, desc=f"Writing gene {store_format}")

    for batch_idx, (x, mask) in enumerate(it):
        B = x.shape[0]
        end = write_pos + B

        if store_format == "mmap":
            x_i8 = (
                x.detach()
                .cpu()
                .round()
                .clamp(min=-1, max=3)
                .to(t.int16)
                .numpy()
                .astype(np.int8)
            )
            X_out[write_pos:end, :, :] = x_i8

        else:
            # Convert to {0,1,2,3} with padding=3.
            # If the dataset uses -1 for pad, map it to 3.
            x_np = (
                x.detach()
                .cpu()
                .round()
                .clamp(min=-1, max=3)
                .to(t.int16)
                .numpy()
            )
            # Map -1 -> 3, clamp again to be safe
            x_np[x_np < 0] = 3
            x_np = np.clip(x_np, 0, 3).astype(np.uint8, copy=False)

            # Ensure last dim is exactly d_g (should already be, since ds.max_seq=d_g)
            if x_np.shape[-1] != d_g:
                raise ValueError(f"Expected last dim d_g={d_g}, got {x_np.shape[-1]}")

            packed = _pack_4snps_to_uint8(x_np)  # (B, G, d_g//4)
            X_out[write_pos:end, :, :] = packed

        write_pos = end

        if batch_idx % 50 == 0:
            X_out.flush()

    X_out.flush()
    assert write_pos == n_samples, f"Wrote {write_pos} rows but expected {n_samples}"

    # ---- Save metadata ----
    meta = {
        "sample_ids": np.asarray(ds.sids, dtype=object),
        "gene_ids": np.asarray(ds.genes, dtype=object),
        "gene_lens": np.asarray(ds.gene_lens, dtype=np.int32),
        "max_seq": int(ds.max_seq),
        "dtype": out_dtype,
        "pad_val": int(pad_val),
        "data_path": str(out_data_path),
        "shape": out_shape,
        "ptog_map": ds.get_ptogmap(),
        "pathway_ids": ds.pways,
        "store_format": store_format,
        "compression": compression,
        "packed_max_seq": int(packed_max_seq) if packed_max_seq is not None else None,
        "packing": {
            "scheme": "4snps_per_uint8" if store_format == "npy_u8" else None,
            "weights": [64, 16, 4, 1] if store_format == "npy_u8" else None,
            "value_range": [0, 3] if store_format == "npy_u8" else [-1, 3],
            "pad_mapped_to": 3 if store_format == "npy_u8" else None,
        },
        "trunc_mode":        trunc_mode,
        "trunc_indices":     trunc_indices,
    }

    print(f"Saving meta at: {out_meta_path}")
    with open(out_meta_path, "wb") as f:
        pickle.dump(meta, f)

    print("Done.")
    print(f"Data: {out_data_path}  shape={meta['shape']} dtype={meta['dtype']}")
    print(f"Meta: {out_meta_path}")

if __name__ == "__main__":
    Fire(main)