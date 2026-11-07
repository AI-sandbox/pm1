"""Extract per-gene SNP windows from per-chromosome PLINK2 files -> ``raw_gene_data.pkl``.

Step 1 of the genotype pipeline. For every gene symbol that appears in the pathway TSV,
all variants within ``[start - window, end + window]`` (from the gene annotation TSV) are
read from the pgen files, 2-bit packed (4 SNPs per uint8) and stored together with their
variant IDs / positions.

Example:
    uv run --with pgenlib python -m pm1.modalities.geno.data.gene_to_snps \
        --unique_pway_path /path/to/all_significant_pathways.tsv \
        --annotation_path /path/to/gene_annotation.tsv \
        --raw_geno_path "/path/to/pgen/ukb_hap_chr{}_v2" \
        --out_dir /path/to/geno_data

Inputs:
    unique_pway_path: pathway TSV, columns ``pathway`` and ``genes`` (stringified list of symbols).
    annotation_path: gene annotation TSV with columns ``symbol, chr, start, end`` (GRCh37 in the paper).
    raw_geno_path: pgen/pvar/psam prefix with a ``{}`` placeholder for the chromosome id
        (defaults to env var RAW_GENO_PATH_TEMPLATE). Sample order must be identical across chromosomes.

Output:
    ``<out_dir>/raw_gene_data.pkl``: ``{"sample_ids": [IID, ...], "data": {symbol: {"chr", "start", "end",
    "len", "variant_ids", "pos", "ref", "alt", "X": uint8 tensor (n_samples, ceil(len/4))}}}``.
"""
import ast
import os
from pathlib import Path
from typing import Any, Dict

import numpy as np
import numpy.typing as npt
import pandas as pd
import pgenlib
from dotenv import load_dotenv
from fire import Fire
from tqdm import tqdm
import pickle
import torch as t

load_dotenv()


def load_gene_symbols(unique_pway_path: str | Path):
    unique_pway_df = pd.read_csv(unique_pway_path, sep="\t")
    unique_pway_df["genes"] = unique_pway_df["genes"].apply(ast.literal_eval)
    all_genes = []
    for gl in unique_pway_df["genes"].values:
        all_genes.extend(gl)
    return sorted(set(all_genes))

def load_annotations(annotation_path: str | Path):
    anno_df = pd.read_csv(annotation_path, sep="\t")
    anno_df["chr"] = anno_df["chr"].astype(str)

    return anno_df

def load_pvar(pvar_path: str | Path):
    pvar_path = str(pvar_path)

    df = pd.read_csv(pvar_path, sep=r"\s+", engine="python")

    if "#CHROM" in df.columns:
        df = df.rename(columns={"#CHROM": "CHROM"})

    required = {"CHROM", "POS", "ID", "REF", "ALT"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"pvar missing columns {missing} in {pvar_path}. "
            f"Columns seen: {df.columns.tolist()[:20]}"
        )

    return df

def load_psam(psam_path: str | Path):
    df = pd.read_csv(psam_path, sep=r"\s+", engine="python")

    if "IID" not in df.columns:
        raise ValueError(f"Could not find FID/#FID and IID columns in {psam_path}. "
                         f"Columns seen: {df.columns.tolist()}")
    
    return list(df["IID"].astype(str))

def get_snps_in_region(pvar_df: pd.DataFrame, start: int, end: int):
    m = (pvar_df["POS"] >= start) & (pvar_df["POS"] <= end)
    return pvar_df.loc[m, ["ID", "POS", "REF", "ALT"]]

def load_gene_tensor(pgen_path: str | Path, idxs):
    """
    Load genotype matrix X (n_samples, n_snps) for the given variant indices.
    """
    reader = pgenlib.PgenReader(str(pgen_path).encode("utf-8"))
    n_samples = reader.get_raw_sample_ct()

    X = np.empty((n_samples, len(idxs)), dtype=np.int8)
    geno = np.empty(n_samples, dtype=np.int8)

    for j, vidx in enumerate(idxs):
        reader.read(vidx, geno)
        X[:, j] = geno

    reader.close()
    return X

def compress(X: npt.NDArray):
    X = np.asarray(X, dtype=np.uint8)
    if X.max() > 3:
        raise ValueError("X contains values >3.")  

    N, M = X.shape
    pad = (-M) % 4
    if pad:
        X = np.pad(X, ((0, 0), (0, pad)), constant_values=0) 

    X4 = X.reshape(N, -1, 4)  # (N, M/4, 4)

    packed_X = ((X4[:, :, 0] << 6) |
                (X4[:, :, 1] << 4) |
                (X4[:, :, 2] << 2) |
                (X4[:, :, 3]     )).astype(np.uint8)

    return packed_X, M    

def main(
    unique_pway_path: str | Path,
    annotation_path: str | Path,
    out_dir: str | Path,
    raw_geno_path: str | None = None,
    window: int = 50_000
):
    if raw_geno_path is None:
        raw_geno_path = os.environ["RAW_GENO_PATH_TEMPLATE"]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_pkl_path = out_dir / "raw_gene_data.pkl"

    gene_symbols = load_gene_symbols(unique_pway_path)
    anno_df = load_annotations(annotation_path)

    gene_df = (
        pd.DataFrame({"symbol": gene_symbols})
        .merge(anno_df[["symbol", "chr", "start", "end"]], on="symbol", how="left")
    )
    gene_df = (
        gene_df.dropna(subset=["chr", "start", "end"])
        .groupby("symbol", as_index=False)
        .agg(chr=("chr", "first"), start=("start", "min"), end=("end", "max"))
    )
    gene_df["start_w"] = (gene_df["start"] - window).clip(lower=1)
    gene_df["end_w"] = gene_df["end"] + window

    chr1_prefix = Path(raw_geno_path.format("22"))
    chr1_psam_path = str(chr1_prefix) + ".psam"
    sample_ids = load_psam(chr1_psam_path)
    print(f"Loaded {len(sample_ids)} sample IDs from {chr1_psam_path}")

    gene_data: Dict[str, Any] = {}
    for chr_id, chr_genes in gene_df.groupby("chr"):
        print("Processing chr", chr_id)

        pgen_prefix = Path(raw_geno_path.format(chr_id))
        pgen_path = str(pgen_prefix) + ".pgen"
        pvar_path = str(pgen_prefix) + ".pvar"
        psam_path = str(pgen_prefix) + ".psam"

        # ---- Enforce consistent sample order across chromosomes ----
        chr_sample_ids = load_psam(psam_path)
        if chr_sample_ids != sample_ids:
            raise RuntimeError(
                f"Sample order mismatch between chr1 and chr{chr_id}.\n"
                f"chr1 psam: {chr1_psam_path}\n"
                f"chr{chr_id} psam: {psam_path}\n"
                "You need to harmonize/reindex samples before packing."
            )

        pvar = load_pvar(pvar_path)
        id_to_idx = pd.Series(np.arange(pvar.shape[0]), index=pvar["ID"].values).to_dict()

        for _, row in tqdm(chr_genes.iterrows(), total=len(chr_genes)):
            gene = row["symbol"]
            start = int(row["start_w"])
            end = int(row["end_w"])

            snps_df = get_snps_in_region(pvar, start, end)
            snps_df = snps_df.sort_values("POS", kind="mergesort").reset_index(drop=True)
            snps_df = snps_df[snps_df["ID"].isin(id_to_idx)].reset_index(drop=True)

            variant_ids = snps_df["ID"].tolist()
            idxs = [id_to_idx[v] for v in variant_ids if v in id_to_idx]
            if len(idxs) == 0:
                print(f"Skipping gene {gene}")
                continue

            X = load_gene_tensor(pgen_path, idxs)  # (n_samples, n_snps)
            X_comp, gene_len = compress(X)

            gene_data[gene] = {
                "chr": chr_id,
                "start": row["start"],
                "end": row["end"],
                "len": gene_len,
                "variant_ids": variant_ids,
                "pos": snps_df["POS"].tolist(),
                "ref": snps_df["REF"].tolist(),
                "alt": snps_df["ALT"].tolist(),
                "X": t.from_numpy(X_comp).to(t.uint8)
            }

    payload = {
        "sample_ids": sample_ids,
        "data": gene_data,
    }

    with open(out_pkl_path, "wb") as f:
        pickle.dump(payload, f)

    print(f"\n✅ Saved data for {len(gene_data)} genes to: {out_pkl_path}")

if __name__ == "__main__":
    Fire(main)