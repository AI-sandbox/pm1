"""Prepare regenie inputs for the gene-set GWAS (train split, one population).

Two commands, run in order:

``make_inputs`` reads the master phenotype file and the train/val/test split and writes, for the
train-split samples of one population (white British in the paper) that are present in all
per-chromosome psam files:

- ``<out_dir>/pheno.tsv``  FID, IID + target phenotypes (-9 -> NA, binary 1/2 recoded to 0/1)
- ``<out_dir>/covar.tsv``  FID, IID, age, sex, PC1..PC10 (-9 -> NA)
- ``<out_dir>/keep.tsv``   FID, IID (no header), for ``plink2 --keep``

``plink_steps`` then runs plink2 per chromosome:

- ``<out_dir>/pgen/chr{c}``          samples in ``keep.tsv`` (input for regenie step 2)
- ``<out_dir>/pgen/pruned/chr{c}``   QC (MAF/missingness/HWE) + LD pruning (``.prune.in``)
- ``<out_dir>/step1/chr{c}``         pruned variants only
- ``<out_dir>/step1_merged``         all chromosomes merged (input for regenie step 1)

Example:
    uv run python -m pm1.modalities.geno.gene_set.prepare_gwas_inputs make_inputs \
        --out_dir /path/to/gwas
    uv run python -m pm1.modalities.geno.gene_set.prepare_gwas_inputs plink_steps \
        --out_dir /path/to/gwas --threads 24
    # print the plink2 commands without running them:
    uv run python -m pm1.modalities.geno.gene_set.prepare_gwas_inputs plink_steps \
        --out_dir /path/to/gwas --dry_run True

Env vars (overridable by the matching CLI args):
    MASTER_PHENO_PATH: master phenotype file (tab-separated; ``#FID``, ``IID``, population, age, sex,
        PC and phenotype columns, missing coded as -9).
    SAMPLE_IDS_PATH: pickle ``{"train_sample_ids", "val_sample_ids", "test_sample_ids"}`` with IDs as
        ``"ukb_<IID>"``; only ``ukb_`` IDs of the chosen split are used.
    RAW_GENO_PATH_TEMPLATE: per-chromosome pgen/pvar/psam prefix with ``{}`` for the chromosome id.
    PLINK2_PATH: plink2 binary (defaults to ``plink2`` on PATH).
"""
import logging
import os
import pickle
import shlex
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from fire import Fire

from . import as_list

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

CHROMS = list(range(1, 23))


def _env(value: str | None, name: str) -> str:
    if value:
        return value
    if not os.environ.get(name):
        raise ValueError(f"Pass --{name.lower()} or set env var {name}")
    return os.environ[name]


def _psam_iids(psam_path: str | Path) -> set[str]:
    return set(pd.read_csv(psam_path, sep="\t")["IID"].astype(str).values)


def make_inputs(
    out_dir: str,
    master_pheno_path: str | None = None,
    sample_ids_path: str | None = None,
    raw_geno_path_template: str | None = None,
    pheno_ids: str | list[str] | None = None,
    split: str = "train",
    population_col: str = "population",
    population: str | None = "white_british",
    pc_prefix: str = "Global_PC",
    n_pcs: int = 10,
) -> None:
    """Write pheno/covar/keep TSVs for regenie and plink2.

    Args:
        out_dir: output directory.
        master_pheno_path: master phenotype file (default: env MASTER_PHENO_PATH).
        sample_ids_path: split pickle (default: env SAMPLE_IDS_PATH).
        raw_geno_path_template: pgen prefix with ``{}`` for the chromosome (default: env
            RAW_GENO_PATH_TEMPLATE); only samples present in all 22 psam files are kept.
        pheno_ids: phenotype columns to test, comma-separated (default: the 9 PM1 targets).
        split: which split of the pickle to use.
        population_col: master-file column with the population label.
        population: population to keep; None keeps everyone.
        pc_prefix: prefix of the genetic PC columns (``<prefix>1`` ... ``<prefix>{n_pcs}``).
        n_pcs: number of PCs used as covariates.
    """
    master_pheno_path = _env(master_pheno_path, "MASTER_PHENO_PATH")
    sample_ids_path = _env(sample_ids_path, "SAMPLE_IDS_PATH")
    raw_geno_path_template = _env(raw_geno_path_template, "RAW_GENO_PATH_TEMPLATE")
    pheno_ids = as_list(pheno_ids)
    pc_ids = [f"{pc_prefix}{i}" for i in range(1, n_pcs + 1)]
    out_dir_p = Path(out_dir)
    out_dir_p.mkdir(parents=True, exist_ok=True)

    # samples genotyped on every chromosome
    common_ids: set[str] | None = None
    for c in CHROMS:
        ids = _psam_iids(raw_geno_path_template.format(c) + ".psam")
        common_ids = ids if common_ids is None else common_ids & ids
    log.info("Samples present in all 22 psam files: %d", len(common_ids))

    usecols = ["#FID", "IID", "age", "sex"] + pc_ids + pheno_ids
    if population is not None:
        usecols.append(population_col)
    master_df = pd.read_csv(
        master_pheno_path, sep="\t", usecols=usecols, dtype={"#FID": str, "IID": str}
    ).rename(columns={"#FID": "FID"})
    if population is not None:
        master_df = master_df[master_df[population_col] == population]
        log.info("Samples with %s == %s: %d", population_col, population, len(master_df))

    with open(sample_ids_path, "rb") as f:
        split_ids = pickle.load(f)[f"{split}_sample_ids"]
    split_iids = {sid.split("_")[1] for sid in split_ids if sid.split("_")[0] == "ukb"}
    keep_ids = common_ids & split_iids
    df = master_df[master_df["IID"].isin(keep_ids)]
    log.info("Samples kept (%s split): %d", split, len(df))

    pheno_df = df[["FID", "IID"] + pheno_ids].replace([-9, -9.0], np.nan)
    for c in pheno_ids:
        # binary phenotypes coded 1/2 (control/case) -> 0/1
        if set(pheno_df[c].dropna().unique()).issubset({1, 2}):
            pheno_df[c] = pheno_df[c].replace({1: 0, 2: 1})
    covar_df = df[["FID", "IID", "age", "sex"] + pc_ids].replace([-9, -9.0], np.nan)
    log.info("Missing phenotype values:\n%s", pheno_df[pheno_ids].isna().sum().to_string())

    pheno_df.to_csv(out_dir_p / "pheno.tsv", sep="\t", index=False, na_rep="NA")
    covar_df.to_csv(out_dir_p / "covar.tsv", sep="\t", index=False, na_rep="NA")
    pheno_df[["FID", "IID"]].to_csv(out_dir_p / "keep.tsv", sep="\t", index=False, header=False)
    log.info("Wrote pheno.tsv, covar.tsv, keep.tsv to %s", out_dir_p)


def plink_steps(
    out_dir: str,
    raw_geno_path_template: str | None = None,
    plink2_path: str | None = None,
    threads: int = 24,
    maf: float = 0.01,
    geno: float = 0.01,
    hwe: str = "1e-5 0.001 midp keep-fewhet",
    indep_pairwise: str = "1000 50 0.2",
    dry_run: bool = False,
) -> None:
    """Subset, QC + LD-prune and merge genotypes for regenie (needs ``keep.tsv`` from make_inputs).

    Args:
        out_dir: same directory as for ``make_inputs``.
        raw_geno_path_template: pgen prefix with ``{}`` for the chromosome (default: env
            RAW_GENO_PATH_TEMPLATE).
        plink2_path: plink2 binary (default: env PLINK2_PATH, else ``plink2``).
        threads: plink2 ``--threads``.
        maf: ``--maf`` for the pruning QC.
        geno: ``--geno`` for the pruning QC.
        hwe: ``--hwe`` arguments for the pruning QC.
        indep_pairwise: ``--indep-pairwise`` window / step / r^2.
        dry_run: only log the commands.
    """
    raw_geno_path_template = _env(raw_geno_path_template, "RAW_GENO_PATH_TEMPLATE")
    plink2 = plink2_path or os.environ.get("PLINK2_PATH") or "plink2"
    out = Path(out_dir)
    pgen_dir, pruned_dir, step1_dir = out / "pgen", out / "pgen" / "pruned", out / "step1"
    for d in (pgen_dir, pruned_dir, step1_dir):
        d.mkdir(parents=True, exist_ok=True)
    t = ["--threads", str(threads)]

    def run(cmd: list) -> None:
        cmd = [str(x) for x in cmd]
        log.info("$ %s", shlex.join(cmd))
        if not dry_run:
            subprocess.run(cmd, check=True)

    # 1. keep the selected samples
    for c in CHROMS:
        run([plink2, "--pfile", raw_geno_path_template.format(c), "--keep", out / "keep.tsv",
             "--make-pgen", *t, "--out", pgen_dir / f"chr{c}"])

    # 2. QC + LD pruning
    for c in CHROMS:
        run([plink2, "--pfile", pgen_dir / f"chr{c}", "--maf", maf, "--geno", geno,
             "--hwe", *hwe.split(), "--indep-pairwise", *indep_pairwise.split(), *t,
             "--out", pruned_dir / f"chr{c}"])

    # 3. union of pruned-in variants
    prune_all = pruned_dir / "prune_all.prune.in"
    log.info("Writing %s", prune_all)
    if not dry_run:
        ids: set[str] = set()
        for c in CHROMS:
            ids.update((pruned_dir / f"chr{c}.prune.in").read_text().split())
        prune_all.write_text("\n".join(sorted(ids)) + "\n")

    # 4. extract pruned variants
    for c in CHROMS:
        run([plink2, "--pfile", pgen_dir / f"chr{c}", "--extract", prune_all,
             "--make-pgen", *t, "--out", step1_dir / f"chr{c}"])

    # 5. merge all chromosomes for regenie step 1
    merge_list = step1_dir / "merge_list.txt"
    if not dry_run:
        merge_list.write_text("\n".join(str(step1_dir / f"chr{c}") for c in CHROMS[1:]))
    run([plink2, "--pfile", step1_dir / f"chr{CHROMS[0]}", "--pmerge-list", merge_list,
         "--make-pgen", *t, "--out", out / "step1_merged"])


if __name__ == "__main__":
    Fire({"make_inputs": make_inputs, "plink_steps": plink_steps})
