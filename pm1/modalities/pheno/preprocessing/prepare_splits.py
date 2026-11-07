"""Clean the master UKB phenotype file and write one phenotype CSV per data split.

Step 1 of the phenotype pipeline (followed by ``residualize`` and ``save_raw_phenotypes``).

Input: the master phenotype file (``$MASTER_PHENO_PATH``), tab-separated, one row per participant with an
``IID`` column, covariate columns (``age``, ``sex``, ``Global_PC1`` ... ``Global_PC40``) and one column per
phenotype named by its GBE id (``INI50``, ``HC326``, ``BIN_FC1002306``, ...). Binary phenotypes are coded
1=control / 2=case, missing values as ``-9`` or ``NA``. Non-phenotype bookkeeping columns
(``#FID``, ``population``, ``split``, ``split_nonWB``, ``age0``-``age3``, ``N_CNV``, ``LEN_CNV``, ``Array``) and
all ``PC*`` columns are dropped if present.

Processing (identical to the paper pipeline):
    * drop the duplicate-IID rows whose ``population`` is ``-9``, rename ``IID`` -> ``ID``;
    * drop ``PC*`` columns and ``Global_PC{n_pcs+1}``...;
    * binary columns = columns whose values all lie in {1, 2, -9}; recode 1 -> 0, 2 -> 1;
    * ``-9`` and ``"NA"`` -> NaN;
    * z-score every non-binary column except ``ID`` and ``sex`` (this includes ``age`` and the PCs) using
      the mean / std of the *whole* master file (before splitting);
    * keep the samples of each split from the sample-split pickle (``"ukb_<IID>"`` ids; other prefixes are
      ignored), in master-file row order.

Outputs, in ``out_dir``: ``{split}_pheno.csv`` for split in train/val/test with columns
``ID, age, sex, ..., Global_PC1..Global_PC{n_pcs}, <GBE ids>`` (``ID`` = IID without prefix).

Example:
    uv run python -m pm1.modalities.pheno.preprocessing.prepare_splits \
        --out_dir /path/to/pheno

Reads env vars MASTER_PHENO_PATH and SAMPLE_IDS_PATH (both overridable with ``--master_path`` /
``--sample_ids_path``). In the paper ``SAMPLE_IDS_PATH`` is the 80/10/10 split (seed 42) of the 337,129
white-British participants, so all phenotype inputs are restricted to that cohort.
"""

import logging
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from fire import Fire

load_dotenv()
logger = logging.getLogger(__name__)

SPLITS = ("train", "val", "test")
ID_PREFIX = "ukb_"
NON_PHENO_COLS = [
    "#FID", "population",
    "split_nonWB",
    "split",
    "age0", "age1", "age2", "age3",
    "N_CNV", "LEN_CNV", "Array",
]


def load_split_ids(sample_ids_path: str, id_prefix: str = ID_PREFIX) -> dict[str, list[str]]:
    """Load the per-split participant ids from a sample-split pickle.

    Args:
        sample_ids_path: pickle with keys ``{train,val,test}_sample_ids`` holding ``"<prefix><IID>"`` strings.
        id_prefix: dataset prefix to keep; ids with other prefixes are ignored and the prefix is stripped.

    Returns:
        Dict split -> list of IIDs (strings, prefix removed), in pickle order.
    """
    with open(sample_ids_path, "rb") as f:
        sid_data = pickle.load(f)
    return {
        split: [s.replace(id_prefix, "") for s in sid_data[f"{split}_sample_ids"] if s.startswith(id_prefix)]
        for split in SPLITS
    }


def clean_master(master_df: pd.DataFrame, n_pcs: int = 10) -> pd.DataFrame:
    """Clean the master phenotype table (recode binaries, set missing to NaN, z-score quantitative columns).

    Args:
        master_df: master phenotype table as read from the TSV (``IID`` column + covariates + phenotypes).
        n_pcs: number of ``Global_PC*`` columns to keep (``Global_PC1`` ... ``Global_PC{n_pcs}``).

    Returns:
        Cleaned table with an ``ID`` column (string IID), covariates and phenotype columns.
    """
    master_df["IID"] = master_df["IID"].astype(int).astype(str)
    logger.info(f"Original master file shape: {master_df.shape}")
    if "population" in master_df.columns:
        dup = master_df["IID"].duplicated(keep=False)
        master_df = master_df[~(dup & (master_df["population"] == "-9"))]
    if master_df.duplicated(subset="IID").any():
        raise ValueError("Duplicate IIDs remain in the master file after removing population == '-9' duplicates")
    logger.info(f"Master file shape after removing duplicates: {master_df.shape}")
    master_df = master_df.reset_index(drop=True)
    master_df = master_df.rename(columns={"IID": "ID"})
    master_df = master_df.drop(columns=NON_PHENO_COLS, errors="ignore")

    master_df = master_df.loc[:, ~master_df.columns.str.startswith("PC")]
    extra_pcs = [
        c for c in master_df.columns
        if c.startswith("Global_PC") and c[len("Global_PC"):].isdigit() and int(c[len("Global_PC"):]) > n_pcs
    ]
    master_df = master_df.drop(columns=extra_pcs)
    logger.info(f"Shape after dropping non-phenotype and extra PC columns: {master_df.shape}")

    # Binary phenotypes: every value in {1, 2, -9} (1=control, 2=case, -9=missing).
    binary_cols = [col for col in master_df.columns if master_df[col].isin([1, 2, -9]).all()]
    logger.info(f"Binary columns: {len(binary_cols)}")
    master_df[binary_cols] = master_df[binary_cols].replace({1: 0, 2: 1})
    master_df = master_df.replace(-9, np.nan)
    master_df = master_df.replace("NA", np.nan)

    quant_cols = [col for col in master_df.columns if col not in binary_cols + ["ID", "sex"]]
    logger.info(f"Quantitative columns (z-scored on the full master file): {len(quant_cols)}")
    master_df[quant_cols] = master_df[quant_cols].astype(float)
    # Columns read as strings (e.g. because they contain "NA") keep "-9" as a value: the paper pipeline z-scores
    # them as -9.0 (e.g. BMI). Kept for reproducibility; flagged here.
    n_minus9 = (master_df[quant_cols] == -9).sum()
    n_minus9 = n_minus9[n_minus9 > 0]
    if len(n_minus9):
        logger.warning(
            f"{len(n_minus9)} quantitative columns still contain -9 (string-typed in the master file), treated "
            f"as real values: {n_minus9.sort_values(ascending=False).head(10).to_dict()}"
        )
    means = master_df[quant_cols].mean()
    stds = master_df[quant_cols].std()
    master_df[quant_cols] = (master_df[quant_cols] - means) / stds
    return master_df


def build_split_tables(
    master_path: str,
    sample_ids_path: str,
    n_pcs: int = 10,
    id_prefix: str = ID_PREFIX,
) -> dict[str, pd.DataFrame]:
    """Read and clean the master file, then subset it to each split.

    Args:
        master_path: tab-separated master phenotype file with an ``IID`` column.
        sample_ids_path: sample-split pickle (see ``load_split_ids``).
        n_pcs: number of ``Global_PC*`` columns to keep.
        id_prefix: dataset prefix of the ids in the split pickle.

    Returns:
        Dict split -> cleaned table restricted to that split's samples (master-file row order).
    """
    try:
        import polars as pl
    except ImportError as e:
        raise ImportError("prepare_splits needs polars (a core dependency) to read the master file: run `uv sync`") from e

    logger.info(f"Reading master file {master_path}")
    master_df = pl.read_csv(master_path, separator="\t", infer_schema_length=None, try_parse_dates=False)
    master_df = clean_master(master_df.to_pandas(), n_pcs=n_pcs)

    split_ids = load_split_ids(sample_ids_path, id_prefix=id_prefix)
    tables = {split: master_df[master_df["ID"].isin(ids)] for split, ids in split_ids.items()}
    for split, df in tables.items():
        logger.info(f"{split}: {len(df):,} samples ({len(split_ids[split]):,} {id_prefix}* ids in split pickle)")
    return tables


def main(
    out_dir: str,
    master_path: str | None = None,
    sample_ids_path: str | None = None,
    out_template: str = "{split}_pheno.csv",
    n_pcs: int = 10,
    id_prefix: str = ID_PREFIX,
):
    """Write cleaned per-split phenotype CSVs.

    Args:
        out_dir: output directory.
        master_path: master phenotype TSV (default: ``$MASTER_PHENO_PATH``).
        sample_ids_path: sample-split pickle (default: ``$SAMPLE_IDS_PATH``).
        out_template: output file name, ``{split}`` is replaced by train/val/test.
        n_pcs: number of ``Global_PC*`` columns to keep.
        id_prefix: dataset prefix of the ids in the split pickle.
    """
    master_path = master_path or os.environ.get("MASTER_PHENO_PATH")
    sample_ids_path = sample_ids_path or os.environ.get("SAMPLE_IDS_PATH")
    if not master_path:
        raise ValueError("Pass --master_path or set MASTER_PHENO_PATH")
    if not sample_ids_path:
        raise ValueError("Pass --sample_ids_path or set SAMPLE_IDS_PATH")

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    tables = build_split_tables(master_path, sample_ids_path, n_pcs=n_pcs, id_prefix=id_prefix)
    for split, df in tables.items():
        out_path = os.path.join(out_dir, out_template.format(split=split))
        df.to_csv(out_path, index=False)
        logger.info(f"Saved {df.shape} -> {out_path}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    Fire(main)
