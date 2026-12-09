"""Build the phenotype store PM1 reads as PHENO_DATA_PATH (pickled meta dict + float64 memmaps).

Step 3 of the phenotype pipeline. Combines, for the samples of ``$SAMPLE_IDS_PATH``:
    * the per-split phenotype CSVs before residualization (``prepare_splits`` output; raw values),
    * the residualized CSVs and covariate-prediction CSVs from ``residualize``,
    * the columns-info JSON from ``residualize`` (its ``all_residualized_features`` fixes the phenotypes and
      their order; ``binary_features`` sets ``is_binary``).

Outputs in ``out_dir`` (optional ``--suffix`` appended to every name):
    raw_pheno_data.meta               pickle -> set PHENO_DATA_PATH to this file
    raw_pheno_data.dat                np.memmap (n_samples, 1, n_pheno) float64, raw values (NaN -> 0)
    raw_residualized_pheno_data.dat   same layout, residualized values (NaN -> 0)
    raw_covariate_pheno_data.dat      same layout, covariate-model predictions (NaN -> 0)

Meta keys: ``mmap_path``/``data_path`` (raw .dat), ``resid_data_path``, ``covar_data_path``, ``columns_path``,
``shape`` (n, 1, n_pheno), ``dtype`` ("float64"), ``load_mode`` ("tensor"), ``sample_ids`` (object array of
``"ukb_<IID>"``; train, val, test rows in input-CSV order), ``pheno_ids``, ``pheno_names``, ``is_binary`` (n_pheno,)
bool, ``isna`` (n, 1, n_pheno) bool (raw value missing), ``missing`` (n, 1) bool (all phenotypes missing),
``control_case_ratio`` (1, n_binary) n_controls / n_cases, ``pway_to_pheno_map`` (n_pathways, n_pheno) int64.
Paths in the meta are absolute, so move the files only together with a rebuilt meta.

Consumers: ``pm1.utils.load_pheno_meta_data`` and ``pm1.fusion_model.data.mod_dataset.PhenoData`` (via
``pm1.pre_train``, ``pm1.fine_tune``, ``pm1.evaluate_pheno_pm1``, ``pm1.get_embeddings``,
``pm1.modalities.geno.training.train_pathways``).

Example:
    uv run python -m pm1.modalities.pheno.preprocessing.save_raw_phenotypes \
        --raw_template /path/to/pheno/{split}_pheno.csv \
        --resid_template /path/to/pheno/residualized/{split}_pheno_residualized.csv \
        --covar_template /path/to/pheno/residualized/{split}_pheno_covariate_preds.csv \
        --columns_info_path /path/to/pheno/residualized/residualized_columns_info.json \
        --out_dir /path/to/pheno_store

Reads env vars SAMPLE_IDS_PATH (pickle ``{train,val,test}_sample_ids``, ``"ukb_<IID>"``; only ``ukb_`` ids are
used and each must appear in the raw CSV of its split) and PHENO_CATEGORY_MAPPING_PATH (phenotype names).
Memory: holds three (n_samples, n_pheno) float64 arrays
(~9 GB each for the paper's 337,129 x 3,409 store).
"""

import ast
import json
import logging
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from fire import Fire
from tqdm import tqdm

load_dotenv()
logger = logging.getLogger(__name__)

SPLITS = ("train", "val", "test")
DTYPE = "float64"
ID_PREFIX = "ukb_"


def _fmt_ids(raw_ids, id_prefix: str = ID_PREFIX) -> np.ndarray:
    """Prefix sample ids with ``id_prefix`` (if not already) and return them as an object array."""
    ids = []
    for sid in raw_ids:
        s = str(sid)
        ids.append(s if s.startswith(id_prefix) else f"{id_prefix}{s}")
    return np.array(ids, dtype=object)


def build_pway_to_pheno_map(pway_path: str, pheno_ids: list[str]) -> np.ndarray:
    """(n_pathways, n_pheno) 0/1 matrix: 1 where the phenotype is listed in the pathway's ``phenos`` column.

    Same result as ``pm1.utils.build_pway_to_pheno_map`` (kept local to avoid importing torch).

    Args:
        pway_path: tab-separated pathway file with a ``phenos`` column of stringified lists of GBE ids.
        pheno_ids: phenotype ids (column order).

    Returns:
        int64 membership matrix.
    """
    pway_df = pd.read_csv(pway_path, sep="\t")
    pway_phenos = [ast.literal_eval(s) for s in pway_df["phenos"].tolist()]
    pid_to_idx = {pid: i for i, pid in enumerate(pheno_ids)}
    pmap = np.zeros((len(pway_df), len(pheno_ids)), dtype=np.int64)
    for i, rel_ids in enumerate(pway_phenos):
        for pid in rel_ids:
            if pid in pid_to_idx:
                pmap[i, pid_to_idx[pid]] = 1
    return pmap


def load_split_ids(sample_ids_path: str, id_prefix: str = ID_PREFIX) -> dict[str, set]:
    """Per-split IID sets (prefix stripped) from a sample-split pickle.

    Args:
        sample_ids_path: pickle with ``{train,val,test}_sample_ids`` holding ``"<prefix><IID>"`` strings.
        id_prefix: dataset prefix to keep; other ids are ignored.

    Returns:
        Dict split -> set of IID strings.
    """
    with open(sample_ids_path, "rb") as f:
        sid_data = pickle.load(f)
    return {
        split: {s[len(id_prefix):] for s in sid_data[f"{split}_sample_ids"] if s.startswith(id_prefix)}
        for split in SPLITS
    }


def load_pheno_names(pheno_ids: list[str], category_mapping_path: str, gbe_names_path: str | None = None) -> list[str]:
    """Human-readable phenotype names (stored in the meta as ``pheno_names``).

    Args:
        pheno_ids: GBE ids.
        category_mapping_path: CSV with ``gbe_id,gbe_name,category``; names get spaces replaced by underscores.
        gbe_names_path: optional TSV with ``#GBE_ID`` and ``GBE_NAME`` columns; takes precedence when given.

    Returns:
        One name per id (the id itself if no name is known).
    """
    if gbe_names_path is not None:
        gbe_df = pd.read_csv(gbe_names_path, sep="\t")
        names = dict(zip(gbe_df["#GBE_ID"], gbe_df["GBE_NAME"]))
    else:
        mapping = pd.read_csv(category_mapping_path)
        names = {gid: str(name).replace(" ", "_") for gid, name in zip(mapping["gbe_id"], mapping["gbe_name"])}
    return [names.get(pid, pid) for pid in pheno_ids]


def _align_rows(df, ids: np.ndarray, id_col: str, what: str, split: str):
    """Reorder/subset polars ``df`` to the sample order ``ids`` (strings); raise if any id is missing."""
    df_ids = np.asarray(df[id_col].cast(str).to_list(), dtype=object)
    if len(df_ids) == len(ids) and (df_ids == ids).all():
        return df
    idx = pd.Index(df_ids).get_indexer(ids)
    if (idx < 0).any():
        raise ValueError(f"{what} CSV for split '{split}' lacks {(idx < 0).sum()} samples of the raw CSV")
    import polars as pl

    return df.select(pl.all().gather(pl.Series(idx)))


def _load_split(
    split: str,
    pheno_ids: list[str],
    raw_path: str,
    resid_path: str,
    covar_path: str,
    keep_ids: set,
    binary_set: set[str] | None = None,
    id_col: str = "ID",
    id_prefix: str = ID_PREFIX,
):
    """Load one split as dense arrays.

    Args:
        split: split name (for messages).
        pheno_ids: phenotype columns, in output order.
        raw_path: raw (pre-residualization) CSV.
        resid_path: residualized CSV.
        covar_path: covariate-prediction CSV.
        keep_ids: IIDs to keep (raw CSV row order is preserved).
        binary_set: binary phenotypes; those coded {1, 2} in the raw CSV are recoded to 0/1.
        id_col: sample id column.
        id_prefix: prefix added to the ids in the output.

    Returns:
        ``(sample_ids, raw_vals, resid_vals, covar_vals, isna_mask)``; values are (n, n_pheno) float64 with NaN
        set to 0, ``isna_mask`` is True where the raw value was missing.
    """
    import polars as pl

    raw_df = pl.read_csv(raw_path, null_values=["NA", "", "-9"])
    raw_df = raw_df.filter(pl.col(id_col).cast(pl.Utf8).is_in(list(keep_ids)))
    resid_df = pl.read_csv(resid_path, null_values=["NA", ""])
    covar_df = pl.read_csv(covar_path, null_values=["NA", ""])

    raw_ids = np.asarray(raw_df[id_col].cast(pl.Utf8).to_list(), dtype=object)
    resid_df = _align_rows(resid_df, raw_ids, id_col, "Residualized", split)
    covar_df = _align_rows(covar_df, raw_ids, id_col, "Covariate-prediction", split)

    # Remap 1/2-encoded binary columns (1=control, 2=case) to 0/1; columns already 0/1 are untouched.
    binary_candidates = binary_set.intersection(pheno_ids) if binary_set is not None else pheno_ids
    for col in binary_candidates:
        if col not in raw_df.columns:
            continue
        non_null = raw_df[col].drop_nulls()
        if len(non_null) == 0:
            continue
        uniq = set(non_null.to_list())
        if uniq == {1, 2}:
            raw_df = raw_df.with_columns(
                pl.when(pl.col(col) == 2).then(1.0)
                .when(pl.col(col) == 1).then(0.0)
                .otherwise(None)
                .cast(pl.Float64)
                .alias(col)
            )

    sample_ids = _fmt_ids(raw_df[id_col].to_numpy(), id_prefix=id_prefix)

    missing_raw = [c for c in pheno_ids if c not in raw_df.columns]
    missing_resid = [c for c in pheno_ids if c not in resid_df.columns]
    missing_covar = [c for c in pheno_ids if c not in covar_df.columns]
    for what, missing in (("raw", missing_raw), ("residualized", missing_resid), ("covariate", missing_covar)):
        if missing:
            logger.warning(f"{split}: {len(missing)} phenotypes missing from the {what} CSV (set to NaN): {missing[:10]}")

    raw_df = raw_df.with_columns([pl.lit(None).cast(pl.Float64).alias(c) for c in missing_raw])
    resid_df = resid_df.with_columns([pl.lit(None).cast(pl.Float64).alias(c) for c in missing_resid])
    covar_df = covar_df.with_columns([pl.lit(None).cast(pl.Float64).alias(c) for c in missing_covar])

    raw_vals = raw_df.select(pheno_ids).cast(pl.Float64).to_numpy()
    resid_vals = resid_df.select(pheno_ids).cast(pl.Float64).to_numpy()
    covar_vals = covar_df.select(pheno_ids).cast(pl.Float64).to_numpy()

    isna_mask = np.isnan(raw_vals)
    raw_vals[isna_mask] = 0.0
    resid_vals[np.isnan(resid_vals)] = 0.0
    covar_vals[np.isnan(covar_vals)] = 0.0

    return sample_ids, raw_vals, resid_vals, covar_vals, isna_mask


def write_store(
    out_dir: str,
    suffix: str,
    columns_path: str,
    pheno_ids: list[str],
    all_raw: np.ndarray,
    all_resid: np.ndarray,
    all_covar: np.ndarray,
    all_isna: np.ndarray,
    sample_ids_arr: np.ndarray,
    is_binary: np.ndarray,
    pheno_names: list[str],
    pway_path: str,
) -> str:
    """Write the three memmaps and the meta pickle.

    Args:
        out_dir: output directory.
        suffix: appended to every file name.
        columns_path: columns-info JSON recorded in the meta.
        pheno_ids: phenotype ids (column order).
        all_raw: raw values, (n, n_pheno).
        all_resid: residualized values, (n, n_pheno).
        all_covar: covariate predictions, (n, n_pheno).
        all_isna: raw-missing mask, (n, n_pheno).
        sample_ids_arr: ``"ukb_<IID>"`` ids, (n,).
        is_binary: binary flag per phenotype, (n_pheno,).
        pheno_names: phenotype names.
        pway_path: pathway TSV (``phenos`` column) for ``pway_to_pheno_map``.

    Returns:
        Path of the meta pickle.
    """
    out_dir = Path(out_dir).resolve()
    out_meta = str(out_dir / f"raw_pheno_data{suffix}.meta")
    out_raw = str(out_dir / f"raw_pheno_data{suffix}.dat")
    out_resid = str(out_dir / f"raw_residualized_pheno_data{suffix}.dat")
    out_covar = str(out_dir / f"raw_covariate_pheno_data{suffix}.dat")

    n_total, n_pheno = all_raw.shape
    mmap_shape = (n_total, 1, n_pheno)
    size_gb = n_total * n_pheno * 8 / 1e9
    logger.info(f"Allocating memmaps {mmap_shape} ({size_gb:.1f} GB each)")

    raw_mmap = np.memmap(out_raw, mode="w+", dtype=DTYPE, shape=mmap_shape)
    resid_mmap = np.memmap(out_resid, mode="w+", dtype=DTYPE, shape=mmap_shape)
    covar_mmap = np.memmap(out_covar, mode="w+", dtype=DTYPE, shape=mmap_shape)

    raw_mmap[:, 0, :] = all_raw
    resid_mmap[:, 0, :] = all_resid
    covar_mmap[:, 0, :] = all_covar
    raw_mmap.flush()
    resid_mmap.flush()
    covar_mmap.flush()

    isna_arr = all_isna[:, np.newaxis, :]           # (n, 1, n_pheno)
    missing_arr = all_isna.all(axis=1)[:, np.newaxis]  # (n, 1)

    binary_idxs = np.where(is_binary)[0]
    n_binary = len(binary_idxs)
    cc_ratios = np.zeros(n_binary, dtype=np.float64)
    for k, bidx in enumerate(tqdm(binary_idxs, desc="control_case_ratio")):
        col = raw_mmap[:, 0, bidx]
        valid = ~isna_arr[:, 0, bidx]
        v = col[valid]
        n_pos = float((v == 1.0).sum())
        n_neg = float((v == 0.0).sum())
        cc_ratios[k] = n_neg / n_pos if n_pos > 0 else 0.0

    meta = {
        "mmap_path":          out_raw,
        "data_path":          out_raw,
        "resid_data_path":    out_resid,
        "covar_data_path":    out_covar,
        "columns_path":       str(Path(columns_path).resolve()),
        "shape":              mmap_shape,
        "dtype":              DTYPE,
        "load_mode":          "tensor",
        "sample_ids":         sample_ids_arr,
        "pheno_ids":          pheno_ids,
        "pheno_names":        pheno_names,
        "is_binary":          is_binary,
        "isna":               isna_arr,
        "missing":            missing_arr,
        "control_case_ratio": cc_ratios.reshape(1, -1),
        "pway_to_pheno_map":  build_pway_to_pheno_map(pway_path, pheno_ids),
    }
    with open(out_meta, "wb") as f:
        pickle.dump(meta, f)

    logger.info(f"  Raw data     : {out_raw}  shape={mmap_shape}")
    logger.info(f"  Residualized : {out_resid}")
    logger.info(f"  Covar preds  : {out_covar}")
    logger.info(f"  Meta         : {out_meta}")
    logger.info(f"  n_samples={n_total:,}  n_pheno={n_pheno}  binary={n_binary}")
    return out_meta


def main(
    raw_template: str,
    resid_template: str,
    covar_template: str,
    columns_info_path: str,
    out_dir: str,
    sample_ids_path: str | None = None,
    pway_path: str = "data/pathways_to_traits.tsv",
    category_mapping_path: str | None = None,
    gbe_names_path: str | None = None,
    suffix: str = "",
    id_col: str = "ID",
    id_prefix: str = ID_PREFIX,
):
    """Build the phenotype store.

    Args:
        raw_template: per-split raw phenotype CSV with a ``{split}`` placeholder (``prepare_splits`` output).
        resid_template: per-split residualized CSV (``residualize`` output), ``{split}`` placeholder.
        covar_template: per-split covariate-prediction CSV (``residualize`` output), ``{split}`` placeholder.
        columns_info_path: ``residualize``'s columns-info JSON (``all_residualized_features``, ``binary_features``).
        out_dir: output directory.
        sample_ids_path: sample-split pickle defining the store's samples (default: ``$SAMPLE_IDS_PATH``).
        pway_path: pathway TSV with a ``phenos`` column (default: shipped ``data/pathways_to_traits.tsv``).
        category_mapping_path: ``gbe_id,gbe_name,category`` CSV for phenotype names
            (default: ``$PHENO_CATEGORY_MAPPING_PATH`` or ``data/gbe_category_mapping.csv``).
        gbe_names_path: optional TSV (``#GBE_ID``, ``GBE_NAME``) overriding the names from the mapping.
        suffix: appended to output file names.
        id_col: sample id column of the CSVs.
        id_prefix: dataset prefix of the ids in the split pickle / store.
    """
    try:
        import polars  # noqa: F401
    except ImportError as e:
        raise ImportError("save_raw_phenotypes needs polars (a core dependency): run `uv sync`") from e

    sample_ids_path = sample_ids_path or os.environ.get("SAMPLE_IDS_PATH")
    if not sample_ids_path:
        raise ValueError("Pass --sample_ids_path or set SAMPLE_IDS_PATH")
    category_mapping_path = category_mapping_path or os.environ.get(
        "PHENO_CATEGORY_MAPPING_PATH", "data/gbe_category_mapping.csv"
    )
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    with open(columns_info_path) as f:
        columns_info = json.load(f)
    pheno_ids: list[str] = columns_info["all_residualized_features"]
    binary_set = set(columns_info["binary_features"])
    is_binary = np.array([pid in binary_set for pid in pheno_ids], dtype=bool)
    pheno_names = load_pheno_names(pheno_ids, category_mapping_path, gbe_names_path)
    logger.info(f"Phenotypes : {len(pheno_ids)}  (binary: {is_binary.sum()}, continuous: {(~is_binary).sum()})")

    keep_ids = load_split_ids(sample_ids_path, id_prefix=id_prefix)
    split_counts = {split: len(keep_ids[split]) for split in SPLITS}
    for split, n in split_counts.items():
        logger.info(f"  {split:5s}: {n:>7,}")
    n_total = sum(split_counts.values())
    logger.info(f"  total : {n_total:>7,}")

    def fmt(template, split):
        return template.format(split, split=split)

    all_sample_ids, all_raw_l, all_resid_l, all_covar_l, all_isna_l = [], [], [], [], []
    for split in SPLITS:
        logger.info(f"Loading split '{split}'")
        sids, raw, resid, covar, isna = _load_split(
            split, pheno_ids,
            fmt(raw_template, split), fmt(resid_template, split), fmt(covar_template, split),
            keep_ids[split], binary_set, id_col=id_col, id_prefix=id_prefix,
        )
        if len(sids) != split_counts[split]:
            raise ValueError(
                f"{split}: {split_counts[split] - len(sids)} of the {split_counts[split]} {id_prefix}* samples in "
                f"{sample_ids_path} are missing from {fmt(raw_template, split)}"
            )
        all_sample_ids.append(sids)
        all_raw_l.append(raw)
        all_resid_l.append(resid)
        all_covar_l.append(covar)
        all_isna_l.append(isna)

    sample_ids_arr = np.concatenate(all_sample_ids)
    all_raw = np.concatenate(all_raw_l)
    all_resid = np.concatenate(all_resid_l)
    all_covar = np.concatenate(all_covar_l)
    all_isna = np.concatenate(all_isna_l)
    assert len(sample_ids_arr) == n_total

    out_meta = write_store(
        out_dir, suffix, columns_info_path, pheno_ids, all_raw, all_resid, all_covar, all_isna,
        sample_ids_arr, is_binary, pheno_names, pway_path,
    )
    logger.info(f"Done. Set PHENO_DATA_PATH={out_meta}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    Fire(main)
