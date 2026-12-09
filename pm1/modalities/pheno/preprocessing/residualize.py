"""Residualize phenotypes on covariates (age, sex, genetic PCs) with out-of-fold models on the train split.

Step 2 of the phenotype pipeline. Inputs are the per-split CSVs from ``prepare_splits`` (``ID`` column,
covariates, one column per GBE id). Every column that is not ``ID``, a covariate or a ``Global_PC*`` column
is residualized:

    * continuous (and untyped) phenotypes: OLS on ``[1, covariates]``; residual / std(residual);
    * binary phenotypes (0/1): logistic regression (Newton-Raphson, unregularized);
      Pearson residual ``(y - p) / sqrt(p (1 - p) + 1e-8)``.

Rows with any missing covariate or a missing phenotype value keep their input value (NaN for the latter).
On the train split each sample's residual comes from a model fit on the other ``n_folds - 1`` folds
(``KFold(shuffle=True, random_state=42)`` over that phenotype's complete cases); val / test use models fit
on the full train split. Columns with too few complete cases, constant binary columns and "binary" columns
not coded 0/1 are left unchanged (logged as skipped).

Outputs in ``out_dir``:
    ``{split}_pheno_residualized.csv``     same columns as the input, phenotypes replaced by residuals
                                           -> ``fit_categories --train_file/--val_file`` (with ``--residualized``)
    ``{split}_pheno_covariate_preds.csv``  covariate-model fitted values (OLS: X @ beta, logistic: p_hat;
                                           OOF on train) -> ``save_raw_phenotypes``
    ``residualized_columns_info.json``     input columns-info plus ``residualized_features`` (all residualized
                                           columns) and ``all_residualized_features`` (minus ``--drop_features``
                                           and untyped columns) -> ``fit_categories --columns_info_file`` and
                                           ``save_raw_phenotypes --columns_info_path``
    ``covariate_metrics_test.csv``         test-split R^2 (continuous) / ROC-AUC (binary) of the covariate models

Phenotype types come from ``--columns_info_path`` (JSON with ``continuous_features`` and ``binary_features``).
The paper used the columns-info written by an earlier phenotype autoencoder run on the same split CSVs; if the
flag is omitted the types are inferred with the same rule ``fit_categories`` uses (columns constant on train are
untyped, columns with exactly two distinct values on train+val are binary, the rest continuous).

Example (paper: the split CSVs and ``$SAMPLE_IDS_PATH`` are the white-British 80/10/10 split; the same
outputs feed the phenotype encoder and the phenotype store):

    uv run python -m pm1.modalities.pheno.preprocessing.residualize \
        --input_template /path/to/pheno/{split}_pheno.csv \
        --out_dir /path/to/pheno/residualized \
        --sample_ids_path $SAMPLE_IDS_PATH
"""

import json
import logging
import os
import pickle
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from fire import Fire
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from tqdm.auto import tqdm

logger = logging.getLogger(__name__)

# Features constant on the paper's train split (untyped in its columns-info); excluded from the feature list.
PAPER_DROP_FEATURES = (
    "BIN101300", "BIN104040", "BIN20123", "BIN20124", "BIN20125",
    "BIN_FC10020543", "BIN_FC20001707", "INI5215",
)


def _as_list(value) -> list:
    """Turn a comma-separated string, tuple or list (as Fire may pass them) into a list of strings."""
    if value is None:
        return []
    if isinstance(value, str):
        return [v.strip() for v in value.split(",") if v.strip()]
    return [str(v) for v in value]


def _logistic_fit(X: np.ndarray, y: np.ndarray, max_iter: int = 25, tol: float = 1e-7) -> np.ndarray:
    """Fit an unregularized logistic regression with Newton-Raphson (IRLS).

    Args:
        X: design matrix including the intercept column, shape (n, p).
        y: 0/1 targets, shape (n,).
        max_iter: maximum number of Newton steps.
        tol: stop when the largest coefficient update is below this value.

    Returns:
        Coefficients, shape (p,).
    """
    beta = np.zeros(X.shape[1])
    for _ in range(max_iter):
        eta = np.clip(X @ beta, -30.0, 30.0)
        mu = 1.0 / (1.0 + np.exp(-eta))
        w = mu * (1.0 - mu) + 1e-8   # working weights; eps avoids exact 0/1
        Xw = X * w[:, None]
        XtWX = X.T @ Xw
        grad = X.T @ (y - mu)
        try:
            delta = np.linalg.solve(XtWX, grad)
        except np.linalg.LinAlgError:
            break
        beta = beta + delta
        if np.max(np.abs(delta)) < tol:
            break
    return beta


def _logistic_predict(beta: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Predict P(y=1) for design matrix X (with intercept column)."""
    return 1.0 / (1.0 + np.exp(-np.clip(X @ beta, -500.0, 500.0)))


def fit_residualizers(
    df: pd.DataFrame,
    covariate_cols: list,
    continuous_cols: list,
    binary_cols: list,
    unknown_cols: list,
    show_progress: bool = True,
    verbose: bool = True,
) -> dict:
    """Fit one covariate model per phenotype on ``df`` (used for val/test via ``apply_residualizers``).

    Args:
        df: training table with covariate and phenotype columns.
        covariate_cols: covariate column names.
        continuous_cols: continuous phenotypes (OLS).
        binary_cols: binary 0/1 phenotypes (logistic).
        unknown_cols: untyped phenotypes (OLS fallback).
        show_progress: show tqdm progress bars.
        verbose: log skipped columns.

    Returns:
        Dict column -> ``{"type": "ols", "beta", "resid_std"}``, ``{"type": "logistic", "beta"}`` or
        ``{"type": "skipped"}``.
    """
    X_all = df[covariate_cols].values.astype(float)
    covariate_mask = ~np.isnan(X_all).any(axis=1)
    n_covar = len(covariate_cols)
    models = {}

    pbar = tqdm(
        list(continuous_cols) + list(unknown_cols),
        desc="Fitting continuous/unknown",
        disable=not show_progress,
    )
    for col in pbar:
        pbar.set_postfix_str(col)
        y = pd.to_numeric(df[col], errors="coerce").values.astype(float)
        mask = covariate_mask & ~np.isnan(y)
        if mask.sum() <= n_covar + 1:
            if verbose:
                logger.info(f"[skip] {col}: not enough complete cases ({mask.sum()})")
            models[col] = {"type": "skipped"}
            continue
        X = np.c_[np.ones(mask.sum()), X_all[mask]]
        beta, *_ = np.linalg.lstsq(X, y[mask], rcond=None)
        resid_std = float(np.std(y[mask] - X @ beta).clip(1e-6))
        models[col] = {"type": "ols", "beta": beta, "resid_std": resid_std}

    pbar = tqdm(
        list(binary_cols),
        desc="Fitting binary",
        disable=not show_progress,
    )
    for col in pbar:
        pbar.set_postfix_str(col)
        y = pd.to_numeric(df[col], errors="coerce").values.astype(float)
        mask = covariate_mask & ~np.isnan(y)
        if mask.sum() <= n_covar + 1:
            if verbose:
                logger.info(f"[skip] {col}: not enough complete cases ({mask.sum()})")
            models[col] = {"type": "skipped"}
            continue
        y_obs = y[mask]
        uniq = np.unique(y_obs)
        if len(uniq) < 2:
            if verbose:
                logger.info(f"[skip] {col}: constant column")
            models[col] = {"type": "skipped"}
            continue
        if len(uniq) != 2 or not np.all(np.isin(uniq, [0.0, 1.0])):
            if verbose:
                logger.info(f"[skip] {col}: not binary, unique values={uniq[:10]}")
            models[col] = {"type": "skipped"}
            continue
        X = np.c_[np.ones(mask.sum()), X_all[mask]]
        beta = _logistic_fit(X, y_obs)
        models[col] = {"type": "logistic", "beta": beta}

    return models


def apply_covariate_predictions(
    df: pd.DataFrame,
    models: dict,
    covariate_cols: list,
    show_progress: bool = True,
) -> pd.DataFrame:
    """Return ``df`` with each modelled phenotype replaced by its covariate-model fitted value.

    OLS columns get ``X @ beta``, logistic columns ``p_hat``; rows without complete covariates/phenotype get
    NaN. Skipped columns, ``ID`` and covariates are kept unchanged.

    Args:
        df: table to predict on.
        models: output of ``fit_residualizers``.
        covariate_cols: covariate column names.
        show_progress: show a tqdm progress bar.

    Returns:
        Copy of ``df`` with fitted values.
    """
    X_all = df[covariate_cols].values.astype(float)
    covariate_mask = ~np.isnan(X_all).any(axis=1)
    result = df.copy()

    active_cols = [c for c, m in models.items() if m["type"] != "skipped"]
    pbar = tqdm(active_cols, desc="Computing covariate predictions", disable=not show_progress)
    for col in pbar:
        pbar.set_postfix_str(col)
        if col not in df.columns:
            continue
        m = models[col]
        y = pd.to_numeric(df[col], errors="coerce").values.astype(float)
        mask = covariate_mask & ~np.isnan(y)
        if mask.sum() == 0:
            result[col] = np.nan
            continue
        X = np.c_[np.ones(mask.sum()), X_all[mask]]
        if m["type"] == "ols":
            result.loc[mask, col] = X @ m["beta"]
            result.loc[~mask, col] = np.nan
        elif m["type"] == "logistic":
            result.loc[mask, col] = _logistic_predict(m["beta"], X)
            result.loc[~mask, col] = np.nan

    return result


def apply_residualizers(
    df: pd.DataFrame,
    models: dict,
    covariate_cols: list,
    show_progress: bool = True,
) -> pd.DataFrame:
    """Residualize ``df`` (e.g. val or test) with models fit by ``fit_residualizers``.

    Args:
        df: table to residualize.
        models: output of ``fit_residualizers``.
        covariate_cols: covariate column names.
        show_progress: show a tqdm progress bar.

    Returns:
        Copy of ``df`` with standardized OLS residuals / Pearson residuals; ``ID``, covariates, skipped
        columns and incomplete rows are unchanged.
    """
    X_all = df[covariate_cols].values.astype(float)
    covariate_mask = ~np.isnan(X_all).any(axis=1)
    result = df.copy()

    active_cols = [c for c, m in models.items() if m["type"] != "skipped"]
    pbar = tqdm(active_cols, desc="Applying residualizers", disable=not show_progress)
    for col in pbar:
        pbar.set_postfix_str(col)
        if col not in df.columns:
            continue
        m = models[col]
        y = pd.to_numeric(df[col], errors="coerce").values.astype(float)
        mask = covariate_mask & ~np.isnan(y)
        if mask.sum() == 0:
            continue
        if m["type"] == "ols":
            X = np.c_[np.ones(mask.sum()), X_all[mask]]
            resid = y[mask] - X @ m["beta"]
            result.loc[mask, col] = resid / m["resid_std"]
        elif m["type"] == "logistic":
            X = np.c_[np.ones(mask.sum()), X_all[mask]]
            p_hat = _logistic_predict(m["beta"], X)
            result.loc[mask, col] = (y[mask] - p_hat) / np.sqrt(p_hat * (1.0 - p_hat) + 1e-8)

    return result


def residualize_oof(
    df: pd.DataFrame,
    covariate_cols: list,
    continuous_cols: list,
    binary_cols: list,
    unknown_cols: list,
    n_folds: int = 5,
    show_progress: bool = True,
    verbose: bool = True,
) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Out-of-fold residualization of the training split.

    Each sample's residual comes from a model fit on the other ``n_folds - 1`` folds of that phenotype's
    complete cases, avoiding in-sample bias. Models refit on the full ``df`` are returned for val/test.

    Args:
        df: training table.
        covariate_cols: covariate column names.
        continuous_cols: continuous phenotypes (OLS).
        binary_cols: binary 0/1 phenotypes (logistic).
        unknown_cols: untyped phenotypes (OLS fallback).
        n_folds: number of folds.
        show_progress: show tqdm progress bars.
        verbose: log skipped columns.

    Returns:
        ``(result, models, preds)``: residualized copy of ``df``, full-train models, and OOF covariate
        predictions in the same layout as ``result``.
    """
    X_all = df[covariate_cols].values.astype(float)
    covariate_mask = ~np.isnan(X_all).any(axis=1)
    n_covar = len(covariate_cols)
    result = df.copy()
    preds = df.copy()
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)

    # Continuous + unknown: OLS OOF
    pbar = tqdm(
        list(continuous_cols) + list(unknown_cols),
        desc=f"OOF continuous/unknown ({n_folds}-fold)",
        disable=not show_progress,
    )
    for col in pbar:
        pbar.set_postfix_str(col)
        y = pd.to_numeric(df[col], errors="coerce").values.astype(float)
        mask = covariate_mask & ~np.isnan(y)
        if mask.sum() <= n_covar + 1:
            if verbose:
                logger.info(f"[skip] {col}: not enough complete cases ({mask.sum()})")
            continue
        idx = np.where(mask)[0]
        X_sub = X_all[idx]
        y_sub = y[idx]
        residuals = np.empty(len(idx))
        fitted = np.empty(len(idx))
        for tr, val in kf.split(idx):
            X_tr = np.c_[np.ones(len(tr)), X_sub[tr]]
            X_val = np.c_[np.ones(len(val)), X_sub[val]]
            beta, *_ = np.linalg.lstsq(X_tr, y_sub[tr], rcond=None)
            fitted[val] = X_val @ beta
            residuals[val] = y_sub[val] - fitted[val]
        resid_std = float(np.std(residuals).clip(1e-6))
        result.loc[mask, col] = residuals / resid_std
        preds.loc[mask, col] = fitted
        preds.loc[~mask, col] = np.nan

    # Binary: logistic OOF
    pbar = tqdm(
        list(binary_cols),
        desc=f"OOF binary ({n_folds}-fold)",
        disable=not show_progress,
    )
    for col in pbar:
        pbar.set_postfix_str(col)
        y = pd.to_numeric(df[col], errors="coerce").values.astype(float)
        mask = covariate_mask & ~np.isnan(y)
        if mask.sum() <= n_covar + 1:
            if verbose:
                logger.info(f"[skip] {col}: not enough complete cases ({mask.sum()})")
            continue
        y_obs = y[mask]
        uniq = np.unique(y_obs)
        if len(uniq) < 2:
            if verbose:
                logger.info(f"[skip] {col}: constant column")
            continue
        if len(uniq) != 2 or not np.all(np.isin(uniq, [0.0, 1.0])):
            if verbose:
                logger.info(f"[skip] {col}: not binary, unique values={uniq[:10]}")
            continue
        idx = np.where(mask)[0]
        X_sub = X_all[idx]
        residuals = np.empty(len(idx))
        p_hats = np.empty(len(idx))
        for tr, val in kf.split(idx):
            X_tr = np.c_[np.ones(len(tr)), X_sub[tr]]
            X_val = np.c_[np.ones(len(val)), X_sub[val]]
            beta = _logistic_fit(X_tr, y_obs[tr])
            p_hat = _logistic_predict(beta, X_val)
            p_hats[val] = p_hat
            residuals[val] = (y_obs[val] - p_hat) / np.sqrt(p_hat * (1.0 - p_hat) + 1e-8)
        result.loc[mask, col] = residuals
        preds.loc[mask, col] = p_hats
        preds.loc[~mask, col] = np.nan

    logger.info("Fitting full-train models for val/test application...")
    models = fit_residualizers(
        df, covariate_cols, continuous_cols, binary_cols, unknown_cols,
        show_progress=show_progress, verbose=verbose,
    )

    return result, models, preds


def compute_metrics(
    df: pd.DataFrame,
    models: dict,
    covariate_cols: list,
) -> pd.DataFrame:
    """Covariate-model fit on ``df``: R^2 for OLS columns, ROC-AUC for logistic columns.

    Args:
        df: evaluation table (typically the raw test split).
        models: output of ``fit_residualizers``.
        covariate_cols: covariate column names.

    Returns:
        DataFrame with columns ``col, type, metric, value, n``.
    """
    X_all = df[covariate_cols].values.astype(float)
    covariate_mask = ~np.isnan(X_all).any(axis=1)
    records = []

    for col, m in models.items():
        if m["type"] == "skipped" or col not in df.columns:
            continue
        y = pd.to_numeric(df[col], errors="coerce").values.astype(float)
        mask = covariate_mask & ~np.isnan(y)
        if mask.sum() == 0:
            continue
        X = np.c_[np.ones(mask.sum()), X_all[mask]]
        y_obs = y[mask]

        if m["type"] == "ols":
            y_hat = X @ m["beta"]
            ss_res = np.sum((y_obs - y_hat) ** 2)
            ss_tot = np.sum((y_obs - y_obs.mean()) ** 2)
            value = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
            records.append({"col": col, "type": "continuous", "metric": "r2",
                            "value": value, "n": int(mask.sum())})

        elif m["type"] == "logistic":
            p_hat = _logistic_predict(m["beta"], X)
            try:
                value = float(roc_auc_score(y_obs, p_hat))
            except ValueError:
                value = float("nan")
            records.append({"col": col, "type": "binary", "metric": "roc_auc",
                            "value": value, "n": int(mask.sum())})

    return pd.DataFrame(records)


def infer_columns_info(train_df: pd.DataFrame, val_df: pd.DataFrame, feature_cols: Iterable[str]) -> dict:
    """Infer phenotype types like ``fit_categories`` does when no columns-info JSON is given.

    Columns constant on train are left untyped; of the rest, columns with exactly two distinct non-missing
    values on train+val are binary, the others continuous.

    Args:
        train_df: train split table.
        val_df: val split table.
        feature_cols: candidate phenotype columns.

    Returns:
        Dict with ``all_features`` (continuous then binary), ``continuous_features``, ``binary_features`` and
        ``cont_binary_split``.
    """
    feature_cols = [c for c in feature_cols if c in train_df.columns and c in val_df.columns]
    train_counts = train_df[feature_cols].nunique(dropna=True)
    kept = [c for c in feature_cols if train_counts[c] > 1]
    ncats = pd.concat([train_df[kept], val_df[kept]], axis=0).nunique(dropna=True)
    binary = [c for c in kept if ncats[c] == 2]
    binary_set = set(binary)
    continuous = [c for c in kept if c not in binary_set]
    return {
        "all_features": continuous + binary,
        "continuous_features": continuous,
        "binary_features": binary,
        "cont_binary_split": len(continuous),
    }


def load_sample_filter(sample_ids_path: str, splits: list[str], id_prefix: str = "ukb_") -> dict[str, set]:
    """Per-split IID sets from a sample-split pickle (``{split}_sample_ids`` with ``"<prefix><IID>"``)."""
    with open(sample_ids_path, "rb") as f:
        sid_data = pickle.load(f)
    return {
        split: {s[len(id_prefix):] for s in sid_data[f"{split}_sample_ids"] if s.startswith(id_prefix)}
        for split in splits
    }


def main(
    input_template: str,
    out_dir: str,
    columns_info_path: str | None = None,
    sample_ids_path: str | None = None,
    out_template: str = "{split}_pheno_residualized.csv",
    pred_template: str = "{split}_pheno_covariate_preds.csv",
    columns_info_out_name: str = "residualized_columns_info.json",
    metrics_out_name: str = "covariate_metrics_test.csv",
    splits: str = "train,val,test",
    n_folds: int = 5,
    covariates: str = "age,sex",
    n_pcs: int = 10,
    pc_prefix: str = "Global_PC",
    drop_features: str | tuple = PAPER_DROP_FEATURES,
    id_col: str = "ID",
    id_prefix: str = "ukb_",
):
    """Residualize per-split phenotype CSVs on covariates and write the columns-info JSON.

    Args:
        input_template: per-split input CSV path with a ``{split}`` placeholder (output of ``prepare_splits``).
        out_dir: output directory.
        columns_info_path: JSON with ``continuous_features`` / ``binary_features`` (paper: columns-info of the
            earlier phenotype-AC run). If omitted, types are inferred from train+val (see ``infer_columns_info``).
        sample_ids_path: optional sample-split pickle; keep only its ``"<id_prefix><IID>"`` samples per split
            (paper PM1 store: ``$SAMPLE_IDS_PATH``, white-British; paper CategoryAC inputs: not set).
        out_template: residualized CSV name (``{split}`` placeholder).
        pred_template: covariate-prediction CSV name (``{split}`` placeholder).
        columns_info_out_name: output columns-info JSON name.
        metrics_out_name: output test metrics CSV name.
        splits: comma-separated splits; ``train`` must come first.
        n_folds: number of out-of-fold folds on train.
        covariates: comma-separated non-PC covariate columns.
        n_pcs: number of genetic PCs used as covariates (``{pc_prefix}1`` ... ``{pc_prefix}{n_pcs}``).
        pc_prefix: PC column prefix; further PC columns are neither covariates nor residualized.
        drop_features: comma-separated features excluded from ``all_residualized_features`` (default: the 8
            features constant on the paper's train split). Untyped columns are always excluded.
        id_col: sample id column.
        id_prefix: dataset prefix of the ids in ``sample_ids_path``.
    """
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    split_list = _as_list(splits)
    if split_list[0] != "train":
        raise ValueError("'train' must be the first split in --splits")

    def in_path(split):
        return input_template.format(split, split=split)

    sample_filter = None
    if sample_ids_path is not None:
        sample_filter = load_sample_filter(sample_ids_path, split_list, id_prefix=id_prefix)
        logger.info(f"Sample filter counts: { {k: len(v) for k, v in sample_filter.items()} }")

    def read_split(split):
        df = pd.read_csv(in_path(split))
        if sample_filter is not None:
            before = len(df)
            df = df[df[id_col].astype(str).isin(sample_filter[split])].reset_index(drop=True)
            logger.info(f"{split}: sample filter {before} -> {len(df)} samples")
        return df

    ref_df = pd.read_csv(in_path(split_list[0]), nrows=0)
    covariate_cols = _as_list(covariates) + [f"{pc_prefix}{i}" for i in range(1, n_pcs + 1)]
    missing_cov = [c for c in covariate_cols if c not in ref_df.columns]
    if missing_cov:
        raise ValueError(f"Covariate columns missing from {in_path(split_list[0])}: {missing_cov}")
    all_pc_cols = [c for c in ref_df.columns if c.startswith(pc_prefix)]
    extra_pc_cols = [c for c in all_pc_cols if c not in covariate_cols]

    cols_to_residualize = [
        c for c in ref_df.columns
        if c not in {id_col} | set(covariate_cols) | set(extra_pc_cols)
    ]

    cached = {}
    if columns_info_path is not None:
        with open(columns_info_path) as f:
            columns_info = json.load(f)
    else:
        if "val" not in split_list:
            raise ValueError("Inferring feature types needs a 'val' split; pass --columns_info_path instead")
        logger.info("No --columns_info_path: inferring binary/continuous types from train+val")
        cached["train"], cached["val"] = read_split("train"), read_split("val")
        columns_info = infer_columns_info(cached["train"], cached["val"], cols_to_residualize)

    binary_set = set(columns_info["binary_features"])
    continuous_set = set(columns_info["continuous_features"])
    continuous_cols = [c for c in cols_to_residualize if c in continuous_set]
    binary_cols = [c for c in cols_to_residualize if c in binary_set]
    unknown_cols = [c for c in cols_to_residualize if c not in binary_set and c not in continuous_set]

    logger.info(f"Covariates ({len(covariate_cols)}): {covariate_cols}")
    logger.info(f"Columns to residualize: {len(cols_to_residualize)} total")
    logger.info(f"  Continuous : {len(continuous_cols)}")
    logger.info(f"  Binary     : {len(binary_cols)}")
    logger.info(f"  Unknown    : {len(unknown_cols)} (OLS fallback) {unknown_cols[:10]}")

    models = None
    test_df = None
    for split in split_list:
        logger.info(f"=== {split} ===")
        df = cached.pop(split) if split in cached else read_split(split)

        if split == "train":
            result, models, preds = residualize_oof(
                df, covariate_cols, continuous_cols, binary_cols, unknown_cols,
                n_folds=n_folds,
            )
        else:
            result = apply_residualizers(df, models, covariate_cols)
            preds = apply_covariate_predictions(df, models, covariate_cols)

        out_path = os.path.join(out_dir, out_template.format(split=split))
        result.to_csv(out_path, index=False)
        logger.info(f"Saved {result.shape} -> {out_path}")

        pred_path = os.path.join(out_dir, pred_template.format(split=split))
        preds.to_csv(pred_path, index=False)
        logger.info(f"Saved covariate predictions {preds.shape} -> {pred_path}")

        if split == "test":
            test_df = df

    if models is not None and test_df is not None:
        logger.info("Computing covariate-model metrics on the test split...")
        metrics_df = compute_metrics(test_df, models, covariate_cols)
        metrics_path = os.path.join(out_dir, metrics_out_name)
        metrics_df.to_csv(metrics_path, index=False)
        logger.info(f"Metrics saved to {metrics_path}")
        if len(metrics_df):
            logger.info("\n" + metrics_df.groupby("metric")["value"].describe().to_string())

    residualized_cols = sorted(
        (set(continuous_cols) | set(binary_cols) | set(unknown_cols)) & set(ref_df.columns)
    )
    drop_set = set(_as_list(drop_features)) | set(unknown_cols)
    all_residualized_features = sorted(set(residualized_cols) - drop_set)
    dropped = sorted(set(residualized_cols) & drop_set)
    if dropped:
        logger.info(f"Excluded from all_residualized_features: {dropped}")

    columns_info_out = dict(
        columns_info,
        residualized_features=residualized_cols,
        all_residualized_features=all_residualized_features,
    )
    ci_out_path = os.path.join(out_dir, columns_info_out_name)
    with open(ci_out_path, "w") as f:
        json.dump(columns_info_out, f, indent=2)
    logger.info(
        f"columns_info saved to {ci_out_path} ({len(residualized_cols)} residualized, "
        f"{len(all_residualized_features)} after filtering)"
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    Fire(main)
