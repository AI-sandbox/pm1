"""Train PM1's phenotype encoder: one AutoComplete autoencoder per phenotype category (CategoryAC).

Phenotype columns are grouped into categories via the GBE category mapping
(``gbe_id,gbe_name,category`` CSV, default ``$PHENO_CATEGORY_MAPPING_PATH``). Each category gets its own
AutoComplete autoencoder with a ``--latent_dim``-dimensional bottleneck; all are trained jointly with a
copy-masking objective. Run from the repo root.

Inputs: per-split CSVs with an ``ID`` column (``--id_name``) plus one column per phenotype (GBE id as
header, NaN for missing). Extra columns (e.g. covariates) are ignored when ``--columns_info_file`` is given.

Outputs, in ``{save_dir}/{timestamp}_CategoryAC_{config_name}/``: ``best_model.pth`` (state dict),
``best_model.json`` (loss history), ``category_info.json`` (categories, feature order, train mean/std;
needed by extract_category_embeddings), ``columns_info.json`` (copy of category_info) and ``args.json``.

Paper setup (64 latent dims on covariate-residualized phenotypes, all features treated as continuous):

    uv run python -m pm1.modalities.pheno.fit_categories \
      --train_file <data_dir>/train_pheno_residualized.csv \
      --val_file <data_dir>/val_pheno_residualized.csv \
      --columns_info_file <data_dir>/residualized_columns_info.json \
      --save_dir <results_dir> \
      --residualized \
      --latent_dim 64 \
      --config_name category_ac_64latent_v4

``--columns_info_file`` is a JSON with ``continuous_features``, ``binary_features`` and the feature list
(``all_residualized_features`` under ``--residualized``, else ``all_features``); it fixes the feature set
and order. The paper run passed it. Without it, features are inferred from the training data (constant
columns dropped, columns with 2 unique values treated as binary), which yields a different feature set.

Optional W&B logging: add ``--use_wandb --wandb_project <project>`` (requires ``pip install wandb``).

To resume training from a previous run directory:

    uv run python -m pm1.modalities.pheno.fit_categories <same args as above> \
      --config_name category_ac_64latent_v4_resume \
      --resume_from_checkpoint_dir <results_dir>/<run_name>
"""

import argparse
import datetime
import json
import os
import random
from time import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv

try:
    import wandb
except ImportError:
    wandb = None

try:
    from .category_ac import (
        CategoryAutoComplete,
        build_category_info,
        compute_category_loss,
        load_category_mapping,
        selected_feature_order,
    )
    from .dataset import CopymaskDataset
except ImportError:
    from category_ac import (
        CategoryAutoComplete,
        build_category_info,
        compute_category_loss,
        load_category_mapping,
        selected_feature_order,
    )
    from dataset import CopymaskDataset


load_dotenv()

DEFAULT_CATEGORY_MAPPING_FILE = os.environ.get("PHENO_CATEGORY_MAPPING_PATH", "data/gbe_category_mapping.csv")


def seed_everything(seed: int):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def load_feature_config(columns_info_path: str, feature_key: str = "all_features") -> dict:
    with open(columns_info_path) as f:
        raw = json.load(f)

    feature_order = raw.get(feature_key)
    if not feature_order:
        raise ValueError(f"Feature key {feature_key!r} was not found in {columns_info_path}")

    continuous_lookup = set(raw.get("continuous_features", []))
    binary_lookup = set(raw.get("binary_features", []))
    continuous_features = [feature for feature in feature_order if feature in continuous_lookup]
    binary_features = [feature for feature in feature_order if feature in binary_lookup]
    untyped = [
        feature for feature in feature_order
        if feature not in continuous_lookup and feature not in binary_lookup
    ]
    if untyped:
        raise ValueError(
            f"{len(untyped)} features in {columns_info_path} lack continuous/binary type. "
            f"Examples: {untyped[:10]}"
        )

    return {
        "all_features": list(feature_order),
        "continuous_features": continuous_features,
        "binary_features": binary_features,
        "cont_binary_split": len(continuous_features),
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Train one phenotype AC per GBE category in a single job.")
    parser.add_argument("--train_file", required=True, help="Training-split phenotype CSV (ID column + one column per phenotype).")
    parser.add_argument("--val_file", required=True, help="Validation-split phenotype CSV (same columns as --train_file).")
    parser.add_argument("--save_dir", required=True, help="Parent directory; a timestamped run directory is created inside.")
    parser.add_argument(
        "--category_mapping_file",
        default=DEFAULT_CATEGORY_MAPPING_FILE,
        help="CSV with gbe_id,category columns (default: $PHENO_CATEGORY_MAPPING_PATH or data/gbe_category_mapping.csv).",
    )
    parser.add_argument(
        "--columns_info_file",
        default=None,
        help="JSON with feature order and continuous_features/binary_features. If omitted, inferred from data.",
    )
    parser.add_argument("--id_name", default="ID")

    parser.add_argument("--config_name", default="category_ac_64latent")
    parser.add_argument("--latent_dim", type=int, default=64)
    parser.add_argument("--depth", type=int, default=5)
    parser.add_argument("--n_multiples", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=10000)
    parser.add_argument("--lr", type=float, default=0.04774962047798418)
    parser.add_argument("--momentum", type=float, default=0.8)
    parser.add_argument("--copymask_amount", type=float, default=0.3)
    parser.add_argument("--early_stopping_patience", type=int, default=500)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")

    parser.add_argument("--residualized", action="store_true")
    parser.add_argument("--include_unmapped_category", action="store_true")
    parser.add_argument("--use_bce_pos_weight", action="store_true")

    parser.add_argument("--use_wandb", action="store_true")
    parser.add_argument("--wandb_project", default="phe2phe")
    parser.add_argument("--wandb_logs_dir", default=None, help="Local W&B log directory (default: wandb's own default).")

    parser.add_argument(
        "--resume_from_checkpoint_dir",
        default="",
        help="Directory with best_model.pth, best_model.json, category_info.json from a prior fit_categories run.",
    )
    parser.add_argument("--resume_lr", type=float, default=None, help="Override LR when resuming (default: keep CLI --lr).")
    parser.add_argument("--resume_batch_size", type=int, default=None, help="Override batch size when resuming.")
    parser.add_argument("--resume_momentum", type=float, default=None, help="Override momentum when resuming.")
    return parser.parse_args()


def apply_mode_defaults(args):
    if args.residualized:
        if not args.config_name.endswith("_residualized"):
            args.config_name = f"{args.config_name}_residualized"
        if args.use_bce_pos_weight:
            print("--use_bce_pos_weight is ignored under --residualized.")
            args.use_bce_pos_weight = False
    return args


def load_split_table(path: str, id_name: str) -> pd.DataFrame:
    print(f"Reading {path}")
    return pd.read_csv(path).set_index(id_name)


def resolve_feature_order(args, train_tab: pd.DataFrame, val_tab: pd.DataFrame):
    if args.columns_info_file:
        feature_key = "all_residualized_features" if args.residualized else "all_features"
        columns_info = load_feature_config(args.columns_info_file, feature_key=feature_key)
        expected = columns_info["all_features"]
        missing_train = [feature for feature in expected if feature not in train_tab.columns]
        missing_val = [feature for feature in expected if feature not in val_tab.columns]
        if missing_train or missing_val:
            raise RuntimeError(
                f"Feature metadata expects {len(expected)} features, but some are missing. "
                f"Train examples: {missing_train[:10]} | val examples: {missing_val[:10]}"
            )
        train_tab = train_tab[expected]
        val_tab = val_tab[expected]
        return train_tab, val_tab, columns_info

    unique_counts = train_tab.nunique(dropna=True)
    constant_cols = unique_counts[unique_counts <= 1].index.tolist()
    if constant_cols:
        print(f"Dropping {len(constant_cols)} constant training columns")
        train_tab = train_tab.drop(columns=constant_cols)
        val_tab = val_tab.drop(columns=constant_cols, errors="ignore")

    common_cols = [column for column in train_tab.columns if column in val_tab.columns]
    train_tab = train_tab[common_cols]
    val_tab = val_tab[common_cols]

    full_tab = pd.concat([train_tab, val_tab], axis=0)
    ncats = full_tab.nunique(dropna=True)
    binary_features = ncats[ncats == 2].index.tolist()
    continuous_features = [column for column in common_cols if column not in set(binary_features)]
    feature_order = continuous_features + binary_features
    columns_info = {
        "all_features": feature_order,
        "continuous_features": continuous_features,
        "binary_features": binary_features,
        "cont_binary_split": len(continuous_features),
    }
    train_tab = train_tab[feature_order]
    val_tab = val_tab[feature_order]
    return train_tab, val_tab, columns_info


def make_pos_weight(train_df: pd.DataFrame, binary_features: List[str], device: torch.device):
    if not binary_features:
        return None
    weights = []
    for feature in binary_features:
        values = train_df[feature].dropna().values
        if len(values) == 0:
            weights.append(1.0)
            continue
        positives = np.sum(values > 0.5)
        negatives = np.sum(values <= 0.5)
        weights.append(float(negatives / positives) if positives > 0 else 1.0)
    return torch.tensor(weights, device=device, dtype=torch.float32)


def _val_loss_from_hist_epoch(epoch_entry):
    """Supports category AC history (dict with 'loss') or legacy list-of-batch-loss losses."""
    if isinstance(epoch_entry, dict):
        return float(epoch_entry["loss"])
    return float(np.mean(epoch_entry))


def _assert_ckpt_hyperparams_match_args(ckpt_ci: dict, args) -> None:
    for key in ("latent_dim", "depth", "n_multiples"):
        if ckpt_ci.get(key) != getattr(args, key):
            raise ValueError(
                f"Checkpoint {key} mismatch: checkpoint has {ckpt_ci.get(key)!r}, "
                f"CLI has {getattr(args, key)!r}"
            )


def load_checkpoint_category_layout(
    checkpoint_dir: str,
    args,
    train_tab: pd.DataFrame,
) -> Tuple[dict, List[dict], List[str], List[str], List[str]]:
    """
    Load categories + tensor column order from the checkpoint's category_info.json.

    Required for resume when phenotype metadata or gbe_category_mapping.csv drift (e.g. a phenotype was
    previously unmapped and omitted from the tensor; rebuilding categories would change widths and break
    weight loading).
    """
    ci_path = os.path.join(checkpoint_dir, "category_info.json")
    if not os.path.isfile(ci_path):
        raise FileNotFoundError(f"Resume checkpoint missing category_info.json: {ci_path}")
    with open(ci_path) as f:
        ckpt_ci = json.load(f)
    _assert_ckpt_hyperparams_match_args(ckpt_ci, args)

    categories = ckpt_ci["categories"]
    selected_features = list(ckpt_ci["all_features"])
    missing = [c for c in selected_features if c not in train_tab.columns]
    if missing:
        raise RuntimeError(
            f"Resume checkpoint expects {len(missing)} phenotype column(s) missing from train table. "
            f"Examples: {missing[:15]}"
        )
    unmapped_features = list(ckpt_ci.get("unmapped_features", []))
    mapping_features_not_in_data = list(ckpt_ci.get("mapping_features_not_in_data", []))
    return ckpt_ci, categories, selected_features, unmapped_features, mapping_features_not_in_data


def main():
    args = apply_mode_defaults(parse_args())
    device = torch.device(args.device)
    print(f"Using device: {device}")
    print(json.dumps(vars(args), indent=2))

    if args.use_wandb and wandb is None:
        raise RuntimeError("wandb is not installed, but --use_wandb was passed")

    if args.seed != -1:
        seed_everything(args.seed)

    start_epoch = 0
    hyperparam_suffix = ""
    if args.resume_from_checkpoint_dir:
        overrides = []
        if args.resume_lr is not None:
            overrides.append(f"lr{args.resume_lr}")
        if args.resume_batch_size is not None:
            overrides.append(f"bs{args.resume_batch_size}")
        if args.resume_momentum is not None:
            overrides.append(f"mom{args.resume_momentum}")
        hyperparam_suffix = "_" + "_".join(overrides) if overrides else "_resumed"

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_name = f"{timestamp}_CategoryAC_{args.config_name}{hyperparam_suffix}"
    run_save_dir = os.path.join(args.save_dir, run_name)
    os.makedirs(run_save_dir, exist_ok=True)
    print(f"Saving run results to: {run_save_dir}")

    if args.use_wandb:
        wandb.init(
            project=args.wandb_project,
            name=run_name,
            dir=args.wandb_logs_dir,
            settings={"_service_wait": 60},
        )
        wandb.config.update(vars(args))

    train_tab = load_split_table(args.train_file, args.id_name)
    val_tab = load_split_table(args.val_file, args.id_name)
    train_tab, val_tab, columns_info = resolve_feature_order(args, train_tab, val_tab)

    if args.residualized:
        columns_info["continuous_features"] = list(columns_info["all_features"])
        columns_info["binary_features"] = []
        columns_info["cont_binary_split"] = len(columns_info["all_features"])
        print(f"Residualized mode: treating all {len(columns_info['all_features'])} features as continuous.")

    feature_order = columns_info["all_features"]
    ckpt_ci_resume = None

    if args.resume_from_checkpoint_dir:
        ckpt_ci_resume, categories, selected_features, unmapped_features, mapping_features_not_in_data = (
            load_checkpoint_category_layout(args.resume_from_checkpoint_dir, args, train_tab)
        )
        orig_n = len(ckpt_ci_resume.get("original_all_features", []) or [])
        print(
            f"Resume: using checkpoint category layout ({len(selected_features)} tensor features). "
            f"Phenotype table/metadata include {len(feature_order)} columns; "
            f"checkpoint original_all_features length was {orig_n}."
        )
    else:
        train_mean = train_tab[feature_order].mean().values
        train_std = train_tab[feature_order].std().values

        category_mapping = load_category_mapping(args.category_mapping_file)
        categories, unmapped_features, mapping_features_not_in_data = build_category_info(
            feature_order,
            columns_info["continuous_features"],
            columns_info["binary_features"],
            category_mapping,
            train_mean,
            train_std,
            include_unmapped_category=args.include_unmapped_category,
        )
        selected_features = selected_feature_order(categories)

    print(f"Loaded {len(categories)} categories")
    for category in categories:
        print(
            f"  {category['slug']}: {len(category['features'])} features "
            f"({len(category['continuous_features'])} continuous, {len(category['binary_features'])} binary)"
        )
    if unmapped_features:
        action = "included as Unmapped" if args.include_unmapped_category else "dropped"
        print(f"{len(unmapped_features)} data features were not in the category mapping and were {action}.")
        print(f"  Examples: {unmapped_features[:10]}")
    if mapping_features_not_in_data:
        print(f"{len(mapping_features_not_in_data)} mapped features were not present in the data.")
        print(f"  Examples: {mapping_features_not_in_data[:10]}")

    selected_mean = np.array([value for category in categories for value in category["mean"]], dtype=np.float64)
    selected_std = np.array([value for category in categories for value in category["std"]], dtype=np.float64)

    dsets = {
        "train": train_tab[selected_features],
        "val": val_tab[selected_features],
    }
    normd_dsets = {
        split: (df.values - selected_mean) / selected_std
        for split, df in dsets.items()
    }
    dataloaders = {
        split: torch.utils.data.DataLoader(
            CopymaskDataset(mat, split, copymask_amount=args.copymask_amount),
            batch_size=args.batch_size,
            shuffle=(split == "train"),
            num_workers=0,
        )
        for split, mat in normd_dsets.items()
    }

    category_info = {
        "model_type": "CategoryAutoComplete",
        "run_name": run_name,
        "category_mapping_file": args.category_mapping_file,
        "latent_dim": args.latent_dim,
        "depth": args.depth,
        "n_multiples": args.n_multiples,
        "residualized": bool(args.residualized),
        "data_mode": "residualized" if args.residualized else "standard",
        "all_features": selected_features,
        "original_all_features": (
            list(ckpt_ci_resume["original_all_features"])
            if ckpt_ci_resume is not None and ckpt_ci_resume.get("original_all_features") is not None
            else feature_order
        ),
        "continuous_features": [f for category in categories for f in category["continuous_features"]],
        "binary_features": [f for category in categories for f in category["binary_features"]],
        "categories": categories,
        "unmapped_features": unmapped_features,
        "mapping_features_not_in_data": mapping_features_not_in_data,
        "source_columns_info_file": args.columns_info_file,
    }

    with open(os.path.join(run_save_dir, "category_info.json"), "w") as f:
        json.dump(category_info, f, indent=2)
    with open(os.path.join(run_save_dir, "columns_info.json"), "w") as f:
        json.dump(category_info, f, indent=2)
    with open(os.path.join(run_save_dir, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    model = CategoryAutoComplete(
        categories,
        latent_dim=args.latent_dim,
        n_depth=args.depth,
        n_multiples=args.n_multiples,
        verbose=False,
    ).to(device)
    print(model)

    category_tensors: Dict[str, dict] = {}
    for category in categories:
        slug = category["slug"]
        category_tensors[slug] = {
            "mean": torch.tensor(category["mean"], device=device, dtype=torch.float32),
            "std": torch.tensor(category["std"], device=device, dtype=torch.float32),
            "pos_weight": (
                make_pos_weight(train_tab, category["binary_features"], device)
                if args.use_bce_pos_weight else None
            ),
        }

    save_model_path = os.path.join(run_save_dir, "best_model.pth")
    history_path = os.path.join(run_save_dir, "best_model.json")

    hist = {"train": [], "val": [], "lr": []}
    best_val_loss = None
    epochs_without_improvement = 0

    if args.resume_from_checkpoint_dir:
        checkpoint_path = os.path.join(args.resume_from_checkpoint_dir, "best_model.pth")
        ckpt_history_path = os.path.join(args.resume_from_checkpoint_dir, "best_model.json")
        if not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        if not os.path.isfile(ckpt_history_path):
            raise FileNotFoundError(f"History not found: {ckpt_history_path}")

        print(f"\n{'=' * 80}\nRESUMING FROM CHECKPOINT\n  {checkpoint_path}\n{'=' * 80}")
        state = torch.load(checkpoint_path, map_location=device)
        model_keys = set(model.state_dict().keys())
        ckpt_keys = set(state.keys())
        missing_keys = model_keys - ckpt_keys
        if missing_keys:
            raise RuntimeError(
                f"Checkpoint missing {len(missing_keys)} parameters (architecture must match). "
                f"Examples: {list(missing_keys)[:15]}"
            )
        model.load_state_dict(state, strict=True)

        with open(ckpt_history_path) as f:
            hist = json.load(f)
        for key in ("train", "val", "lr"):
            if key not in hist:
                hist[key] = []

        val_epochs = hist.get("val", [])
        start_epoch = len(val_epochs)
        resume_best_loss = None
        if val_epochs:
            val_losses = [_val_loss_from_hist_epoch(e) for e in val_epochs]
            resume_best_loss = float(min(val_losses))
            best_val_loss = resume_best_loss
            if len(val_epochs) > 1:
                best_idx = int(np.argmin(val_losses))
                epochs_without_improvement = len(val_epochs) - 1 - best_idx
            else:
                epochs_without_improvement = 0
            print(
                f"Loaded history: {start_epoch} epochs completed; "
                f"best val loss so far {resume_best_loss:.6f}; "
                f"epochs_without_improvement={epochs_without_improvement}"
            )
        else:
            print("Warning: checkpoint has empty val history; continuing from epoch 0.")

        if args.resume_lr is not None:
            print(f"Overriding lr -> {args.resume_lr}")
            args.lr = args.resume_lr
        if args.resume_batch_size is not None:
            print(f"Overriding batch_size -> {args.resume_batch_size}")
            args.batch_size = args.resume_batch_size
            dataloaders = {
                split: torch.utils.data.DataLoader(
                    CopymaskDataset(mat, split, copymask_amount=args.copymask_amount),
                    batch_size=args.batch_size,
                    shuffle=(split == "train"),
                    num_workers=0,
                )
                for split, mat in normd_dsets.items()
            }
        if args.resume_momentum is not None:
            print(f"Overriding momentum -> {args.resume_momentum}")
            args.momentum = args.resume_momentum

        if args.use_wandb:
            wandb.config.update(
                {
                    "resumed_from_checkpoint": args.resume_from_checkpoint_dir,
                    "starting_epoch": start_epoch,
                    "checkpoint_best_val_loss": resume_best_loss,
                }
            )

        if start_epoch >= args.epochs:
            print(
                f"Checkpoint already recorded {start_epoch} epochs (>= --epochs {args.epochs}); "
                "nothing more to train."
            )
            print(f"Done. Best val loss: {best_val_loss}")
            print(f"Run directory: {run_save_dir}")
            return

    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum)

    def get_lr():
        return optimizer.param_groups[0]["lr"]

    for ep in range(start_epoch, args.epochs):
        should_stop = False
        for phase in ["train", "val"]:
            model.train() if phase == "train" else model.eval()
            dloader = dataloaders[phase]
            phase_losses: List[float] = []
            phase_cont: List[float] = []
            phase_binary: List[float] = []
            phase_category_losses: Dict[str, List[float]] = {category["slug"]: [] for category in categories}
            t_ep = time()

            for bi, batch in enumerate(dloader):
                datarow, nan_inds, train_inds = batch
                datarow = datarow.float()
                masked_data = datarow.clone().detach()
                masked_data[train_inds] = 0

                datarow = datarow.to(device)
                masked_data = masked_data.to(device)
                observed_mask = (~nan_inds).to(device)

                optimizer.zero_grad(set_to_none=True)
                with torch.set_grad_enabled(phase == "train"):
                    outputs, _ = model(masked_data)
                    category_losses = []
                    cont_losses = []
                    binary_losses = []
                    for category in categories:
                        slug = category["slug"]
                        start, end = int(category["start"]), int(category["end"])
                        loss_result = compute_category_loss(
                            outputs[slug],
                            datarow[:, start:end],
                            observed_mask[:, start:end],
                            category,
                            category_tensors[slug]["mean"],
                            category_tensors[slug]["std"],
                            category_tensors[slug]["pos_weight"],
                        )
                        if loss_result.observed_count.item() > 0:
                            category_losses.append(loss_result.loss)
                            cont_losses.append(loss_result.cont_loss.detach())
                            binary_losses.append(loss_result.binary_loss.detach())
                            phase_category_losses[slug].append(float(loss_result.loss.detach().cpu()))

                    if not category_losses:
                        continue
                    loss = torch.stack(category_losses).mean()

                if phase == "train":
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                    optimizer.step()

                phase_losses.append(float(loss.detach().cpu()))
                if cont_losses:
                    phase_cont.append(float(torch.stack(cont_losses).mean().cpu()))
                if binary_losses:
                    phase_binary.append(float(torch.stack(binary_losses).mean().cpu()))

                elapsed = time() - t_ep
                print(
                    f"\r[Epoch {ep + 1:4d}/{args.epochs:4d}] {phase:5s} "
                    f"[{bi + 1:4d}/{len(dloader):4d}] | "
                    f"Loss: {np.mean(phase_losses):.5f} | "
                    f"Time: {elapsed:.1f}s | LR: {get_lr():.6f}",
                    end="",
                )

            avg_loss = float(np.mean(phase_losses)) if phase_losses else float("nan")
            avg_cont = float(np.mean(phase_cont)) if phase_cont else 0.0
            avg_binary = float(np.mean(phase_binary)) if phase_binary else 0.0
            print(f"\n{phase.upper()} epoch summary: loss={avg_loss:.6f}, cont={avg_cont:.6f}, binary={avg_binary:.6f}")

            hist[phase].append({
                "loss": avg_loss,
                "cont_loss": avg_cont,
                "binary_loss": avg_binary,
                "category_loss": {
                    slug: float(np.mean(vals)) for slug, vals in phase_category_losses.items() if vals
                },
            })
            if phase == "val":
                hist["lr"].append(get_lr())

            if args.use_wandb:
                metrics = {
                    f"{phase}/loss": avg_loss,
                    f"{phase}/loss_cont": avg_cont,
                    f"{phase}/loss_binary": avg_binary,
                }
                if phase == "val":
                    metrics["learning_rate"] = get_lr()
                wandb.log(metrics, step=ep)

            if phase == "val":
                with open(history_path, "w") as f:
                    json.dump(hist, f)

                if np.isnan(avg_loss):
                    print("Validation loss is NaN; stopping.")
                    should_stop = True
                elif best_val_loss is None or avg_loss < best_val_loss:
                    best_val_loss = avg_loss
                    epochs_without_improvement = 0
                    torch.save(model.state_dict(), save_model_path)
                    print(f"Saved best model to {save_model_path} with val loss {best_val_loss:.6f}")
                    if args.use_wandb:
                        wandb.run.summary["best_val_loss"] = best_val_loss
                else:
                    epochs_without_improvement += 1
                    if epochs_without_improvement >= args.early_stopping_patience:
                        print(f"Early stopping after {epochs_without_improvement} epochs without improvement.")
                        should_stop = True

        if should_stop:
            break

    print(f"Done. Best val loss: {best_val_loss}")
    print(f"Run directory: {run_save_dir}")


if __name__ == "__main__":
    main()
