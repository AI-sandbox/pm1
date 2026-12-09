"""Extract per-category phenotype embeddings from a trained CategoryAC (see fit_categories.py).

Runs every sample through each category's encoder (no copy-masking) and writes one pickle per category:
``{output_dir}/{output_prefix}_{slug}.pkl`` = ``{"sample_ids": object array of "{dataset_id}_{ID}",
"data": float32 tensor (N, latent_dim), "category": name, "category_slug": slug, "features": [gbe ids]}``.
``category_info.json`` must sit next to ``--model_path``. Run from the repo root.

Embeddings PM1 consumes (no masking, plus one leakage-masked set per paper target phenotype; masked
targets come from pm1/modalities/pheno/target_avoid_inputs.py):

    uv run python -m pm1.modalities.pheno.extract_category_embeddings \
      --model_path <results_dir>/<run_name>/best_model.pth \
      --data_file <data_dir>/train_pheno_residualized.csv,<data_dir>/val_pheno_residualized.csv,<data_dir>/test_pheno_residualized.csv \
      --output_dir <results_dir>/<run_name>/category_embeddings_ukb_all_splits \
      --dataset_id ukb \
      --batch_size 512 \
      --device cuda:0 \
      --mask_all_target_phenotypes_and_related_one_by_one

This writes ``pheno_latents_no_mask_{slug}.pkl`` and ``pheno_latents_{target}_{slug}.pkl`` for each of the
21 category slugs; point PM1 at them with
``PHENO_EMBEDDINGS_PATH=<output_dir>/pheno_latents_no_mask_{}.pkl`` (``{}`` is filled with the category
slug; PM1 swaps ``no_mask`` for the target id when evaluating a target phenotype).
"""

import argparse
import gc
import json
import os
import pickle
import time
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

# Leakage-safe input masks for the paper's target phenotypes: target -> {phenotype column: name}.
from .target_avoid_inputs import AVOID_INPUTS as avoid_inputs_full

try:
    from .category_ac import CategoryAutoComplete, selected_feature_order
    from .dataset import CopymaskDataset
except ImportError:
    from category_ac import CategoryAutoComplete, selected_feature_order
    from dataset import CopymaskDataset


def parse_args():
    parser = argparse.ArgumentParser(description="Extract per-category phenotype embeddings from CategoryAutoComplete.")
    parser.add_argument("--model_path", required=True, help="Path to best_model.pth from fit_categories.py")
    parser.add_argument("--data_file", required=True, help="CSV file(s), comma-separated")
    parser.add_argument("--output_dir", required=True, help="Directory for per-category embedding pickle files")
    parser.add_argument(
        "--output_prefix",
        default="pheno_latents",
        help="Stem for output pickles under output_dir (mask sweep appends _no_mask / _<target>).",
    )
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--id_name", default="ID")
    parser.add_argument("--dataset_id", required=True, help="Dataset prefix, e.g. ukb")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save_combined", action="store_true", help="Also save a single N x C x D tensor")
    parser.add_argument("--mask_phenotype", type=str, default=None, help="Single master phenotype key; mask it and related inputs (avoid_inputs_full)")
    parser.add_argument(
        "--mask_phenotype_list",
        type=str,
        default=None,
        help="Comma-separated master phenotype keys; mask union of related inputs",
    )
    parser.add_argument(
        "--mask_all_target_phenotypes_and_related_one_by_one",
        action="store_true",
        help=(
            "If set: save baseline embeddings (no masking), then for each key in avoid_inputs_full "
            "save embeddings with that target's leakage-safe columns zeroed before normalization."
        ),
    )
    args = parser.parse_args()
    masking_modes = sum(
        [
            bool(args.mask_phenotype),
            bool(args.mask_phenotype_list),
            args.mask_all_target_phenotypes_and_related_one_by_one,
        ]
    )
    if masking_modes > 1:
        parser.error(
            "Choose only one masking mode: --mask_phenotype, --mask_phenotype_list, "
            "or --mask_all_target_phenotypes_and_related_one_by_one"
        )
    return args


def load_data(data_files: List[str], id_name: str) -> pd.DataFrame:
    frames = []
    for path in data_files:
        print(f"Reading {path}")
        frames.append(pd.read_csv(path).set_index(id_name))
        print(f"  shape={frames[-1].shape}")
    data = pd.concat(frames, axis=0)
    print(f"Combined shape={data.shape}")
    return data


def normalize_selected(data_df: pd.DataFrame, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Columns of data_df must match selected_features order."""
    return (data_df.values.astype(np.float64) - mean) / std


def collect_embeddings(
    normalized: np.ndarray,
    model: CategoryAutoComplete,
    categories: List[dict],
    device: torch.device,
    batch_size: int,
) -> Dict[str, torch.Tensor]:
    dataset = CopymaskDataset(normalized, "final", copymask_amount=0.0)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    embeddings: Dict[str, List[torch.Tensor]] = {category["slug"]: [] for category in categories}
    with torch.no_grad():
        for bi, batch in enumerate(dataloader):
            datarow, _, _ = batch
            datarow = datarow.float().to(device)
            _, batch_embeddings = model(datarow)
            for slug, emb in batch_embeddings.items():
                embeddings[slug].append(emb.detach().cpu().float())
            print(f"\rProcessed batch {bi + 1}/{len(dataloader)}", end="")
    print()
    return {slug: torch.cat(embeddings[slug], dim=0) for slug in embeddings}


def save_category_pickles(
    emb_by_slug: Dict[str, torch.Tensor],
    categories: List[dict],
    sample_ids: np.ndarray,
    output_dir: str,
    file_prefix: str,
) -> Dict[str, str]:
    paths: Dict[str, str] = {}
    for category in categories:
        slug = category["slug"]
        cat_emb = emb_by_slug[slug]
        out_path = os.path.join(output_dir, f"{file_prefix}_{slug}.pkl")
        with open(out_path, "wb") as f:
            pickle.dump(
                {
                    "sample_ids": sample_ids,
                    "data": cat_emb,
                    "category": category["name"],
                    "category_slug": slug,
                    "features": category["features"],
                },
                f,
            )
        paths[slug] = out_path
        print(f"Saved {out_path} shape={tuple(cat_emb.shape)}")
    return paths


def apply_mask_map_inplace(df: pd.DataFrame, maskmap: Dict[str, str]) -> List[str]:
    """Zero raw phenotype columns present in df. Returns list of columns touched."""
    cols = [c for c in maskmap if c in df.columns]
    if cols:
        df.loc[:, cols] = 0
    return cols


def mask_single_target_phenotype(df: pd.DataFrame, phenotype_key: str) -> None:
    if phenotype_key not in avoid_inputs_full:
        raise ValueError(f"Phenotype {phenotype_key!r} not found in avoid_inputs_full")
    apply_mask_map_inplace(df, avoid_inputs_full[phenotype_key])


def mask_phenotype_list_union(df: pd.DataFrame, phenotype_keys_csv: str) -> None:
    keys = [p.strip() for p in phenotype_keys_csv.split(",") if p.strip()]
    for key in keys:
        if key not in avoid_inputs_full:
            raise ValueError(f"Phenotype {key!r} not found in avoid_inputs_full")
    all_cols: set = set()
    for key in keys:
        all_cols.update(avoid_inputs_full[key].keys())
    present = [c for c in all_cols if c in df.columns]
    if present:
        df.loc[:, present] = 0


def write_embedding_manifest(
    output_dir: str,
    manifest_name: str,
    payload: dict,
) -> None:
    path = os.path.join(output_dir, manifest_name)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Wrote manifest {path}")


def maybe_save_combined(
    emb_by_slug: Dict[str, torch.Tensor],
    categories: List[dict],
    sample_ids: np.ndarray,
    output_dir: str,
    file_prefix: str,
) -> None:
    seq_ids = [c["slug"] for c in categories]
    combined_tensor = torch.stack([emb_by_slug[s] for s in seq_ids], dim=1)
    combined_path = os.path.join(output_dir, f"{file_prefix}_combined.pkl")
    with open(combined_path, "wb") as f:
        pickle.dump(
            {
                "sample_ids": sample_ids,
                "data": combined_tensor,
                "seq_ids": seq_ids,
                "categories": [c["name"] for c in categories],
            },
            f,
        )
    print(f"Saved {combined_path} shape={tuple(combined_tensor.shape)}")


def main():
    args = parse_args()
    start_time = time.time()
    device = torch.device(args.device)
    print(f"Using device: {device}")

    model_dir = os.path.dirname(args.model_path)
    info_path = os.path.join(model_dir, "category_info.json")
    if not os.path.exists(info_path):
        raise FileNotFoundError(f"Missing category metadata: {info_path}")

    with open(info_path) as f:
        category_info = json.load(f)
    categories = category_info["categories"]
    selected_features = selected_feature_order(categories)

    data_full = load_data(args.data_file.split(","), args.id_name)

    if args.mask_phenotype:
        mask_single_target_phenotype(data_full, args.mask_phenotype)
        print(f"Applied mask_phenotype={args.mask_phenotype!r} (related columns zeroed where present).")
    elif args.mask_phenotype_list:
        mask_phenotype_list_union(data_full, args.mask_phenotype_list)
        print(f"Applied mask_phenotype_list union for keys: {args.mask_phenotype_list!r}")

    missing_cols = [feature for feature in selected_features if feature not in data_full.columns]
    if missing_cols:
        raise ValueError(f"Data is missing {len(missing_cols)} training features. Examples: {missing_cols[:10]}")
    data = data_full[selected_features].copy()

    sample_ids = np.array([f"{args.dataset_id}_{idx}" for idx in data.index], dtype=object)
    mean = np.array([value for category in categories for value in category["mean"]], dtype=np.float64)
    std = np.array([value for category in categories for value in category["std"]], dtype=np.float64)

    model = CategoryAutoComplete(
        categories,
        latent_dim=int(category_info["latent_dim"]),
        n_depth=int(category_info["depth"]),
        n_multiples=int(category_info["n_multiples"]),
        verbose=False,
    )
    state = torch.load(args.model_path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    os.makedirs(args.output_dir, exist_ok=True)

    seq_ids_slugs = [c["slug"] for c in categories]

    if args.mask_all_target_phenotypes_and_related_one_by_one:
        print(f"\n*** Mask sweep: baseline + {len(avoid_inputs_full)} targets (avoid_inputs_full) ***\n")

        normalized_base = normalize_selected(data, mean, std)
        prefix_no_mask = f"{args.output_prefix}_no_mask"
        emb_base = collect_embeddings(normalized_base, model, categories, device, args.batch_size)
        save_category_pickles(emb_base, categories, sample_ids, args.output_dir, prefix_no_mask)
        if args.save_combined:
            maybe_save_combined(emb_base, categories, sample_ids, args.output_dir, prefix_no_mask)

        manifest = {
            "mode": "mask_all_target_phenotypes_and_related_one_by_one",
            "model_path": args.model_path,
            "category_info_path": info_path,
            "baseline_prefix": prefix_no_mask,
            "targets": {},
        }

        del emb_base, normalized_base
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        for target_key, maskmap in avoid_inputs_full.items():
            print(f"\n➤ Masking target {target_key} ({len(maskmap)} leakage-safe inputs)")
            df_masked = data.copy()
            touched = apply_mask_map_inplace(df_masked, maskmap)
            print(f"   Zeroed {len(touched)} columns present in table (examples: {touched[:8]})")

            normalized_m = normalize_selected(df_masked, mean, std)
            prefix_k = f"{args.output_prefix}_{target_key}"
            emb_m = collect_embeddings(normalized_m, model, categories, device, args.batch_size)
            save_category_pickles(emb_m, categories, sample_ids, args.output_dir, prefix_k)
            manifest["targets"][target_key] = {
                "prefix": prefix_k,
                "masked_columns_present": touched[:],
                "per_slug_filenames": {
                    slug: f"{prefix_k}_{slug}.pkl" for slug in seq_ids_slugs
                },
            }
            if args.save_combined:
                maybe_save_combined(emb_m, categories, sample_ids, args.output_dir, prefix_k)

            del emb_m, normalized_m, df_masked
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        write_embedding_manifest(args.output_dir, f"{args.output_prefix}_mask_sweep_manifest.json", manifest)

        elapsed = time.time() - start_time
        print(f"\nMask sweep done in {elapsed:.2f}s ({elapsed / 60:.2f} min)")
        return

    # ---------- Single extraction (optional single-shot masking applied above on data_full) ----------
    normalized = normalize_selected(data, mean, std)
    embeddings_dict = collect_embeddings(normalized, model, categories, device, args.batch_size)

    combined_list: List[torch.Tensor] = []
    for category in categories:
        slug = category["slug"]
        combined_list.append(embeddings_dict[slug])
        out_path = os.path.join(args.output_dir, f"{args.output_prefix}_{slug}.pkl")
        with open(out_path, "wb") as f:
            pickle.dump(
                {
                    "sample_ids": sample_ids,
                    "data": embeddings_dict[slug],
                    "category": category["name"],
                    "category_slug": slug,
                    "features": category["features"],
                },
                f,
            )
        print(f"Saved {out_path} shape={tuple(embeddings_dict[slug].shape)}")

    mask_label = "none"
    if args.mask_phenotype:
        mask_label = f"phenotype:{args.mask_phenotype}"
    elif args.mask_phenotype_list:
        mask_label = f"phenotype_list:{args.mask_phenotype_list}"

    info_out = {
        "model_path": args.model_path,
        "category_info_path": info_path,
        "output_prefix": args.output_prefix,
        "seq_ids": seq_ids_slugs,
        "latent_dim": int(category_info["latent_dim"]),
        "n_samples": int(len(sample_ids)),
        "mask_mode": mask_label,
        "per_category_path_template": os.path.join(args.output_dir, f"{args.output_prefix}_{{slug}}.pkl"),
    }
    with open(os.path.join(args.output_dir, f"{args.output_prefix}_embedding_info.json"), "w") as f:
        json.dump(info_out, f, indent=2)

    if args.save_combined:
        maybe_save_combined(embeddings_dict, categories, sample_ids, args.output_dir, args.output_prefix)

    elapsed = time.time() - start_time
    print(f"Done in {elapsed:.2f}s ({elapsed / 60:.2f} min)")


if __name__ == "__main__":
    main()
