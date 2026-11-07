import csv
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .ac import AutoComplete
except ImportError:
    from ac import AutoComplete


def slugify_category(name: str) -> str:
    slug = name.strip().lower()
    slug = slug.replace("&", "and")
    slug = re.sub(r"\s*/\s*", "_", slug)
    slug = re.sub(r"[^a-z0-9]+", "_", slug)
    return slug.strip("_")


def load_category_mapping(path: str) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        required = {"gbe_id", "category"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Category mapping {path} is missing columns: {sorted(missing)}")
        for row in reader:
            gbe_id = row["gbe_id"].strip()
            category = row["category"].strip()
            if gbe_id and category:
                mapping[gbe_id] = category
    if not mapping:
        raise ValueError(f"No phenotype to category rows found in {path}")
    return mapping


def build_category_info(
    feature_order: Iterable[str],
    continuous_features: Iterable[str],
    binary_features: Iterable[str],
    category_mapping: Dict[str, str],
    train_mean: np.ndarray,
    train_std: np.ndarray,
    *,
    include_unmapped_category: bool = False,
    unmapped_category_name: str = "Unmapped",
) -> Tuple[List[dict], List[str], List[str]]:
    feature_order = list(feature_order)
    continuous_lookup = set(continuous_features)
    binary_lookup = set(binary_features)
    feature_to_pos = {feature: i for i, feature in enumerate(feature_order)}

    grouped: Dict[str, List[str]] = defaultdict(list)
    unmapped_features: List[str] = []
    for feature in feature_order:
        category = category_mapping.get(feature)
        if category is None:
            unmapped_features.append(feature)
            if include_unmapped_category:
                category = unmapped_category_name
            else:
                continue
        grouped[category].append(feature)

    mapping_features_not_in_data = sorted(set(category_mapping) - set(feature_order))
    categories = []
    cursor = 0
    for category_name in sorted(grouped, key=slugify_category):
        raw_features = grouped[category_name]
        contin = [feature for feature in raw_features if feature in continuous_lookup]
        binary = [feature for feature in raw_features if feature in binary_lookup]
        untyped = [
            feature for feature in raw_features
            if feature not in continuous_lookup and feature not in binary_lookup
        ]
        if untyped:
            raise ValueError(
                f"Category {category_name!r} contains {len(untyped)} untyped features. "
                f"Examples: {untyped[:10]}"
            )

        features = contin + binary
        if not features:
            continue

        source_indices = [feature_to_pos[feature] for feature in features]
        size = len(features)
        std = train_std[source_indices].astype(np.float64, copy=True)
        std[~np.isfinite(std) | (std == 0)] = 1.0
        categories.append({
            "name": category_name,
            "slug": slugify_category(category_name),
            "features": features,
            "continuous_features": contin,
            "binary_features": binary,
            "cont_binary_split": len(contin),
            "source_indices": source_indices,
            "start": cursor,
            "end": cursor + size,
            "mean": train_mean[source_indices].astype(float).tolist(),
            "std": std.astype(float).tolist(),
        })
        cursor += size

    if not categories:
        raise ValueError("No categories contain features present in the phenotype data")

    slugs = [category["slug"] for category in categories]
    if len(slugs) != len(set(slugs)):
        duplicates = sorted({slug for slug in slugs if slugs.count(slug) > 1})
        raise ValueError(f"Category slugs are not unique: {duplicates}")

    return categories, unmapped_features, mapping_features_not_in_data


def selected_feature_order(categories: List[dict]) -> List[str]:
    return [feature for category in categories for feature in category["features"]]


class CategoryAutoComplete(nn.Module):
    def __init__(
        self,
        categories: List[dict],
        *,
        latent_dim: int = 64,
        n_depth: int = 5,
        n_multiples: int = 0,
        verbose: bool = False,
    ):
        super().__init__()
        self.categories = categories
        self.models = nn.ModuleDict({
            category["slug"]: AutoComplete(
                indim=len(category["features"]),
                latent_dim=latent_dim,
                n_depth=n_depth,
                n_multiples=n_multiples,
                verbose=verbose,
            )
            for category in categories
        })

    def forward(self, x: torch.Tensor) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        outputs: Dict[str, torch.Tensor] = {}
        embeddings: Dict[str, torch.Tensor] = {}
        for category in self.categories:
            slug = category["slug"]
            start, end = int(category["start"]), int(category["end"])
            yhat, emb = self.models[slug](x[:, start:end])
            outputs[slug] = yhat
            embeddings[slug] = emb
        return outputs, embeddings


@dataclass
class CategoryLossResult:
    loss: torch.Tensor
    cont_loss: torch.Tensor
    binary_loss: torch.Tensor
    observed_count: torch.Tensor


def compute_category_loss(
    yhat: torch.Tensor,
    target_norm: torch.Tensor,
    observed_mask: torch.Tensor,
    category: dict,
    mean: torch.Tensor,
    std: torch.Tensor,
    pos_weight: torch.Tensor | None = None,
) -> CategoryLossResult:
    device = yhat.device
    cont_split = int(category["cont_binary_split"])
    zero = yhat.new_tensor(0.0)

    total_sum = zero
    total_count = yhat.new_tensor(0.0)
    cont_loss = zero
    binary_loss = zero

    if cont_split > 0:
        cont_mask = observed_mask[:, :cont_split].to(dtype=yhat.dtype)
        cont_count = cont_mask.sum()
        if cont_count.item() > 0:
            cont_el = (yhat[:, :cont_split] - target_norm[:, :cont_split]).square()
            cont_sum = (cont_el * cont_mask).sum()
            cont_loss = cont_sum / cont_count.clamp_min(1.0)
            total_sum = total_sum + cont_sum
            total_count = total_count + cont_count

    n_binary = yhat.shape[1] - cont_split
    if n_binary > 0:
        binary_mask = observed_mask[:, cont_split:].to(dtype=yhat.dtype)
        binary_count = binary_mask.sum()
        if binary_count.item() > 0:
            binary_target_norm = target_norm[:, cont_split:]
            binary_target = ((binary_target_norm * std[cont_split:] + mean[cont_split:]) > 0.5).float()
            binary_pos_weight = pos_weight.to(device=device, dtype=yhat.dtype) if pos_weight is not None else None
            binary_el = F.binary_cross_entropy_with_logits(
                yhat[:, cont_split:],
                binary_target,
                pos_weight=binary_pos_weight,
                reduction="none",
            )
            binary_sum = (binary_el * binary_mask).sum()
            binary_loss = binary_sum / binary_count.clamp_min(1.0)
            total_sum = total_sum + binary_sum
            total_count = total_count + binary_count

    loss = torch.where(total_count > 0, total_sum / total_count.clamp_min(1.0), zero)
    return CategoryLossResult(
        loss=loss,
        cont_loss=cont_loss,
        binary_loss=binary_loss,
        observed_count=total_count.to(device=device),
    )
