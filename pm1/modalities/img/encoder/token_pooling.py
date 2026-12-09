"""Grid pooling of ViT patch tokens into per-eye spatial tokens.

Runs the (optionally PEFT-wrapped) RETFound encoder up to the last transformer block, drops
the CLS token, adaptive-average-pools the 14x14 patch grid to ``pool_grid x pool_grid``, and
applies the model's final norm (``fc_norm`` when ``global_pool`` else ``norm``). Token names
are ``{eye}_r{row:02d}c{col:02d}`` (row-major), matching ``img.seq_ids`` in ``pm1/config.yml``
for ``pool_grid=4``. Used by ``pm1.modalities.img.encoder.img_to_emb``.
"""

from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.nn.functional as F


def unwrap_encoder(model: torch.nn.Module) -> torch.nn.Module:
    if hasattr(model, "get_base_model"):
        try:
            return model.get_base_model()
        except TypeError:
            pass
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        return model.base_model.model
    return model


def extract_patch_tokens(encoder: torch.nn.Module, imgs: torch.Tensor) -> torch.Tensor:
    model = unwrap_encoder(encoder)
    batch = imgs.shape[0]

    x = model.patch_embed(imgs)
    cls_tokens = model.cls_token.expand(batch, -1, -1)
    x = torch.cat((cls_tokens, x), dim=1)
    x = x + model.pos_embed[:, : x.shape[1]]
    x = model.pos_drop(x)

    for block in model.blocks:
        x = block(x)

    return x[:, 1:, :]


def compress_patch_tokens(
    patch_tokens: torch.Tensor,
    *,
    pool_grid: int,
) -> torch.Tensor:
    if pool_grid < 1:
        raise ValueError(f"pool_grid must be >= 1, got {pool_grid}")

    batch, num_patches, dim = patch_tokens.shape
    side = int(math.isqrt(num_patches))
    if side * side != num_patches:
        raise ValueError(f"Expected square patch grid, got {num_patches} patches")

    grid = patch_tokens.reshape(batch, side, side, dim).permute(0, 3, 1, 2)
    pooled = F.adaptive_avg_pool2d(grid, output_size=(pool_grid, pool_grid))
    return pooled.permute(0, 2, 3, 1).reshape(batch, pool_grid * pool_grid, dim)


def normalize_compressed_tokens(
    encoder: torch.nn.Module,
    tokens: torch.Tensor,
) -> torch.Tensor:
    model = unwrap_encoder(encoder)
    if getattr(model, "global_pool", False) and hasattr(model, "fc_norm"):
        return model.fc_norm(tokens)
    if hasattr(model, "norm"):
        return model.norm(tokens)
    return tokens


def encode_retina_tokens(
    encoder: torch.nn.Module,
    imgs: torch.Tensor,
    *,
    pool_grid: int,
) -> torch.Tensor:
    patch_tokens = extract_patch_tokens(encoder, imgs)
    compressed = compress_patch_tokens(patch_tokens, pool_grid=pool_grid)
    return normalize_compressed_tokens(encoder, compressed)


def eye_token_names(
    eye_names: Iterable[str],
    *,
    pool_grid: int,
) -> list[str]:
    names: list[str] = []
    for eye_name in eye_names:
        if pool_grid == 1:
            names.append(eye_name)
            continue
        for row in range(pool_grid):
            for col in range(pool_grid):
                names.append(f"{eye_name}_r{row:02d}c{col:02d}")
    return names


def token_groups_by_eye(seq_ids: Iterable[str]) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = {}
    for idx, seq_id in enumerate(seq_ids):
        eye_name = str(seq_id).split("_", 1)[0]
        groups.setdefault(eye_name, []).append(idx)
    return groups
