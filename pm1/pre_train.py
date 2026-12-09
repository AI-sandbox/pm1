"""Pre-train PM1's fusion transformer on precomputed genotype, phenotype and image embeddings.

Objective: masked reconstruction of each modality through its decoder, plus a
missingness-invariant CLS contrastive (SigLIP) loss across all modality-subset
views (paper Eq. 2). Hyperparameters come from `pm1/config.yml` (`pm1:` and
`training:`); data paths from `.env`. Writes the resolved config to
`${OUT_PATH}/exp_<exp_id>/config.yaml` and the best checkpoint to
`${OUT_PATH}/exp_<exp_id>/checkpoints/best_model_pretraining.pt`.

Example (single node, 4 GPUs):
    OMP_NUM_THREADS=8 uv run torchrun --nproc_per_node=4 --master_port=29500 \
        -m pm1.pre_train --exp_id 1
"""
import contextlib
import itertools
import logging
import os
import time
from pathlib import Path
from typing import Optional

import torch as t
import torch.distributed as dist
import torch.multiprocessing as mp
import yaml
from dotenv import load_dotenv
from fire import Fire
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

import wandb

from . import utils
from .fusion_model.data.fusion_collator import FusionCollator
from .fusion_model.data.fusion_dataset import FusionStore, ModalityConfig
from .fusion_model.losses import CLSAlignLoss
from .fusion_model.model import (
    PM1,
    FusionConfig,
    GenoDecoderConfig,
    ImgDecoderConfig,
    PhenoDecoderConfig,
    PM1Config,
)
from .modalities.geno.model.pway_ae import PwayAEConfig


logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

load_dotenv()

def init_decoders(model, is_main_process):
    # geno
    geno_ckpt_dir = os.environ.get("GENO_DECODER_CKPT_DIR")
    geno_ckpt_dir = None if (geno_ckpt_dir == "") else geno_ckpt_dir

    if (geno_ckpt_dir is None) or (not Path(geno_ckpt_dir).exists()):
        if is_main_process:
            log.info(f"[i] No pretrained geno decoder (env {geno_ckpt_dir} not set).")
    else:
        geno_ckpt_dir = Path(geno_ckpt_dir)
        geno_ckpt_path = geno_ckpt_dir / "best_ckpt.pt"
        ckpt = t.load(geno_ckpt_path, map_location="cpu")
        if isinstance(ckpt, dict):
            if "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
                geno_sd = ckpt["state_dict"]
            elif "model_state_dict" in ckpt and isinstance(ckpt["model_state_dict"], dict):
                geno_sd = ckpt["model_state_dict"]
        else:
            geno_sd = ckpt
        
        geno_sd = utils.strip_module_prefix(geno_sd)

        missing, unexpected = model.decoders["geno"].model.load_state_dict(geno_sd, strict=False)
        if is_main_process:
            log.info(f"Geno missing: {missing}")
            log.info(f"Geno unexpected: {unexpected}")
            log.info(f"[✓] Loaded geno .model: missing={len(missing)} unexpected={len(unexpected)}")

    # pheno
    pheno_ckpt_dir = os.environ.get("PHENO_DECODER_CKPT_DIR")
    pheno_ckpt_dir = None if (pheno_ckpt_dir == "") else pheno_ckpt_dir

    if (pheno_ckpt_dir is None) or not Path(pheno_ckpt_dir).exists():
        if is_main_process:
            log.info(f"[i] No pretrained pheno decoder (env {pheno_ckpt_dir} not set).")
    else:
        pheno_ckpt_dir = Path(pheno_ckpt_dir)
        pheno_ckpt_path = pheno_ckpt_dir / "best_model.pth"
        if not pheno_ckpt_path.exists():
            pheno_ckpt_path = pheno_ckpt_dir / "best_model.pt"
        pheno_sd = t.load(pheno_ckpt_path, map_location="cpu")
        pheno_sd = pheno_sd["state_dict"]  if isinstance(pheno_sd, dict) and "state_dict" in pheno_sd else pheno_sd
        pheno_sd = utils.strip_module_prefix(pheno_sd)

        missing, unexpected = model.decoders["pheno"].model.load_state_dict(pheno_sd, strict=False)
        if is_main_process:
            print(f"Pheno missing: {missing}")
            print(f"Pheno unexpected: {unexpected}")
            log.info(f"[✓] Loaded pheno .model: missing={len(missing)} unexpected={len(unexpected)}")

    # img
    img_ckpt_dir = os.environ.get("IMG_DECODER_CKPT_DIR")
    img_ckpt_dir = None if (img_ckpt_dir == "") else img_ckpt_dir
    if (img_ckpt_dir is None) or not Path(img_ckpt_dir).exists():
        if is_main_process:
            log.info(f"[i] No pretrained img decoder (env {img_ckpt_dir} not set).")
    else:
        img_ckpt_dir = Path(img_ckpt_dir)
        img_ckpt_path = img_ckpt_dir / "best_ckpt.pt"
        img_sd = t.load(img_ckpt_path, map_location="cpu")
        img_sd = img_sd["state_dict"]  if isinstance(img_sd, dict) and "state_dict" in img_sd else img_sd
        img_sd = utils.strip_module_prefix(img_sd)

        missing, unexpected = model.decoders["img"].load_state_dict(img_sd, strict=False)
        if is_main_process:
            log.info(f"[✓] Loaded img .model: missing={len(missing)} unexpected={len(unexpected)}")

def get_cl_weight(cl_cfg, epoch: int) -> float:
    """
    Contrastive loss weight schedule:
      - 0 during warmup
      - linear ramp-up to cl_lambda
      - constant afterward
    """
    if not cl_cfg.get("use_cl", False):
        return 0.0
    cl_lambda = float(cl_cfg["lambda"])
    warmup = int(cl_cfg["warmup_epochs"])
    ramp = int(cl_cfg["ramp_epochs"])

    if cl_lambda == 0.0:
        return 0.0

    if epoch < warmup:
        return 0.0

    # No ramp -> jump directly to full lambda after warmup
    if ramp <= 0:
        return cl_lambda

    # ramp progress in [0, 1]
    progress = min(1.0, (epoch - warmup) / float(ramp))
    return cl_lambda * progress

def unwrap_ddp(module: t.nn.Module) -> t.nn.Module:
    return module.module if isinstance(module, t.nn.parallel.DistributedDataParallel) else module


def append_indexed_rows(x: t.Tensor | None, idx: t.Tensor) -> t.Tensor | None:
    if x is None or idx.numel() == 0:
        return x
    return t.cat([x, x.index_select(0, idx)], dim=0)


def sample_cl_view_loss_masks(
    data_mask: dict[str, t.Tensor],
    mod_cfgs,
) -> dict[str, t.Tensor]:
    geno_cfg, pheno_cfg, img_cfg = mod_cfgs
    return {
        "geno": utils.sample_loss_mask(geno_cfg, data_mask["geno"]),
        "pheno": utils.sample_loss_mask(pheno_cfg, data_mask["pheno"]),
        "img": utils.sample_loss_mask(img_cfg, data_mask["img"]),
    }


def build_cl_subset_views(
    data_mask: dict[str, t.Tensor],
    *,
    min_modalities: int = 2,
    n_resample_two: int = 2,
    n_resample_three: int = 6,
) -> tuple[t.Tensor, dict[str, t.Tensor]]:
    """
    Build all non-empty proper modality-subset views for samples with >= min_modalities.

    The full-modality view M_i is already present in the base batch, so only non-empty
    proper subsets S ⊂ M_i are appended here. Works for any observed modality combination
    M_i ⊆ {geno, pheno, img}. Returns (extra_sample_indices, extra_data_mask).
    """
    mods = ("geno", "pheno", "img")
    device = data_mask[mods[0]].device
    present = {mod: (~data_mask[mod]).any(dim=1) for mod in mods}

    extra_idx_parts: list[t.Tensor] = []
    mask_parts: dict[str, list[t.Tensor]] = {mod: [] for mod in mods}

    for k in range(max(2, int(min_modalities)), len(mods) + 1):
        max_subsets = n_resample_two if k == 2 else n_resample_three
        for mod_combo in itertools.combinations(mods, k):
            combo_set = set(mod_combo)
            in_combo = t.ones_like(present[mods[0]])
            for mod in mods:
                in_combo = in_combo & (present[mod] if mod in combo_set else ~present[mod])
            idx = in_combo.nonzero(as_tuple=False).flatten()
            if idx.numel() == 0:
                continue

            proper_subsets = [
                sub
                for r in range(k - 1, 0, -1)
                for sub in itertools.combinations(mod_combo, r)
            ]
            if max_subsets > len(proper_subsets):
                raise ValueError(
                    f"max_subsets={max_subsets} exceeds {len(proper_subsets)} deterministic {k}-mod subsets"
                )
            for keep_mods in proper_subsets[:max_subsets]:
                keep = set(keep_mods)
                extra_idx_parts.append(idx)
                for mod in mods:
                    view_mask = data_mask[mod].index_select(0, idx).clone()
                    if mod not in keep:
                        view_mask[:] = True
                    mask_parts[mod].append(view_mask)

    if extra_idx_parts:
        extra_idx = t.cat(extra_idx_parts, dim=0)
        extra_data_mask = {mod: t.cat(parts, dim=0) for mod, parts in mask_parts.items()}
    else:
        extra_idx = t.empty((0,), dtype=t.long, device=device)
        extra_data_mask = {
            mod: data_mask[mod].new_empty((0, data_mask[mod].shape[1]))
            for mod in mods
        }
    return extra_idx, extra_data_mask


def apply_cl_sequence_dropout(
    data_mask: dict[str, t.Tensor],
    drop_prob: float,
) -> dict[str, t.Tensor]:
    """
    Randomly hide individual observed sequence tokens across CL sample representations.

    Augments only tokens that are currently visible in a view. Preserves at least one
    visible token per already-visible modality/sample so views do not accidentally
    become empty.
    """
    if drop_prob <= 0.0:
        return data_mask

    out: dict[str, t.Tensor] = {}
    for mod, mask in data_mask.items():
        visible = ~mask
        if visible.numel() == 0:
            out[mod] = mask
            continue

        drop = (t.rand(mask.shape, device=mask.device) < drop_prob) & visible

        visible_after = visible & ~drop
        needs_keep = visible.any(dim=1) & ~visible_after.any(dim=1)
        if needs_keep.any():
            # Pick one originally visible position to keep for each affected row.
            weights = visible.float() * (t.rand(mask.shape, device=mask.device) + 1e-6)
            keep_idx = weights.argmax(dim=1)
            rows = needs_keep.nonzero(as_tuple=False).flatten()
            drop[rows, keep_idx.index_select(0, rows)] = False

        out[mod] = mask | drop

    return out


def cl_modality_counts(missing_mask: dict[str, t.Tensor]) -> t.Tensor:
    present = [
        (~missing_mask["geno"]).any(dim=1),
        (~missing_mask["pheno"]).any(dim=1),
        (~missing_mask["img"]).any(dim=1),
    ]
    return t.stack(present, dim=0).sum(dim=0)


def run_epoch(
    model,
    cls_align,
    loader,
    device,
    train_cfg,
    e: int,
    mod_cfgs,
    is_train: bool = True,
    optimizer: Optional[t.optim.Optimizer] = None,
    scaler: Optional[t.amp.GradScaler] = None,
    pheno_is_binary: Optional[t.Tensor] = None,
    pheno_pos_weights: Optional[t.Tensor] = None,
    pheno_categories: Optional[list] = None,
):
    """
    Unified training/validation epoch loop.
    
    Args:
        is_train: If True, runs training (backprop + optimizer step). 
                  If False, runs validation (no gradients).
        optimizer: Required if is_train=True.
        scaler: Optional AMP scaler, used if is_train=True and use_amp=True.
    """
    if is_train:
        model.train()
        assert optimizer is not None, "optimizer required for training"
    else:
        model.eval()

    amp_dtype = t.bfloat16 if t.cuda.is_bf16_supported() else t.float16
    use_amp = (device.type == "cuda") and train_cfg["use_amp"]

    loss_sum = 0.0
    n_batches = 0

    geno_cfg, pheno_cfg, img_cfg = mod_cfgs

    counts = utils.init_counts(mods=["geno", "pheno", "img"], device=device)

    # get cl weight
    w_cl = get_cl_weight(train_cfg["cl"], e)
    n_resample_two = int(train_cfg["cl"].get("n_resample_two", 2))
    n_resample_three = int(train_cfg["cl"].get("n_resample_three", 6))
    sequence_drop_prob = float(train_cfg["cl"].get("sequence_drop_prob", 0.0))

    prefix = "train" if is_train else "val"
    it = tqdm(loader, desc=f"{prefix.capitalize()} epoch {e}") if utils.get_rank() == 0 else loader

    # Use no_grad context for validation
    grad_context = contextlib.nullcontext() if is_train else t.no_grad()

    # Load ordinal category weights to tensor
    geno_cw = t.tensor(train_cfg["geno_abs_class_weights"], dtype=t.float32, device=device)
    ptog_map = t.as_tensor(geno_cfg.ptog_map, device=device, dtype=t.float32)
    
    with grad_context:
        for batch in it:
            geno = batch["geno"]
            geno_raw = geno["raw"].to(device, non_blocking=True)
            geno_emb = geno["emb"].to(device, non_blocking=True)
            geno_missing_mask = geno["missing_mask"].to(device, non_blocking=True)
            geno_raw_mask = geno["raw_mask"].to(device, non_blocking=True)

            pheno = batch["pheno"]
            pheno_raw = pheno["raw"].to(device, non_blocking=True)
            pheno_emb = pheno["emb"].to(device, non_blocking=True)
            pheno_missing_mask = pheno["missing_mask"].to(device, non_blocking=True)
            pheno_isna_mask = pheno["isna_mask"].to(device, non_blocking=True)
            if "resid" not in pheno or "covar" not in pheno:
                raise RuntimeError(
                    "Phenotype batch missing 'resid' or 'covar' fields required for residualized pre-training"
                )
            pheno_resid = pheno["resid"].to(device, non_blocking=True)
            pheno_covar = pheno["covar"].to(device, non_blocking=True)

            img = batch["img"]
            img_raw = img["raw"].to(device, non_blocking=True)
            img_emb = img["emb"].to(device, non_blocking=True)
            img_missing_mask = img["missing_mask"].to(device, non_blocking=True)
            img_raw_missing_mask = img.get("raw_missing_mask")
            if img_raw_missing_mask is not None:
                img_raw_missing_mask = img_raw_missing_mask.to(device, non_blocking=True)

            # Augment training batch with all non-empty proper modality-subset views (paper Eq. 2)
            base_batch_size = geno_emb.shape[0]
            input_z = {"geno": geno_emb, "pheno": pheno_emb, "img": img_emb}
            input_data_mask = {"geno": geno_missing_mask, "pheno": pheno_missing_mask, "img": img_missing_mask}

            cl_sample_ids = t.empty((0,), dtype=t.long, device=device)
            cl_valid_mask = t.zeros((base_batch_size,), dtype=t.bool, device=device)
            if is_train and w_cl > 0:
                base_has_any = cl_modality_counts(input_data_mask) >= 1
                cl_extra_idx, cl_view_data_mask = build_cl_subset_views(
                    input_data_mask,
                    min_modalities=int(train_cfg["cl"].get("min_modalities", 2)),
                    n_resample_two=n_resample_two,
                    n_resample_three=n_resample_three,
                )
                input_z = {mod: append_indexed_rows(z, cl_extra_idx) for mod, z in input_z.items()}
                input_data_mask = {
                    mod: t.cat([dm, cl_view_data_mask[mod]], dim=0)
                    for mod, dm in input_data_mask.items()
                }
                # Apply per-token sequence dropout independently to ALL views (including base
                # full-modality views) before sampling MLM loss masks.
                input_data_mask = apply_cl_sequence_dropout(
                    input_data_mask,
                    drop_prob=sequence_drop_prob,
                )
                geno_raw = append_indexed_rows(geno_raw, cl_extra_idx)
                geno_raw_mask = append_indexed_rows(geno_raw_mask, cl_extra_idx)
                pheno_raw = append_indexed_rows(pheno_raw, cl_extra_idx)
                pheno_resid = append_indexed_rows(pheno_resid, cl_extra_idx)
                pheno_covar = append_indexed_rows(pheno_covar, cl_extra_idx)
                pheno_isna_mask = append_indexed_rows(pheno_isna_mask, cl_extra_idx)
                img_raw = append_indexed_rows(img_raw, cl_extra_idx)
                img_raw_missing_mask = append_indexed_rows(img_raw_missing_mask, cl_extra_idx)

                base_sample_ids = t.arange(base_batch_size, dtype=t.long, device=device)
                cl_sample_ids = t.cat([base_sample_ids, cl_extra_idx], dim=0)
                cl_valid_mask = t.cat(
                    [base_has_any, t.ones(cl_extra_idx.numel(), dtype=t.bool, device=device)],
                    dim=0,
                )

            # Sample independent token-level MLM loss masks for every view after sequence dropout
            # so tokens dropped as [MISSING] are never simultaneously loss-masked.
            input_loss_mask = sample_cl_view_loss_masks(input_data_mask, mod_cfgs)

            img_metric_loss_mask = utils.reduce_seq_mask_to_raw_seq(
                input_loss_mask["img"],
                img_cfg.seq_to_raw_seq_idx,
                int(img_cfg.raw_seq_len),
                reduce="any",
            )
            img_pixel_loss_mask = utils.img_seq_mask_to_pixel_mask(
                input_loss_mask["img"],
                img_cfg,
                d_img=int(img_raw.shape[-1]),
            )
            if img_raw_missing_mask is not None:
                img_metric_loss_mask = img_metric_loss_mask & ~img_raw_missing_mask
                img_pixel_loss_mask = img_pixel_loss_mask & (~img_raw_missing_mask[:, :, None, None, None])

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            with t.amp.autocast(device.type, enabled=use_amp, dtype=amp_dtype):
                x_hat, _, z_cls_hat = model(
                    z=input_z,
                    loss_mask=input_loss_mask,
                    data_mask=input_data_mask,
                )
                geno_hat, pheno_hat, img_hat = x_hat["geno"], x_hat["pheno"], x_hat["img"]

                cls_loss = t.tensor(0.0, device=device)
                if is_train and w_cl > 0 and z_cls_hat is not None and cls_align is not None:
                    cls_loss = cls_align(z_cls_hat[cl_valid_mask], cl_sample_ids[cl_valid_mask])


                # map geno loss mask to genes
                geno_loss_mask = ((input_loss_mask["geno"].float() @ ptog_map) > 0) # B G
                geno_loss_mask = geno_loss_mask.unsqueeze(-1) & geno_raw_mask

                geno_masked_loss, _ = utils.compute_loss(mod="geno", logits=geno_hat, labels=geno_raw, loss_mask=geno_loss_mask, geno_class_weights=geno_cw, p2g_map=ptog_map)
                pheno_masked_loss, pheno_loss_stats = utils.compute_pheno_loss_grouped(
                    pheno_hat=pheno_hat,
                    pheno_raw=pheno_raw,
                    pheno_loss_mask=input_loss_mask["pheno"],
                    pheno_isna_mask=pheno_isna_mask,
                    categories=pheno_categories,
                    pos_weights=pheno_pos_weights,
                    pheno_resid=pheno_resid,
                    pheno_covar=pheno_covar,
                )
                img_masked_loss, _ = utils.compute_loss(
                    mod="img",
                    logits=img_hat,
                    labels=img_raw,
                    loss_mask=img_metric_loss_mask,
                    img_pixel_mask=img_pixel_loss_mask,
                )

                lw = train_cfg["loss_weights"]
                total_w = sum(lw.values())
                loss = (
                    (lw["geno"] / total_w) * geno_masked_loss +
                    (lw["pheno"] / total_w) * pheno_masked_loss +
                    (lw["img"] / total_w) * img_masked_loss +
                    w_cl * cls_loss
                )
            
            if is_train:
                if use_amp and scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    if utils.is_dist() and cls_align is not None:
                        for p in cls_align.parameters():
                            if p.grad is not None:
                                dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
                    grad_norm = t.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.get("grad_clip", 1.0))
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    if utils.is_dist() and cls_align is not None:
                        for p in cls_align.parameters():
                            if p.grad is not None:
                                dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
                    grad_norm = t.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.get("grad_clip", 1.0))
                    optimizer.step()

            with t.no_grad():
                pheno_metric_mask = utils.build_pheno_metric_mask(
                    input_loss_mask["pheno"][:base_batch_size],
                    pheno_isna_mask[:base_batch_size],
                    pheno_categories,
                )
                counts = utils.update_counts(
                    counts,
                    geno_hat[:base_batch_size],
                    geno_raw[:base_batch_size],
                    geno_loss_mask[:base_batch_size],
                    mod="geno",
                    p2g_map=ptog_map,
                )
                pheno_eval_logits = pheno_hat[:base_batch_size]
                pheno_eval_labels = pheno_raw[:base_batch_size]
                if pheno_is_binary is not None:
                    covar_logit_base = t.logit(
                        t.nan_to_num(pheno_covar[:base_batch_size].float(), nan=0.5).clamp(1e-7, 1.0 - 1e-7)
                    ).to(dtype=pheno_eval_logits.dtype)
                    pheno_eval_logits = t.where(
                        pheno_is_binary, pheno_eval_logits + covar_logit_base, pheno_eval_logits
                    )
                    pheno_eval_labels = t.where(
                        pheno_is_binary,
                        pheno_raw[:base_batch_size],
                        t.nan_to_num(pheno_resid[:base_batch_size], nan=0.0),
                    )
                counts = utils.update_counts(
                    counts,
                    pheno_eval_logits,
                    pheno_eval_labels,
                    pheno_metric_mask,
                    is_bin=pheno_is_binary,
                    mod="pheno",
                )
                counts = utils.update_counts(
                    counts,
                    img_hat[:base_batch_size],
                    img_raw[:base_batch_size],
                    img_metric_loss_mask[:base_batch_size],
                    mod="img",
                )

            if utils.get_rank() == 0 and (wandb.run is not None):
                log_dict = {
                    f"{prefix}/geno_masked_loss_batch": float(geno_masked_loss.detach().cpu()),
                    f"{prefix}/pheno_masked_loss_batch": float(pheno_masked_loss.detach().cpu()),
                    f"{prefix}/img_masked_loss_batch": float(img_masked_loss.detach().cpu()),
                    f"{prefix}/cls_align_loss_batch": float(cls_loss.detach().cpu()),
                    f"{prefix}/total_loss_batch": float(loss.detach().cpu()),
                    f"{prefix}/cl_weight": float(w_cl),
                    f"{prefix}/cl_views_batch": int(cl_valid_mask.sum().item()),
                }
                log_dict.update({f"{prefix}/{k}_batch": float(v) for k, v in pheno_loss_stats.items()})
                if is_train:
                    log_dict["train/grad_norm"] = float(grad_norm)
                    for pg in optimizer.param_groups:
                        name = pg.get("name", "group")
                        log_dict[f"{prefix}/lr/{name}"] = float(pg["lr"])
                if cls_align is not None:
                    base_cls_align = unwrap_ddp(cls_align)
                    log_dict[f"{prefix}/cls_align_logit_temp"] = float(
                        base_cls_align.logit_temp.exp().clamp(max=base_cls_align.max_logit_temp).detach().cpu()
                    )
                    log_dict[f"{prefix}/cls_align_bias"] = float(base_cls_align.bias.detach().cpu())
                wandb.log(log_dict)

            loss_sum += float(loss.detach().cpu())
            n_batches += 1

    # DDP reduce
    loss_sum_t = t.tensor(loss_sum, device=device)
    n_batches_t = t.tensor(n_batches, device=device, dtype=t.float32)
    for el in [loss_sum_t, n_batches_t]:
        utils.ddp_all_reduce_sum(el)
    epoch_loss = (loss_sum_t / (n_batches_t + 1e-8)).item()

    metrics = utils.compute_metrics(
        counts,
        mods=["geno", "pheno", "img"],
        prefix=prefix,
        geno_cw=geno_cw,
    )

    if utils.get_rank() == 0 and wandb.run is not None:
        wandb.log({f"{prefix}/loss_epoch": epoch_loss, **metrics})

    return epoch_loss

def main(
    exp_id: int,
    config_path: str | Path = "pm1/config.yml",
    wandb_project: str = "PM1",
    seed: int = 42,
):
    # ========================= LOAD CONFIG =========================#
    ## Experiment number
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        dist.init_process_group(backend="nccl")
        rank = utils.get_rank()
        t.cuda.set_device(rank)
        device = t.device("cuda", rank)
        is_main_process = (rank == 0)
        
        world = utils.get_world_size()
        log.info(f"[✓] DDP: rank {rank}/{world} on {device}.")
    else:
        device = t.device("cuda" if t.cuda.is_available() else "cpu")
        is_main_process = True
        rank = 0
        world = 1
        log.info(f"[✓] Using device: {device}.")

    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
    train_cfg = cfg["training"]
    pm1_hyperparams = cfg["pm1"]

    loader_num_workers = int(train_cfg.get("loader_num_workers", 4))
    loader_prefetch_factor = int(train_cfg.get("loader_prefetch_factor", 2))
    persistent_workers = loader_num_workers > 0
    loader_mp_context_name = train_cfg.get("loader_multiprocessing_context")
    loader_mp_context = (
        mp.get_context(loader_mp_context_name)
        if loader_num_workers > 0 and loader_mp_context_name not in (None, "", "none")
        else None
    )
    loader_start_method = loader_mp_context_name or mp.get_start_method(allow_none=True) or "fork"
    prestart_loader_workers = bool(train_cfg.get("prestart_loader_workers", False))
    delay_cuda_seed = (
        prestart_loader_workers
        and device.type == "cuda"
        and loader_num_workers > 0
        and loader_start_method == "fork"
    )
    if delay_cuda_seed and is_main_process:
        log.warning(
            "[!] Using forked DataLoader workers with CUDA; "
            "delaying CUDA seeding until after worker startup to avoid segfaults."
        )
    elif loader_mp_context_name and is_main_process:
        log.info(f"[i] DataLoader multiprocessing context: {loader_mp_context_name}")
    utils.set_seed(seed, seed_cuda=not delay_cuda_seed)
    
    if is_main_process:
        log.info("Pre-training PM1...")
        log.info("Loading config...")

    use_amp = (device.type == "cuda") and train_cfg["use_amp"]
    scaler = None
    if use_amp:
        scaler = t.amp.GradScaler()
        if is_main_process:
            log.info(f"[✓] AMP enabled: {use_amp}")

    out_root = os.environ.get("OUT_PATH", "./out")
    SAVE_PATH = os.path.join(out_root, f"exp_{exp_id}")
    if not os.path.exists(SAVE_PATH):
        os.makedirs(SAVE_PATH, exist_ok=True) 

    with open(os.path.join(SAVE_PATH, "config.yaml"), "w") as f:
        yaml.dump(cfg, f, default_flow_style=False)
    if is_main_process:
        log.info("[✓] Config ready.")

    # ==================== LOAD DATA ===================#
    if is_main_process:
        log.info("Loading data...")
    geno_cfg = ModalityConfig(
        id=cfg["geno"]["id"],
        seq_ids=None,
        raw_data_path=os.environ["GENO_DATA_PATH"],
        emb_data_path=os.environ["GENO_EMBEDDINGS_PATH"],
        d_mod=None,
        d_emb=cfg["geno"]["d_emb"],
        mask_prob=cfg["geno"]["mask_prob"],
        imputation_val=cfg["geno"]["imputation_val"],
        raw_dtype=cfg["geno"]["raw_dtype"],
        emb_dtype=cfg["geno"]["emb_dtype"],
        mask_mode=train_cfg["mask_mode"],
        emb_load_mode=cfg["geno"]["emb_load_mode"],
        raw_load_mode=cfg["geno"]["raw_load_mode"],
        seq_len=cfg["geno"]["seq_len"],
    )
    pheno_cfg = ModalityConfig(
        id=cfg["pheno"]["id"],
        seq_ids=cfg["pheno"]["seq_ids"],
        raw_seq_len=cfg["pheno"].get("raw_seq_len"),
        raw_data_path=os.environ["PHENO_DATA_PATH"],
        emb_data_path=os.environ["PHENO_EMBEDDINGS_PATH"],
        d_mod=cfg["pheno"]["d_mod"],
        d_emb=cfg["pheno"]["d_emb"],
        mask_prob=cfg["pheno"]["mask_prob"],
        imputation_val=cfg["pheno"]["imputation_val"],
        raw_dtype=cfg["pheno"]["raw_dtype"],
        emb_dtype=cfg["pheno"]["emb_dtype"],
        mask_mode=train_cfg["mask_mode"],
        emb_load_mode=cfg["pheno"]["emb_load_mode"],
        raw_load_mode=cfg["pheno"]["raw_load_mode"],
    )
    img_cfg = ModalityConfig(
        id=cfg["img"]["id"],
        seq_ids=cfg["img"].get("seq_ids"),
        raw_seq_ids=cfg["img"].get("raw_seq_ids"),
        token_pool_grid=cfg["img"].get("token_pool_grid"),
        raw_data_path=os.environ["IMG_DATA_PATH"],
        emb_data_path=os.environ["IMG_EMBEDDINGS_PATH"],
        d_mod=cfg["img"]["d_mod"],
        d_emb=cfg["img"]["d_emb"],
        mask_prob=cfg["img"]["mask_prob"],
        imputation_val=cfg["img"]["imputation_val"],
        raw_dtype=cfg["img"]["raw_dtype"],
        emb_dtype=cfg["img"]["emb_dtype"],
        mask_mode=train_cfg["mask_mode"],
        emb_load_mode=cfg["img"]["emb_load_mode"],
        raw_load_mode=cfg["img"]["raw_load_mode"],
    )

    if is_main_process:
        ini = time.perf_counter()
    store = FusionStore(
        sample_ids_path=os.environ["SAMPLE_IDS_PATH"],
        geno_cfg=geno_cfg,
        pheno_cfg=pheno_cfg,
        img_cfg=img_cfg,
        splits=["train", "val"],
        ukb_only=train_cfg.get("ukb_only", False),
    )

    standardize_embeddings = train_cfg.get("standardize_embeddings", True)

    train_dataset = store.get_split(
        split="train",
        standardize=standardize_embeddings
    )
    val_dataset = store.get_split(split="val")

    if standardize_embeddings:
        train_standard_stats = train_dataset.get_standard_stats()
        if is_main_process:
            stats_path = Path(SAVE_PATH) / "standard_stats"
            utils.save_standard_stats(train_standard_stats, stats_path)
            log.info(f"[✓] Saved standardization stats to {stats_path}")
    else:
        train_standard_stats = None
        if is_main_process:
            log.info("[i] Embedding standardization disabled.")

    if is_main_process:
        elapsed = time.perf_counter() - ini
        log.info(f"Training dataset length: {len(train_dataset)}.")
        log.info(f"Val dataset length: {len(val_dataset)}.")
        log.info(f"[✓] Finished loading data in {elapsed:.2f}s.")

    train_sampler = DistributedSampler(train_dataset, shuffle=True) if world > 1 else None
    val_sampler = DistributedSampler(val_dataset, shuffle=False) if world > 1 else None

    train_loader = DataLoader(
        train_dataset,
        batch_size=train_cfg["loader_batch_size"],
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        multiprocessing_context=loader_mp_context,
        num_workers=loader_num_workers,
        pin_memory=True, 
        persistent_workers=persistent_workers, 
        prefetch_factor=loader_prefetch_factor if loader_num_workers > 0 else None,
        collate_fn=FusionCollator(store)
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=train_cfg["loader_batch_size"],
        sampler=val_sampler,
        multiprocessing_context=loader_mp_context,
        shuffle=(val_sampler is None),
        num_workers=loader_num_workers,
        pin_memory=True, 
        persistent_workers=persistent_workers,   
        prefetch_factor=loader_prefetch_factor if loader_num_workers > 0 else None,
        collate_fn=FusionCollator(store)   
    )
        
    if is_main_process:
        log.info("[✓] Data loaders ready.")

    # Upsampling
    pheno_is_binary, pheno_pos_weights, _, _ = utils.load_pheno_meta_data(os.environ["PHENO_DATA_PATH"], device)
    pheno_pos_weights = utils.scale_posw(w=pheno_pos_weights, wtop=train_cfg["max_pheno_weight"])
    if not train_cfg["balance_pheno"]:
        pheno_pos_weights = None

    # Per-category info for the pheno decoder
    pheno_categories = utils.build_pheno_categories(
        meta_path=os.environ["PHENO_DATA_PATH"],
        category_mapping_path=os.environ["PHENO_CATEGORY_MAPPING_PATH"],
    )
    if is_main_process:
        log.info(f"[✓] Built {len(pheno_categories)} pheno categories.")

    workers_prestarted = (
        utils.maybe_prestart_fork_workers(train_loader, val_loader, device, is_main_process, log)
        if prestart_loader_workers
        else False
    )
    if delay_cuda_seed and workers_prestarted:
        if is_main_process:
            log.info("[i] Reseeding CUDA after forked DataLoader workers are running.")
        utils.set_seed(seed, seed_cuda=True)

    # ======================== INIT MODEL ========================#
    mod_cfgs = [geno_cfg, pheno_cfg, img_cfg]
    pm1_cfg = PM1Config(
        mod_ids=[cfg.id for cfg in mod_cfgs],
        fusion_cfg=FusionConfig(
            modalities=[cfg.id for cfg in mod_cfgs],
            latent_dims={cfg.id: cfg.d_emb for cfg in mod_cfgs},
            seq_lens={cfg.id: cfg.seq_len for cfg in mod_cfgs},
            d_model=pm1_hyperparams["fusion_cfg"]["d_model"],
            nhead=pm1_hyperparams["fusion_cfg"]["nhead"],
            num_layers=pm1_hyperparams["fusion_cfg"]["num_layers"],
            d_mlp_mult=pm1_hyperparams["fusion_cfg"]["d_mlp_mult"],
            act=pm1_hyperparams["fusion_cfg"]["act"],
            input_dropout_p=pm1_hyperparams["fusion_cfg"]["input_dropout_p"],
            use_cls=pm1_hyperparams["fusion_cfg"]["use_cls"],
            use_mod_embed=pm1_hyperparams["fusion_cfg"].get("use_mod_embed", True),
        ),
        geno_cfg=GenoDecoderConfig(
            model_cfg=PwayAEConfig(
                n_genes=pm1_hyperparams["geno_decoder"]["n_genes"],
                n_pways=pm1_hyperparams["geno_decoder"]["n_pways"],
                d_g=pm1_hyperparams["geno_decoder"]["d_g"],
                d_zg=pm1_hyperparams["geno_decoder"]["d_zg"],
                d_zp=pm1_hyperparams["geno_decoder"]["d_zp"],
                nheads=pm1_hyperparams["geno_decoder"]["nheads"],
                p_drop=pm1_hyperparams["geno_decoder"]["p_drop"],
                d_snp=pm1_hyperparams["geno_decoder"]["d_snp"],
                n_classes=pm1_hyperparams["geno_decoder"]["n_classes"],
                n_g2p_layers=pm1_hyperparams["geno_decoder"]["n_g2p_layers"],
                n_p2g_layers=pm1_hyperparams["geno_decoder"]["n_p2g_layers"],
                n_snp_layers=pm1_hyperparams["geno_decoder"]["n_snp_layers"],
            ),
            ptog_map_path=os.environ["GENO_DATA_PATH"],
        ),
        pheno_cfg=PhenoDecoderConfig(
            latent_dim=pheno_cfg.d_emb,
            categories=pheno_categories,
            n_depth=pm1_hyperparams["pheno_decoder"]["n_depth"],
            n_multiples=pm1_hyperparams["pheno_decoder"]["n_multiples"],
            total_phenos=cfg["pheno"]["d_mod"][0],
            verbose=False,
        ),
        img_cfg=ImgDecoderConfig(
            d_model=img_cfg.d_emb,
            d_img=cfg["img"]["d_mod"][0][1],
            patch=pm1_hyperparams["img_decoder"]["patch"],
            d_dec=pm1_hyperparams["img_decoder"]["d_dec"],
            depth=pm1_hyperparams["img_decoder"]["depth"],
            n_heads=pm1_hyperparams["img_decoder"]["n_heads"],
            mlp_ratio=pm1_hyperparams["img_decoder"]["mlp_ratio"],
            dropout=pm1_hyperparams["img_decoder"]["dropout"],
            seq_img=img_cfg.raw_seq_len,
            token_to_img_idx=img_cfg.seq_to_raw_seq_idx,
        ),
        emb_standard_stats=train_standard_stats,
    )
    model = PM1(cfg=pm1_cfg)
    model.to(device)
    model = t.compile(model, mode="reduce-overhead")

    # load ckpt weights if training from checkpoint
    if train_cfg["preinit_decoder"]:
        init_decoders(model, is_main_process)

    if train_cfg.get("resume_from_ckpt", False):
        pm1_ckpt_path = os.environ.get("PM1_CKPT")
        pm1_ckpt_path = None if (pm1_ckpt_path == "") else pm1_ckpt_path
        if not pm1_ckpt_path:
            raise ValueError("resume_from_ckpt=True but env var PM1_CKPT is not set")

        assert os.path.isfile(pm1_ckpt_path), f"Checkpoint file {pm1_ckpt_path} does not exist"

        if is_main_process:
            log.info(f"[✓] Resuming full model from {pm1_ckpt_path}")

        state = t.load(pm1_ckpt_path, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
            state = state["state_dict"]
        state = utils.strip_module_prefix(state)

        missing, unexpected = model.load_state_dict(state, strict=False)

        if is_main_process and missing:
            log.warning(f"[PM1 resume] Missing keys: {missing[:50]}{'...' if len(missing)>50 else ''}")
        if is_main_process and unexpected:
            log.warning(f"[PM1 resume] Unexpected keys: {unexpected[:50]}{'...' if len(unexpected)>50 else ''}")
    else:
        if is_main_process:
            log.info("[i] Not resuming full model checkpoint.")
    
    # copy model to devices if using ddp
    if utils.is_dist():
        model = t.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[device.index],
            output_device=device.index,
            find_unused_parameters=True,
            broadcast_buffers=False,
        )

    if is_main_process:
        log.info("[✓] Model ready.")

    # ==================== Specification of loss f ===================#
    if is_main_process:
        if train_cfg["cl"].get("use_cl", False):
            log.info(f"[✓] CLS contrastive loss ON (λ={train_cfg['cl']['lambda']})")
        else:
            log.info("[i] CLS contrastive loss OFF")

    cls_align = None
    if train_cfg["cl"].get("use_cl", False):
        cls_align = CLSAlignLoss(
            tau=float(train_cfg["cl"].get("tau", 0.1)),
            init_bias=float(train_cfg["cl"].get("init_bias", -10.0)),
        ).to(device)
        # Keep cls_align unwrapped: _forward_distributed gathers CLS tokens across
        # ranks via differentiable all_gather, and we manually all_reduce(AVG)
        # logit_temp/bias gradients after backward so they match the global Eq. 2 loss.

    # ======================== INIT OPTIMIZER ======================== #
    opt_cfg = train_cfg["optimizer"]
    base_model = model.module if isinstance(model, t.nn.parallel.DistributedDataParallel) else model
    param_list = [
        {"name": "fusion", "params": base_model.fusion_model.parameters(), "lr": opt_cfg["lr_main"], "initial_lr": opt_cfg["lr_main"]},
        {"name": "geno_decoder", "params": base_model.decoders["geno"].parameters(), "lr": opt_cfg["lr_geno_decoder"], "initial_lr": opt_cfg["lr_geno_decoder"]},
        {"name": "pheno_decoder", "params": base_model.decoders["pheno"].parameters(), "lr": opt_cfg["lr_pheno_decoder"], "initial_lr": opt_cfg["lr_pheno_decoder"]},
        {"name": "img_decoder", "params": base_model.decoders["img"].parameters(), "lr": opt_cfg["lr_img_decoder"], "initial_lr": opt_cfg["lr_img_decoder"]},
    ]
    if cls_align is not None:
        param_list.append({
            "name": "cls_align",
            "params": unwrap_ddp(cls_align).parameters(),
            "lr": opt_cfg["lr_main"],
            "initial_lr": opt_cfg["lr_main"],
        })
    optimizer = t.optim.AdamW(param_list, weight_decay=opt_cfg["weight_decay"])

    if is_main_process:
        log.info("[✓] Optimizer ready.")

    # ======================== INIT SCHEDULER ========================#
    sched_cfg = train_cfg.get("scheduler")
    if sched_cfg is not None:
        warmup_epochs = sched_cfg.get("warmup_epochs", 0)
        total_epochs = train_cfg["epochs"]
        cosine_period = total_epochs - warmup_epochs
        assert cosine_period > 0, "cosine scheduler: warmup_epochs must be < total epochs"

        if warmup_epochs > 0:
            warmup_scheduler = t.optim.lr_scheduler.LinearLR(
                optimizer,
                start_factor=sched_cfg.get("warmup_start_factor", 0.1),
                end_factor=1.0,
                total_iters=warmup_epochs,
            )
            cosine_scheduler = t.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=cosine_period,
                eta_min=sched_cfg.get("eta_min", 0.0),
            )
            lr_scheduler = t.optim.lr_scheduler.SequentialLR(
                optimizer,
                schedulers=[warmup_scheduler, cosine_scheduler],
                milestones=[warmup_epochs],
            )
        else:
            lr_scheduler = t.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=total_epochs,
                eta_min=sched_cfg.get("eta_min", 0.0),
            )
    else:
        lr_scheduler = None
    
    if is_main_process:
        log.info("[✓] Scheduler ready.")

    # ======================== INIT WANDB ========================#
    if train_cfg["monitor"] and is_main_process:
        log.info("Initializing wandb ...")
        os.environ["WANDB_START_METHOD"] = "thread"

        wandb_id_file = os.path.join(SAVE_PATH, "wandb_run_id.txt")
        if os.path.isfile(wandb_id_file): #run has already been started for this experiment ⇒ resume it
            with open(wandb_id_file, "r") as f:
                wandb_run_id = f.read().strip()
            wandb_resume = "allow"            # "allow" = resume if exists, else new
            log.info(f"[✓] Resuming W&B run id {wandb_run_id}")
        else: # Fresh experiment folder ⇒ create a new run id and persist it
            wandb_run_id = wandb.util.generate_id()
            with open(wandb_id_file, "w") as f:
                f.write(wandb_run_id)
            wandb_resume = None               # new run
            log.info(f"[✓] Starting new W&B run id {wandb_run_id}")

        wandb.init(
            project=wandb_project,
            dir=SAVE_PATH,
            config=cfg,
            resume=wandb_resume,
            id=wandb_run_id,
            name=f"Experiment #{exp_id}"
        )
        log.info("[✓] Wandb set.")

    #======================== TRAINING ========================#
    best_val = float("inf")
    start_early_stopping = (
        train_cfg["cl"]["warmup_epochs"] + train_cfg["cl"]["ramp_epochs"]
        if train_cfg["cl"]["use_cl"]
        else 0
    )
    patience = train_cfg.get("early_stopping_patience", 5)
    min_delta = train_cfg.get("early_stopping_min_delta", 0.0)
    bad_epochs = 0

    if is_main_process:
        log.info(f"Starting training. Starting to check for early stopping after {start_early_stopping} epochs...")
    for e in range(train_cfg["epochs"]):
        if hasattr(train_sampler, "set_epoch"):
            train_sampler.set_epoch(e)

        # train epoch
        run_epoch(
            model=model,
            cls_align=cls_align,
            loader=train_loader,
            device=device,
            train_cfg=train_cfg,
            e=e,
            mod_cfgs=mod_cfgs,
            is_train=True,
            optimizer=optimizer,
            scaler=scaler if use_amp else None,
            pheno_is_binary=pheno_is_binary,
            pheno_pos_weights=pheno_pos_weights,
            pheno_categories=pheno_categories,
        )

        # val epoch
        do_val = (val_loader is not None) and (e % train_cfg.get("val_scheduler", 1) == 0)
        if do_val:
            val_loss = run_epoch(
                model=model,
                cls_align=cls_align,
                loader=val_loader,
                device=device,
                train_cfg=train_cfg,
                e=e,
                mod_cfgs=mod_cfgs,
                is_train=False,
                pheno_is_binary=pheno_is_binary,
                pheno_pos_weights=pheno_pos_weights,
                pheno_categories=pheno_categories,
            )

            if lr_scheduler is not None:
                lr_scheduler.step()

            if e >= start_early_stopping:
                improved = (val_loss < (1 - min_delta) * best_val)
                if improved:
                    best_val = val_loss
                    bad_epochs = 0

                    if is_main_process:
                        checkpoint_dir = Path(SAVE_PATH) / "checkpoints"
                        checkpoint_dir.mkdir(parents=True, exist_ok=True)
                        best_model_path = checkpoint_dir / "best_model_pretraining.pt"
                        t.save((model.module if world > 1 else model).state_dict(), best_model_path)
                        log.info(f"[✓] New best val loss {best_val:.6f} at epoch {e}. Saved → {best_model_path}")
                else:
                    bad_epochs += 1

                stop_flag = t.tensor(int(bad_epochs >= patience), device=device)
                utils.ddp_all_reduce_sum(stop_flag)  # if any rank wants to stop, sum>0
                if stop_flag.item() > 0:
                    if is_main_process:
                        log.info(f"[✓] Early stopping triggered at epoch {e}.")
                    break
        elif lr_scheduler is not None:
            lr_scheduler.step()

    if utils.is_dist():
        dist.barrier()
        dist.destroy_process_group()

    if train_cfg["monitor"] and is_main_process:
        wandb.finish()
        log.info("[✓] Finished training.")

if __name__ == "__main__": 
    Fire(main)
