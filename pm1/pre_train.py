"""Pre-train PM1's fusion transformer on precomputed genotype, phenotype and image embeddings.

Objective: masked reconstruction of each modality through its decoder, plus a CLS
contrastive (InfoNCE) alignment loss across modality subsets. Hyperparameters come
from `pm1/config.yml` (`pm1:` and `training:`); data paths from `.env`. Writes the
resolved config to `${OUT_PATH}/exp_<exp_id>/config.yaml` and the best checkpoint
to `${OUT_PATH}/exp_<exp_id>/checkpoints/best_model_pretraining.pt`.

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
import torch_optimizer as torchoptim
import yaml
from dotenv import load_dotenv
from fire import Fire
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

import wandb

from . import utils
from .fusion_model import utils as model_utils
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


#mp.set_start_method("spawn", force=True)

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

        """geno_ckpt_cfg_path = geno_ckpt_dir / "config.yml"
        with open(geno_ckpt_cfg_path, "r") as f:
            geno_ckpt_cfg = yaml.safe_load(f)
        geno_cfg = model.cfg.geno_cfg.model_cfg"""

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

        """pheno_ckpt_cfg_path = pheno_ckpt_dir / "config.yml"
        with open(pheno_ckpt_cfg_path, "r") as f:
            pheno_ckpt_cfg = yaml.safe_load(f)
        pheno_cfg = model.cfg.pheno_cfg.model_cfg"""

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

        """img_ckpt_cfg_path = img_ckpt_dir / "config.yml"
        with open(img_ckpt_cfg_path, "r") as f:
            img_ckpt_cfg = yaml.safe_load(f)
        img_cfg = model.cfg.img_cfg.model_cfg"""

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

def set_lrs(
    model: t.nn.Module,
    optimizer: t.optim.Optimizer,
    train_cfg,
    epoch: int,
    *,
    is_main_process: bool
):
    opt_cfg = train_cfg["optimizer"]
    scheduler_cfg = train_cfg["scheduler"]
    warmup = int(scheduler_cfg.get("decoder_warmup"))
    if warmup <= 0:
        return

    base_model = utils.unwrap_model(model)

    freezing = epoch < warmup

    for dec_name in ["geno", "pheno", "img"]:
        dec = base_model.decoders[dec_name]
        utils.set_requires_grad(dec, not freezing)
        if freezing:
            dec.eval()
        else:
            dec.train()

    if freezing:
        utils.set_group_lr(optimizer, "geno_decoder", 0.0)
        utils.set_group_lr(optimizer, "pheno_decoder", 0.0)
        utils.set_group_lr(optimizer, "img_decoder", 0.0)
    else:
        current_lr_factor = optimizer.param_groups[0]["lr"] / optimizer.param_groups[0]["initial_lr"]
        # restore original LRs exactly once when warmup ends
        utils.set_group_lr(optimizer, "geno_decoder", opt_cfg["lr_geno_decoder"] * current_lr_factor)
        utils.set_group_lr(optimizer, "pheno_decoder", opt_cfg["lr_pheno_decoder"] * current_lr_factor)
        utils.set_group_lr(optimizer, "img_decoder", opt_cfg["lr_img_decoder"] * current_lr_factor)

    if is_main_process and (epoch == 0 or epoch == warmup):
        log.info(
            f"[decoder_warmup] epoch={epoch} freezing={freezing} "
            f"(warmup={warmup})"
        )

def unwrap_ddp(module: t.nn.Module) -> t.nn.Module:
    return module.module if isinstance(module, t.nn.parallel.DistributedDataParallel) else module


def append_indexed_rows(x: t.Tensor | None, idx: t.Tensor) -> t.Tensor | None:
    if x is None or idx.numel() == 0:
        return x
    return t.cat([x, x.index_select(0, idx)], dim=0)


def sample_cl_view_loss_masks(
    data_mask: dict[str, t.Tensor],
    mod_cfgs,
    img_mask_cfg: dict,
) -> dict[str, t.Tensor]:
    geno_cfg, pheno_cfg, img_cfg = mod_cfgs
    return {
        "geno": utils.sample_loss_mask(geno_cfg, data_mask["geno"]),
        "pheno": utils.sample_loss_mask(pheno_cfg, data_mask["pheno"]),
        "img": utils.sample_img_pretrain_loss_mask(
            img_cfg,
            data_mask["img"],
            strategy=img_mask_cfg.get("strategy", "token"),
            mix_prob=float(img_mask_cfg.get("mix_prob", 0.5)),
            block_mask_ratio=float(img_mask_cfg.get("block_mask_ratio", 0.5)),
        )[0],
    }


def simulate_modality_dropout(
    data_mask: dict[str, t.Tensor],
    idx: t.Tensor,
    dropout_prob: float,
    device: t.device,
) -> dict[str, t.Tensor]:
    """
    For each CL view sample (indexed by idx), with probability dropout_prob,
    randomly drops one present modality by setting its data mask to fully missing.
    Samples with only one present modality are never modified.
    Returns the augmented data mask for the selected indices (not the full batch).
    """
    mods = list(data_mask.keys())
    sub = {mod: data_mask[mod].index_select(0, idx).clone() for mod in mods}

    B = idx.numel()
    if B == 0 or dropout_prob <= 0.0:
        return sub

    # (B, n_mods) — True where modality is present
    present = t.stack([(~sub[mod]).any(dim=1) for mod in mods], dim=1)
    n_present = present.sum(dim=1)  # (B,)

    # Weighted random selection among present mods; argmax picks one uniformly
    weights = present.float() * t.rand(B, len(mods), device=device)
    drop_mod_idx = weights.argmax(dim=1)  # (B,)

    do_drop = (n_present >= 2) & (t.rand(B, device=device) < dropout_prob)

    for m_idx, mod in enumerate(mods):
        drop_here = do_drop & (drop_mod_idx == m_idx)
        if drop_here.any():
            sub[mod][drop_here] = True  # mark all tokens of this mod as missing

    return sub


def deterministic_cl_subset_masks(
    data_mask: dict[str, t.Tensor],
    cl_idx_two: t.Tensor,
    cl_idx_three: t.Tensor,
    n_resample_two: int,
    n_resample_three: int,
) -> dict[str, t.Tensor]:
    """
    Build deterministic CL views from all non-empty proper modality subsets.

    Extra CL rows are laid out as:
      [2-mod subset views..., 3-mod subset views...]

    The full-modality view is already present in the base batch, so only proper
    subsets are appended here. For the current UKB setup, 2-mod samples are
    geno+pheno and 3-mod samples are geno+pheno+img.
    """
    two_mod_subsets = [("geno",), ("pheno",)]
    three_mod_subsets = [
        ("geno", "pheno"),
        ("geno", "img"),
        ("pheno", "img"),
        ("geno",),
        ("pheno",),
        ("img",),
    ]
    if n_resample_two > len(two_mod_subsets):
        raise ValueError(f"n_resample_two={n_resample_two} exceeds {len(two_mod_subsets)} deterministic 2-mod subsets")
    if n_resample_three > len(three_mod_subsets):
        raise ValueError(f"n_resample_three={n_resample_three} exceeds {len(three_mod_subsets)} deterministic 3-mod subsets")

    mods = list(data_mask.keys())
    parts: dict[str, list[t.Tensor]] = {mod: [] for mod in mods}

    def append_subset_view(idx: t.Tensor, keep_mods: tuple[str, ...]) -> None:
        keep = set(keep_mods)
        for mod in mods:
            view_mask = data_mask[mod].index_select(0, idx).clone()
            if mod not in keep:
                view_mask[:] = True
            parts[mod].append(view_mask)

    for keep_mods in two_mod_subsets[:n_resample_two]:
        append_subset_view(cl_idx_two, keep_mods)
    for keep_mods in three_mod_subsets[:n_resample_three]:
        append_subset_view(cl_idx_three, keep_mods)

    return {
        mod: t.cat(mod_parts, dim=0) if mod_parts else data_mask[mod].new_empty((0, data_mask[mod].shape[1]))
        for mod, mod_parts in parts.items()
    }


def apply_cl_sequence_dropout(
    data_mask: dict[str, t.Tensor],
    drop_prob: float,
) -> dict[str, t.Tensor]:
    """
    Randomly hide individual observed sequence tokens in CL views.

    This augments only tokens that are currently visible in a view. It preserves
    at least one visible token per already-visible modality/sample so subset
    views do not accidentally become empty.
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
            weights = visible.float() * t.rand(mask.shape, device=mask.device)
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


def cl_eligible_indices(
    missing_mask: dict[str, t.Tensor],
    *,
    min_modalities: int = 2,
) -> t.Tensor:
    n_present = cl_modality_counts(missing_mask)
    return (n_present >= min_modalities).nonzero(as_tuple=False).flatten()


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

    approx_rocauc = bool(train_cfg.get("approx_rocauc", False))
    counts = utils.init_counts(
        mods=["geno", "pheno", "img"],
        device=device,
        approx_rocauc=approx_rocauc,
    )

    # get cl weight
    w_cl = get_cl_weight(train_cfg["cl"], e)
    n_resample_two = int(train_cfg["cl"].get("n_resample_two", 2))
    n_resample_three = int(train_cfg["cl"].get("n_resample_three", 6))
    sequence_drop_prob = float(train_cfg["cl"].get("sequence_drop_prob", 0.0))

    # Ablation: reconstruct on every present position instead of a sampled subset.
    # Absent from older configs -> defaults to False (i.e. current stochastic-mask behaviour).
    always_mask_recon = bool(train_cfg.get("always_mask_recon", False))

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
            geno_loss_mask = utils.sample_loss_mask(geno_cfg, geno_missing_mask, always_mask=always_mask_recon)
            geno_raw_mask = geno["raw_mask"].to(device, non_blocking=True)

            pheno = batch["pheno"]
            pheno_raw = pheno["raw"].to(device, non_blocking=True)
            pheno_emb = pheno["emb"].to(device, non_blocking=True)
            pheno_missing_mask = pheno["missing_mask"].to(device, non_blocking=True)
            pheno_loss_mask = utils.sample_loss_mask(pheno_cfg, pheno_missing_mask, always_mask=always_mask_recon)
            pheno_isna_mask = pheno["isna_mask"].to(device, non_blocking=True)

            img = batch["img"]
            img_raw = img["raw"].to(device, non_blocking=True)
            img_emb = img["emb"].to(device, non_blocking=True)
            img_missing_mask = img["missing_mask"].to(device, non_blocking=True)
            img_mask_cfg = train_cfg.get("img_masking", {})
            # Mixed image pretraining alternates whole-eye masking with within-eye block masking.
            img_loss_mask, _ = utils.sample_img_pretrain_loss_mask(
                img_cfg,
                img_missing_mask,
                strategy=img_mask_cfg.get("strategy", "token"),
                mix_prob=float(img_mask_cfg.get("mix_prob", 0.5)),
                block_mask_ratio=float(img_mask_cfg.get("block_mask_ratio", 0.5)),
                always_mask=always_mask_recon,
            )
            img_raw_missing_mask = img.get("raw_missing_mask")
            if img_raw_missing_mask is not None:
                img_raw_missing_mask = img_raw_missing_mask.to(device, non_blocking=True)

            # upsample samples with multiple modalities for cl loss
            base_batch_size = geno_emb.shape[0]
            input_z = {"geno": geno_emb, "pheno": pheno_emb, "img": img_emb}
            input_loss_mask = {"geno": geno_loss_mask, "pheno": pheno_loss_mask, "img": img_loss_mask}
            input_data_mask = {"geno": geno_missing_mask, "pheno": pheno_missing_mask, "img": img_missing_mask}

            cl_idx = t.empty((0,), dtype=t.long, device=device)
            cl_idx_two = cl_idx
            cl_idx_three = cl_idx
            cl_extra_idx = cl_idx
            if is_train and w_cl > 0:
                cl_idx = cl_eligible_indices(
                    input_data_mask,
                    min_modalities=int(train_cfg["cl"].get("min_modalities", 2)),
                )

                if cl_idx.numel() > 1:
                    n_present = cl_modality_counts(input_data_mask).index_select(0, cl_idx)
                    cl_idx_two = cl_idx[n_present == 2]
                    cl_idx_three = cl_idx[n_present >= 3]
                    _extra_parts = [cl_idx_two] * n_resample_two + [cl_idx_three] * n_resample_three
                    cl_extra_idx = t.cat(_extra_parts, dim=0) if _extra_parts else t.empty((0,), dtype=t.long, device=device)
                    cl_view_data_mask = deterministic_cl_subset_masks(
                        input_data_mask,
                        cl_idx_two,
                        cl_idx_three,
                        n_resample_two,
                        n_resample_three,
                    )
                    cl_view_data_mask = apply_cl_sequence_dropout(
                        cl_view_data_mask,
                        drop_prob=sequence_drop_prob,
                    )
                    cl_view_loss_mask = sample_cl_view_loss_masks(
                        cl_view_data_mask,
                        mod_cfgs,
                        img_mask_cfg,
                    )
                    input_z = {mod: append_indexed_rows(z, cl_extra_idx) for mod, z in input_z.items()}
                    input_data_mask = {
                        mod: t.cat([dm, cl_view_data_mask[mod]], dim=0)
                        for mod, dm in input_data_mask.items()
                    }
                    input_loss_mask = {
                        mod: t.cat([lm, cl_view_loss_mask[mod]], dim=0)
                        for mod, lm in input_loss_mask.items()
                    }
                    geno_raw = append_indexed_rows(geno_raw, cl_extra_idx)
                    geno_raw_mask = append_indexed_rows(geno_raw_mask, cl_extra_idx)
                    pheno_raw = append_indexed_rows(pheno_raw, cl_extra_idx)
                    pheno_isna_mask = append_indexed_rows(pheno_isna_mask, cl_extra_idx)
                    img_raw = append_indexed_rows(img_raw, cl_extra_idx)
                    img_raw_missing_mask = append_indexed_rows(img_raw_missing_mask, cl_extra_idx)
                else:
                    cl_idx = cl_idx[:0]
                    cl_idx_two = cl_idx
                    cl_idx_three = cl_idx
                    cl_extra_idx = cl_idx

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

                # ── Pool-token sigLIP (commented out; replaced by CLS view alignment) ──
                # if cl is not None and w_cl > 0:
                #     cl_loss = cl(z_pool=z_pool, pool_mask={...})
                # else:
                #     cl_loss = t.tensor(0.0, device=device)
                cls_loss = t.tensor(0.0, device=device)
                if w_cl > 0 and z_cls_hat is not None:
                    cl_losses = []
                    n_two = cl_idx_two.numel()
                    n_three = cl_idx_three.numel()
                    D = z_cls_hat.shape[-1]

                    # Build view tensors — empty when no eligible samples on this rank.
                    # This ensures all ranks always make the same number of cls_align calls,
                    # which is required because _forward_distributed calls dist.all_gather.
                    if cl_idx.numel() > 1 and n_two > 0:
                        views_two = [z_cls_hat.index_select(0, cl_idx_two)]
                        for i in range(n_resample_two):
                            views_two.append(z_cls_hat[base_batch_size + i * n_two : base_batch_size + (i + 1) * n_two])
                    else:
                        views_two = [z_cls_hat.new_empty(0, D) for _ in range(n_resample_two + 1)]

                    _off3 = base_batch_size + n_resample_two * n_two
                    if cl_idx.numel() > 1 and n_three > 0:
                        views_three = [z_cls_hat.index_select(0, cl_idx_three)]
                        for i in range(n_resample_three):
                            views_three.append(z_cls_hat[_off3 + i * n_three : _off3 + (i + 1) * n_three])
                    else:
                        views_three = [z_cls_hat.new_empty(0, D) for _ in range(n_resample_three + 1)]

                    # Fixed C(n_views_two, 2) + C(n_views_three, 2) calls — same count on all ranks
                    for i, j in itertools.combinations(range(n_resample_two + 1), 2):
                        cl_losses.append(cls_align(views_two[i], views_two[j]))
                    for i, j in itertools.combinations(range(n_resample_three + 1), 2):
                        cl_losses.append(cls_align(views_three[i], views_three[j]))

                    if cl_losses:
                        cls_loss = t.stack(cl_losses).mean()

                # ── Pool-token sigLIP (commented out; replaced by CLS view alignment) ──
                # if cl is not None and w_cl > 0:
                #     cl_loss = cl(z_pool=z_pool, pool_mask={...})
                # else:
                #     cl_loss = t.tensor(0.0, device=device)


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
                counts = utils.update_counts(
                    counts,
                    pheno_hat[:base_batch_size],
                    pheno_raw[:base_batch_size],
                    pheno_metric_mask,
                    is_bin=pheno_is_binary,
                    mod="pheno",
                    approx_rocauc=approx_rocauc,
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
                    f"{prefix}/cl_pairs_batch": int(cl_idx.numel()),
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
        approx_rocauc=approx_rocauc,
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
            input_noise_std=pm1_hyperparams["fusion_cfg"]["input_noise_std"],
            input_dropout_p=pm1_hyperparams["fusion_cfg"]["input_dropout_p"],
            corruption_probs=pm1_hyperparams["fusion_cfg"]["corruption_probs"],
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
                pos_emb_type=pm1_hyperparams["geno_decoder"].get("pos_emb_type", "fourier"),
                loss_type=train_cfg.get("geno_loss_type", "ordinal"),
            ),
            ptog_map_path=os.environ["GENO_DATA_PATH"],
        ), 
        pheno_cfg=PhenoDecoderConfig(
            latent_dim=pheno_cfg.d_emb,
            categories=pheno_categories,
            n_depth=pm1_hyperparams["pheno_decoder"]["n_depth"],
            n_multiples=pm1_hyperparams["pheno_decoder"]["n_multiples"],
            total_phenos=cfg["pheno"]["d_mod"][0],
            verbose=False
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
            refine=pm1_hyperparams["img_decoder"]["refine"],
            refine_ch=pm1_hyperparams["img_decoder"]["refine_ch"],
            refine_blocks=pm1_hyperparams["img_decoder"]["refine_blocks"],
            seq_img=img_cfg.raw_seq_len,
            token_to_img_idx=img_cfg.seq_to_raw_seq_idx,
        ),
        emb_standard_stats=train_standard_stats
    )
    model = PM1(cfg=pm1_cfg)
    model.to(device)
    #model.apply(model_utils.weight_init)
    model = t.compile(model, mode="reduce-overhead") #options={"triton.cudagraphs": False}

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
        state = model_utils.adapt_fusion_pos_embed_for_img_seq(
            state,
            geno_seq_len=geno_cfg.seq_len,
            pheno_seq_len=pheno_cfg.seq_len,
            new_img_seq_len=img_cfg.seq_len,
            use_cls=pm1_hyperparams["fusion_cfg"]["use_cls"],
            new_img_seq_ids=img_cfg.seq_ids,
        )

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
    #if train_cfg["cl"]["use_cl"]:
    #    cl_cfg = train_cfg["cl"]
    #    cl = sigLIP(
    #        tau=cl_cfg["tau"],
    #        init_bias=cl_cfg["init_bias"],
    #        mod_ids=["geno", "pheno", "img"]
    #    ).to(device)
    #    if utils.is_dist():
    #        cl = t.nn.parallel.DistributedDataParallel(
    #            cl,
    #            device_ids=[device.index],
    #            output_device=device.index,
    #            find_unused_parameters=False,
    #        )
    #    if is_main_process:
    #        log.info(f"[✓] Contrastive loss ON (λ={cl_cfg['lambda']})")
    #else:
    #    cl = None
    #    if is_main_process:
    #        log.info("[i] Contrastive loss OFF")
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
        # Do NOT wrap cls_align in DDP: its parameters are used in multiple forward
        # calls per step (one per view pair), which DDP does not allow. Instead,
        # _forward_distributed handles CLS token gathering via dist.all_gather, and
        # we manually all_reduce logit_temp/bias gradients after backward.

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
    if train_cfg["optimizer"] is not None:
        if train_cfg["optimizer"]["algorithm"] == "Adam":
            optimizer = t.optim.Adam(
                param_list, 
                weight_decay=train_cfg["optimizer"]["weight_decay"]
            )
        elif train_cfg["optimizer"]["algorithm"] == "AdamW":
            optimizer = t.optim.AdamW(
                param_list, 
                weight_decay=train_cfg["optimizer"]["weight_decay"]
            )
        elif train_cfg["optimizer"]["algorithm"] == 'RAdam':
            optimizer = torchoptim.RAdam(
                param_list, 
                betas=(0.9, 0.999),
                eps=1e-8,
                weight_decay=train_cfg['optimizer']['weight_decay'],
            )
        elif train_cfg["optimizer"]["algorithm"] == 'QHAdam':
            optimizer = torchoptim.QHAdam(
                param_list,
                betas=(0.9, 0.999),
                nus=tuple(train_cfg['optimizer']['nus']),
                weight_decay=train_cfg['optimizer']['weight_decay'],
                decouple_weight_decay=False,
                eps=1e-8,
            )
        elif train_cfg["optimizer"]["algorithm"] == 'Lamb':
            optimizer = torchoptim.Lamb(
                param_list, 
                betas=(0.9, 0.999),
                weight_decay=train_cfg['optimizer']['weight_decay'],
                eps=1e-8,
            )
        else:
            raise ValueError(f"Unknown optimizer: {train_cfg['optimizer']['algorithm']}")
    else:
        raise Exception("Missing optimizer")

    if is_main_process:
        log.info("[✓] Optimizer ready.")

    # ======================== INIT SCHEDULER ========================#
    if train_cfg["scheduler"] is not None:
        if train_cfg["scheduler"]["method"] == "plateau":
            lr_scheduler = t.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode="min",
                factor=train_cfg["scheduler"]["factor"],
                patience=train_cfg["scheduler"]["patience"],
                threshold=train_cfg["scheduler"]["threshold"],
                threshold_mode=train_cfg["scheduler"]["mode"],
            )
        elif train_cfg["scheduler"]["method"] == "step":
            lr_scheduler = t.optim.lr_scheduler.StepLR(
                optimizer,
                step_size=train_cfg["scheduler"]["step_size"],
                gamma=train_cfg["scheduler"]["gamma"],
            )
        elif train_cfg["scheduler"]["method"] == "multistep":
            lr_scheduler = t.optim.lr_scheduler.MultiStepLR(
                optimizer,
                milestones=train_cfg["scheduler"]["milestones"],
                gamma=train_cfg["scheduler"]["gamma"],
            )
        elif train_cfg["scheduler"]["method"] == "exponential":
            lr_scheduler = t.optim.lr_scheduler.ExponentialLR(
                optimizer, 
                gamma=train_cfg["scheduler"]["gamma"]
            )
        elif train_cfg["scheduler"]["method"] == "cosine":
            warmup_epochs = train_cfg["scheduler"].get("warmup_epochs", 0)
            total_epochs  = train_cfg["epochs"]
            cosine_period = total_epochs - warmup_epochs
            assert cosine_period > 0, "cosine scheduler: warmup_epochs must be < total epochs"

            if warmup_epochs > 0:
                warmup_scheduler = t.optim.lr_scheduler.LinearLR(
                    optimizer,
                    start_factor=train_cfg["scheduler"].get("warmup_start_factor", 0.1),
                    end_factor=1.0,
                    total_iters=warmup_epochs,
                )
                cosine_scheduler = t.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer,
                    T_max=cosine_period, # how many epochs to decay over
                    eta_min=train_cfg["scheduler"].get("eta_min", 0.0),
                )
                lr_scheduler=t.optim.lr_scheduler.SequentialLR(
                    optimizer,
                    schedulers=[warmup_scheduler, cosine_scheduler],
                    milestones=[warmup_epochs], # switch point
                )
            else:
                lr_scheduler = t.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer,
                    T_max=total_epochs,
                    eta_min=train_cfg["scheduler"].get("eta_min", 0.0),
                )
        else:
            raise Exception("Wrong definition for scheduler")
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
        #wandb.watch(model.module if world > 1 else model, log="all")

    #======================== TRAINING ========================#
    best_val = float("inf")
    length_fusion_schedule = train_cfg["scheduler"]["decoder_warmup"]
    length_cl_schedule = train_cfg["cl"]["warmup_epochs"] + train_cfg["cl"]["ramp_epochs"] if train_cfg["cl"]["use_cl"] else 0
    start_early_stopping = max(length_fusion_schedule, length_cl_schedule)
    patience = train_cfg.get("early_stopping_patience", 5)
    min_delta = train_cfg.get("early_stopping_min_delta", 0.0)
    bad_epochs = 0

    if is_main_process:
        log.info(f"Starting training. Starting to check for early stopping after {start_early_stopping} epochs...")
    for e in range(train_cfg["epochs"]):
        if hasattr(train_sampler, "set_epoch"):
            train_sampler.set_epoch(e)

        set_lrs(model, optimizer, train_cfg, e, is_main_process=is_main_process)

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
                if isinstance(lr_scheduler, t.optim.lr_scheduler.ReduceLROnPlateau):
                    lr_scheduler.step(val_loss)
                else:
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
        else:
            # if no val this epoch, still step non-plateau schedulers
            if lr_scheduler is not None and not isinstance(lr_scheduler, t.optim.lr_scheduler.ReduceLROnPlateau):
                lr_scheduler.step()

    if utils.is_dist():
        dist.barrier()
        dist.destroy_process_group()

    if train_cfg["monitor"] and is_main_process:
        wandb.finish()
        log.info("[✓] Finished training.")

if __name__ == "__main__": 
    Fire(main)
