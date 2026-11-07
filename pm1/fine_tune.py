"""Fine-tune a pre-trained PM1 model to predict one target phenotype.

Loads `${OUT_PATH}/exp_<exp_id>/checkpoints/best_model_pretraining.pt` and trains
the fusion backbone plus a prediction head on `--pheno_id` (or, for `--mod geno|img`,
the target modality's decoder). To make the model robust to missing modalities, each
input modality is hidden as a whole with one Bernoulli draw per individual
(`fine_tune.modality_mask_prob`, tuned per trait in the paper between 0.1 and 0.6).
Early stopping uses the validation ROC-AUC with all modalities visible.
Saves `checkpoints/best_model_ft_<mod>_<pheno_id>_<ft_hash>.pt`, where `<ft_hash>`
is an 8-character hash of the resolved fine-tuning config (also written to
`config_ft_<mod>_<pheno_id>_<ft_hash>.yaml`). Pass that hash as `--ft_id` to
`pm1.evaluate_pheno_pm1`.

Example:
    uv run python -m pm1.fine_tune --exp_id 1 --mod pheno --pheno_id HC434
    # multi-GPU:
    OMP_NUM_THREADS=8 uv run torchrun --nproc_per_node=4 --master_port=29501 \
        -m pm1.fine_tune --exp_id 1 --mod pheno --pheno_id HC434
"""
import contextlib
import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Literal, Optional

import torch as t
import torch.distributed as dist
import torch.nn.functional as F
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


def run_epoch(
    model,
    mod: Literal["geno", "pheno", "img"],
    target_idx: str | None,
    loader,
    device,
    train_cfg,
    e: int,
    mod_cfgs,
    is_train: bool = True,
    optimizer: Optional[t.optim.Optimizer] = None,
    scaler: Optional[t.amp.GradScaler] = None,
    pheno_pos_weights: Optional[t.Tensor] = None,
    pheno_is_binary: Optional[t.Tensor] = None,
    max_batches: Optional[int] = None,
    pheno_cat_idx: Optional[int] = None,
):
    """Run one training or validation epoch.

    During training, every non-target modality is hidden as a whole with one
    Bernoulli draw per individual (probability `mask_prob` of its ModalityConfig).
    During validation, all available modalities stay visible. For `mod="geno"` /
    `mod="img"` the target modality is always masked and reconstructed.

    Args:
        is_train: If True, runs training (backprop + optimizer step).
                  If False, runs validation (no gradients).
        optimizer: Required if is_train=True.
        scaler: Optional AMP scaler, used if is_train=True and use_amp=True.

    Returns:
        (epoch_loss, metrics) averaged over batches and DDP ranks.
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

    counts = utils.init_counts(mods=mod, device=device, approx_rocauc=False)

    prefix = "train" if is_train else "val"
    it = tqdm(loader, desc=f"{prefix.capitalize()} epoch {e}") if utils.get_rank() == 0 else loader

    # Use no_grad context for validation
    grad_context = contextlib.nullcontext() if is_train else t.no_grad()

    # Load ordinal category weights to tensor
    geno_cw = t.tensor(train_cfg["geno_abs_class_weights"], dtype=t.float32, device=device)
    ptog_map = t.as_tensor(geno_cfg.ptog_map, device=device, dtype=t.bool)

    with grad_context:
        for batch_idx, batch in enumerate(it):
            if max_batches is not None and batch_idx >= max_batches:
                break

            geno = batch["geno"]
            geno_emb = geno["emb"].to(device, non_blocking=True)
            geno_missing_mask = geno["missing_mask"].to(device, non_blocking=True)
            geno_loss_mask = utils.sample_loss_mask(
                geno_cfg, geno_missing_mask, always_mask=(mod == "geno"), always_present=(not is_train and mod != "geno")
            )

            pheno = batch["pheno"]
            pheno_emb = pheno["emb"].to(device, non_blocking=True)
            pheno_missing_mask = pheno["missing_mask"].to(device, non_blocking=True)
            # For mod="pheno" the phenotype input is the target-masked embedding (target and leakage
            # traits hidden), so unlike a geno/img target it is not always masked; it is only hidden
            # by the per-individual modality draw like the other inputs.
            pheno_loss_mask = utils.sample_loss_mask(pheno_cfg, pheno_missing_mask, always_present=not is_train)

            pheno_covar = None
            if mod == "pheno":
                raw_covar = pheno.get("covar")
                if raw_covar is None:
                    raise RuntimeError("Batch missing 'covar' field (covariate-only predictions) required for phenotype fine-tuning")
                pheno_covar = raw_covar.to(device, non_blocking=True)

            img = batch["img"]
            img_emb = img["emb"].to(device, non_blocking=True)
            img_missing_mask = img["missing_mask"].to(device, non_blocking=True)
            img_loss_mask = utils.sample_loss_mask(
                img_cfg, img_missing_mask, always_mask=(mod == "img"), always_present=(not is_train and mod != "img")
            )
            img_raw_missing_mask = img.get("raw_missing_mask")
            if img_raw_missing_mask is not None:
                img_raw_missing_mask = img_raw_missing_mask.to(device, non_blocking=True)

            img_label_loss_mask = utils.reduce_seq_mask_to_raw_seq(
                img_loss_mask,
                img_cfg.seq_to_raw_seq_idx,
                int(img_cfg.raw_seq_len),
                reduce="any",
            )
            if img_raw_missing_mask is not None:
                img_label_loss_mask = img_label_loss_mask & ~img_raw_missing_mask

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            use_return_tokens = (mod == "pheno" and pheno_cat_idx is not None)
            with t.amp.autocast(device.type, enabled=use_amp, dtype=amp_dtype):
                model_out = model(
                    z={"geno": geno_emb, "pheno": pheno_emb, "img": img_emb},
                    loss_mask={"geno": geno_loss_mask, "pheno": pheno_loss_mask, "img": img_loss_mask},
                    data_mask={"geno": geno_missing_mask, "pheno": pheno_missing_mask, "img": img_missing_mask},
                    decode=(mod != "pheno"),
                    return_tokens=use_return_tokens,
                )
                if use_return_tokens:
                    logits, _, _, z_tok = model_out
                    base_model = model.module if hasattr(model, "module") else model
                    pred_logits = base_model.head(z_tok["pheno"][:, pheno_cat_idx, :])
                else:
                    logits, _, pred_logits = model_out

                if mod == "geno":
                    labels = geno["raw"].to(device, non_blocking=True)
                    
                    gene_loss_mask = ((geno_loss_mask.float() @ ptog_map.float()) > 0)
                    
                    gene_raw_mask = geno["raw_mask"].to(device, non_blocking=True)
                    label_loss_mask = gene_loss_mask.unsqueeze(-1) & gene_raw_mask
                elif mod == "pheno":
                    labels = pheno["raw"].to(device, non_blocking=True)
                    labels = labels[:, :, target_idx]

                    pheno_isna_mask = pheno["isna_mask"].to(device, non_blocking=True)
                    pheno_isna_mask = pheno_isna_mask[:, :, target_idx]

                    label_loss_mask = ~pheno_isna_mask  # only individuals with an observed label

                    # offset by the covariate-only model's logit, so the network learns the residual risk
                    covar_logit = t.logit(pheno_covar[:, :, target_idx].float().clamp(1e-7, 1 - 1e-7))
                    fused_logit = covar_logit + pred_logits.unsqueeze(1)  # [B, 1, T]
                else: # img
                    labels = img["raw"].to(device, non_blocking=True)
                    label_loss_mask = img_label_loss_mask

                if mod != "pheno":
                    loss, loss_stats = utils.compute_loss(
                        logits=logits[mod],
                        labels=labels,
                        loss_mask=label_loss_mask,
                        pos_weights=pheno_pos_weights,
                        is_bin=pheno_is_binary,
                        geno_class_weights=geno_cw,
                        mod=mod,
                        p2g_map=ptog_map
                    )
                else:  # class-weighted BCE for the phenotype target
                    n_valid = label_loss_mask.float().sum().clamp_min(1.0)
                    bce_el = F.binary_cross_entropy_with_logits(
                        fused_logit.float(), labels.float(),
                        pos_weight=pheno_pos_weights,
                        reduction="none",
                    )
                    loss = (bce_el * label_loss_mask.float()).sum() / n_valid
                    loss_stats = {}
            
            if is_train:
                if use_amp and scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    t.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.get("grad_clip", 1.0))
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    t.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.get("grad_clip", 1.0))
                    optimizer.step()

            with t.no_grad():
                counts = utils.update_counts(
                    counts=counts,
                    logits=logits[mod] if mod != "pheno" else fused_logit,
                    labels=labels,
                    loss_mask=label_loss_mask,
                    mod=mod,
                    is_bin=pheno_is_binary,
                    approx_rocauc=False,
                )

            if utils.get_rank() == 0 and wandb.run is not None:
                log_dict = {
                    f"{prefix}/total_loss_batch": float(loss.detach().cpu())
                }
                log_dict.update({f"{prefix}/{k}_batch": float(v) for k, v in loss_stats.items()})
                if is_train:
                    for pg in optimizer.param_groups:
                        name = pg.get("name", "group")
                        log_dict[f"{prefix}/lr/{name}"] = float(pg["lr"])
                wandb.log(log_dict)

            loss_sum += float(loss.detach().cpu())
            n_batches += 1

    # DDP reduce
    loss_sum_t = t.tensor(loss_sum, device=device)
    n_batches_t = t.tensor(n_batches, device=device, dtype=t.float32)
    for el in [loss_sum_t, n_batches_t]:
        utils.ddp_all_reduce_sum(el)
    epoch_loss = (loss_sum_t / (n_batches_t + 1e-8)).item()

    metrics = utils.compute_metrics(counts, mods=mod, prefix=prefix, approx_rocauc=False)

    if utils.get_rank() == 0 and wandb.run is not None:
        wandb.log({f"{prefix}/loss_epoch": epoch_loss, **metrics})

    return epoch_loss, metrics

def main(
    exp_id: int,
    mod: Literal["geno", "pheno", "img"],
    pheno_id: Optional[str] = None,
    config_path: str | Path = "pm1/config.yml",
    wandb_project: str = "PM1",
    max_train_batches: Optional[int] = None,
    max_val_batches: Optional[int] = None,
    num_workers: Optional[int] = None,
    epochs: Optional[int] = None,
    monitor: Optional[bool] = None,
    seed: int = 42,
    modality_mask_prob: Optional[float] = None,
    lr: Optional[float] = None,
    batch_size: Optional[int] = None,
    patience: Optional[int] = None,
):
    """Fine-tune a pre-trained PM1 model on one target.

    Args:
        exp_id: pre-training experiment; reads ${OUT_PATH}/exp_<exp_id>/.
        mod: target modality. "pheno" predicts `pheno_id`; "geno"/"img" reconstruct that modality.
        pheno_id: GBE ID of the target phenotype (mod="pheno").
        config_path: config with the `fine_tune` block.
        modality_mask_prob: per-individual probability of hiding each input modality during
            training (overrides `fine_tune.modality_mask_prob`).
        lr: AdamW learning rate for backbone and head (overrides `fine_tune.lr`).
        batch_size: overrides `fine_tune.batch_size`.
        patience: early-stopping patience in epochs (overrides `fine_tune.patience`).
        epochs: overrides `fine_tune.epochs`.
        seed: random seed.
    """
    utils.set_seed(seed)

    if mod not in ("geno", "pheno", "img"):
        raise ValueError(f"mod must be one of 'geno', 'pheno', 'img'; got {mod!r}")

    ft_id = mod + f'_{pheno_id}' if pheno_id is not None else ''

    # ========================= SETUP =========================#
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

    log.info(f"Fine-tuning PM1 on {ft_id}...")

    out_root = os.environ.get("OUT_PATH", "./out")
    exp_path = Path(out_root) / f"exp_{exp_id}"
    exp_config_path = exp_path / "config.yaml"
    ckpt_path = exp_path / "checkpoints" / "best_model_pretraining.pt"

    if not exp_path.exists():
        raise RuntimeError(f"Experiment folder not found: {exp_path}")

    if is_main_process:
        log.info(f"[i] Loading pre-training config from: {exp_config_path}")
        log.info(f"[i] Loading fine-tuning config from: {config_path}")
    with open(exp_config_path, "r") as f:
        cfg = yaml.safe_load(f)
    with open(config_path, "r") as f:
        ft_cfg = yaml.safe_load(f).get("fine_tune", {})
        print(f"Got ft_cfg: {ft_cfg}")

    train_cfg = cfg["training"]
    train_cfg["mask_mode"] = "per_modality"  # hide each modality as a whole, one draw per individual
    pm1_hyperparams = cfg["pm1"]

    # epochs: CLI > fine_tune config > training config
    if epochs is not None:
        train_cfg["epochs"] = int(epochs)
    elif ft_cfg.get("epochs") is not None:
        train_cfg["epochs"] = int(ft_cfg["epochs"])

    train_cfg["early_stopping_patience"] = int(patience if patience is not None else ft_cfg.get("patience", 6))
    batch_size = int(batch_size if batch_size is not None else ft_cfg.get("batch_size", 256))
    lr = float(lr if lr is not None else ft_cfg.get("lr", 5e-5))
    modality_mask_prob = float(
        modality_mask_prob if modality_mask_prob is not None else ft_cfg.get("modality_mask_prob", 0.5)
    )
    if not 0.0 <= modality_mask_prob < 1.0:
        raise ValueError(f"modality_mask_prob must be in [0, 1), got {modality_mask_prob}")
    for m in ("geno", "pheno", "img"):
        cfg[m]["mask_prob"] = modality_mask_prob

    if monitor is not None:
        if not isinstance(monitor, bool):
            raise ValueError(
                f"monitor must be a boolean when provided, got {monitor!r}. "
                "Use Fire-native forms like --monitor, --monitor=True, or --monitor=False."
            )
        train_cfg["monitor"] = monitor

    resolved_ft_cfg = {
        "lr": lr,
        "weight_decay": train_cfg["optimizer"]["weight_decay"],
        "modality_mask_prob": modality_mask_prob,
        "epochs": train_cfg["epochs"],
        "batch_size": batch_size,
        "patience": train_cfg["early_stopping_patience"],
    }

    _ft_hash = hashlib.md5(json.dumps(resolved_ft_cfg, sort_keys=True).encode()).hexdigest()[:8]
    ft_id = ft_id + f"_{_ft_hash}"

    if is_main_process:
        ft_config_path = exp_path / f"config_ft_{ft_id}.yaml"
        with open(ft_config_path, "w") as f:
            yaml.dump({"fine_tune": resolved_ft_cfg}, f, default_flow_style=False, sort_keys=True)
        log.info(f"[✓] Saved fine-tuning config to {ft_config_path}.")

    loader_num_workers = int(train_cfg.get("loader_num_workers", 4))
    if num_workers is not None:
        loader_num_workers = int(num_workers)
    persistent_workers = loader_num_workers > 0
    loader_start_method = mp.get_start_method(allow_none=True) or "fork"
    delay_cuda_seed = (
        device.type == "cuda"
        and loader_num_workers > 0
        and loader_start_method == "fork"
    )
    if delay_cuda_seed and is_main_process:
        log.warning(
            "[!] Using forked DataLoader workers with CUDA; "
            "delaying CUDA seeding until after worker startup to avoid segfaults."
        )
    utils.set_seed(seed, seed_cuda=not delay_cuda_seed)

    if is_main_process:
        log.info("[✓] Config ready.")

    use_amp = (device.type == "cuda") and train_cfg["use_amp"]
    scaler = None
    if use_amp:
        scaler = t.amp.GradScaler()
        if is_main_process:
            log.info(f"[✓] AMP enabled: {use_amp}")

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
        emb_load_mode=cfg["pheno"]["emb_load_mode"],
        raw_load_mode=cfg["pheno"]["raw_load_mode"],
        mask_mode=train_cfg["mask_mode"],
        target_id=pheno_id
    )
    img_cfg = ModalityConfig(
        id=cfg["img"]["id"],
        seq_ids=cfg["img"].get("seq_ids"),
        raw_seq_ids=cfg["img"].get("raw_seq_ids"),
        token_pool_grid=cfg["img"].get("token_pool_grid"),
        raw_data_path=cfg["img"].get("raw_data_path", os.environ["IMG_DATA_PATH"]),
        emb_data_path=cfg["img"].get("emb_data_path", os.environ["IMG_EMBEDDINGS_PATH"]),
        d_mod=cfg["img"]["d_mod"],
        d_emb=cfg["img"]["d_emb"],
        mask_prob=cfg["img"]["mask_prob"],
        imputation_val=cfg["img"]["imputation_val"],
        raw_dtype=cfg["img"]["raw_dtype"],
        emb_dtype=cfg["img"]["emb_dtype"],
        emb_load_mode=cfg["img"]["emb_load_mode"],
        raw_load_mode=cfg["img"]["raw_load_mode"],
        mask_mode=train_cfg["mask_mode"]
    )

    if is_main_process:
        ini = time.perf_counter()
    store = FusionStore(
        sample_ids_path=os.environ["SAMPLE_IDS_PATH"],
        geno_cfg=geno_cfg,
        pheno_cfg=pheno_cfg,
        img_cfg=img_cfg,
        splits=["train", "val"],
        skip_raw_mods=[m for m in ["geno", "pheno", "img"] if m != mod],
        ukb_only=train_cfg.get("ukb_only", False),
    )

    train_dataset = store.get_split(
        split="train", 
        standardize=train_cfg.get("standardize_embeddings", True)
    )
    val_dataset = store.get_split(split="val")

    if train_cfg.get("standardize_embeddings", True):
        train_standard_stats = train_dataset.get_standard_stats()
        if is_main_process:
            stats_path = Path(exp_path) / f"standard_stats_ft_{ft_id}"
            utils.save_standard_stats(train_standard_stats, stats_path)
            log.info(f"[✓] Saved standardization stats to {stats_path}.")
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
        batch_size=batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=loader_num_workers,
        pin_memory=True, 
        persistent_workers=persistent_workers, 
        prefetch_factor=2 if loader_num_workers > 0 else None,
        collate_fn=FusionCollator(store)
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        sampler=val_sampler,
        shuffle=False,
        num_workers=loader_num_workers,
        pin_memory=True, 
        persistent_workers=persistent_workers,   
        prefetch_factor=2 if loader_num_workers > 0 else None, 
        collate_fn=FusionCollator(store)   
    )
        
    if is_main_process:
        log.info("[✓] Data loaders ready.")

    workers_prestarted = utils.maybe_prestart_fork_workers(train_loader, val_loader, device, is_main_process, log)
    if delay_cuda_seed and workers_prestarted:
        if is_main_process:
            log.info("[i] Reseeding CUDA after forked DataLoader workers are running.")
        utils.set_seed(seed, seed_cuda=True)

    # Upsampling
    pheno_is_binary, pheno_pos_weights, _, target_idx = utils.load_pheno_meta_data(os.environ["PHENO_DATA_PATH"], device, target_ids=pheno_id)
    pheno_pos_weights = utils.scale_posw(w=pheno_pos_weights, wtop=train_cfg["max_pheno_weight"])
    if not train_cfg["balance_pheno"]:
        pheno_pos_weights = None

    pheno_categories = utils.build_pheno_categories(
        meta_path=os.environ["PHENO_DATA_PATH"],
        category_mapping_path=os.environ["PHENO_CATEGORY_MAPPING_PATH"],
    )

    pheno_cat_idx = None
    if mod == "pheno" and target_idx is not None:
        target_raw_idx = int(target_idx.item())
        for i, cat in enumerate(pheno_categories):
            if target_raw_idx in cat["source_indices"]:
                pheno_cat_idx = i
                break
        if pheno_cat_idx is None:
            raise RuntimeError(f"Could not find phenotype category for pheno_id={pheno_id}")
        if is_main_process:
            log.info(f"[i] Using category token #{pheno_cat_idx} ({pheno_categories[pheno_cat_idx]['slug']!r}) for pheno fine-tuning.")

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
        pred_cls=(mod == "pheno"),
        emb_standard_stats=train_standard_stats
    )
    model = PM1(cfg=pm1_cfg, decoders_to_freeze=[cfg.id for cfg in mod_cfgs if cfg.id != mod])
    model.to(device)
    model.apply(model_utils.weight_init)

    if not Path(ckpt_path).exists():
        raise RuntimeError(f"Checkpoint not found: {ckpt_path}")
    if is_main_process:
        log.info(f"[i] Loading pre-trained model from checkpoint: {ckpt_path}")
    
    state = t.load(ckpt_path, map_location="cpu")
    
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
        log.warning(f"[PM1 fine-tuning] Missing keys: {missing[:50]}{'...' if len(missing)>50 else ''}")
    if is_main_process and unexpected:
        log.warning(f"[PM1 fine-tuning] Unexpected keys: {unexpected[:50]}{'...' if len(unexpected)>50 else ''}")

    # copy model to devices if using ddp
    if utils.is_dist():
        model = t.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[device.index],
            output_device=device.index,
            find_unused_parameters=True
        )

    model = t.compile(model, options={"triton.cudagraphs": False})

    if is_main_process:
        log.info("[✓] Model ready.")

    # ======================== INIT OPTIMIZER ======================== #
    opt_cfg = train_cfg["optimizer"]
    unwrapped = getattr(model, '_orig_mod', model)  # strip torch.compile wrapper
    base_model = unwrapped.module if isinstance(unwrapped, t.nn.parallel.DistributedDataParallel) else unwrapped
    param_list = [
        {"name": "fusion", "params": base_model.fusion_model.parameters(), "lr": lr},
    ]
    if mod == "geno":
        param_list.append({"name": "geno_decoder", "params": base_model.decoders["geno"].parameters(), "lr": lr})
    elif mod == "pheno":
        param_list.append({"name": "pred_head", "params": base_model.head.parameters(), "lr": lr})
    else: # img
        param_list.append({"name": "img_decoder", "params": base_model.decoders["img"].parameters(), "lr": lr})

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
            cosine_epochs = total_epochs - warmup_epochs
            assert cosine_epochs > 0, "cosine scheduler: warmup_epochs must be < total epochs"

            if warmup_epochs > 0:
                warmup_scheduler = t.optim.lr_scheduler.LinearLR(
                    optimizer,
                    start_factor=train_cfg["scheduler"].get("warmup_start_factor", 0.1),
                    end_factor=1.0,
                    total_iters=warmup_epochs,
                )
                cosine_scheduler = t.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer,
                    T_max=cosine_epochs, # how many epochs to decay over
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

        running_under_sweep = "WANDB_SWEEP_ID" in os.environ
        if running_under_sweep:
            log.info("[i] Running under W&B sweep agent; using sweep-assigned run ID.")
            wandb_init_kwargs: dict = {}
        else:
            wandb_id_file = os.path.join(exp_path, f"wandb_run_id_ft_{ft_id}.txt")
            wandb_run_id = wandb.util.generate_id()
            with open(wandb_id_file, "w") as f:
                f.write(wandb_run_id)
            log.info(f"[✓] Starting W&B run id {wandb_run_id}")
            wandb_init_kwargs = {"id": wandb_run_id}

        wandb.init(
            project=wandb_project,
            dir=exp_path,
            config=cfg,
            name=f"Experiment #{exp_id} (Fine-tuning): {ft_id}",
            **wandb_init_kwargs,
        )
        wandb.define_metric("val/pheno/bin_rocauc_masked", summary="max")
        log.info("[✓] Wandb set.")

    #======================== TRAINING ========================#
    patience = train_cfg.get("early_stopping_patience")
    min_delta = train_cfg.get("early_stopping_min_delta")
    val_scheduler = train_cfg.get("val_scheduler", 1)

    def run_validation(e: int) -> float:
        """Run validation with all modalities visible.

        Returns:
            val ROC-AUC for mod="pheno" (early-stopping metric, higher is better),
            val loss otherwise (lower is better).
        """
        cpu_rng = t.get_rng_state()
        cuda_rng = t.cuda.get_rng_state_all() if t.cuda.is_available() else None
        t.manual_seed(seed)
        if t.cuda.is_available():
            t.cuda.manual_seed(seed)
        try:
            val_loss, val_metrics = run_epoch(
                model=model,
                mod=mod,
                target_idx=target_idx,
                loader=val_loader,
                device=device,
                train_cfg=train_cfg,
                e=e,
                mod_cfgs=mod_cfgs,
                is_train=False,
                pheno_pos_weights=pheno_pos_weights,
                pheno_is_binary=pheno_is_binary,
                max_batches=max_val_batches,
                pheno_cat_idx=pheno_cat_idx,
            )
        finally:
            t.set_rng_state(cpu_rng)
            if cuda_rng is not None:
                t.cuda.set_rng_state_all(cuda_rng)
        if mod == "pheno":
            return val_metrics.get("val/pheno/bin_rocauc_masked", 0.0)
        return val_loss

    def step_scheduler(val_loss: Optional[float] = None) -> None:
        if lr_scheduler is None:
            return
        if isinstance(lr_scheduler, t.optim.lr_scheduler.ReduceLROnPlateau):
            if val_loss is not None:
                lr_scheduler.step(val_loss)
        else:
            lr_scheduler.step()

    def save_best(e: int, best_val: float) -> None:
        if not is_main_process:
            return
        checkpoint_dir = exp_path / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        best_model_path = checkpoint_dir / f"best_model_ft_{ft_id}.pt"
        m = getattr(model, '_orig_mod', model)  # unwrap torch.compile
        if isinstance(m, t.nn.parallel.DistributedDataParallel):
            m = m.module
        t.save(m.state_dict(), best_model_path)
        metric_name = "val rocauc (all modalities visible)" if mod == "pheno" else "val loss"
        log.info(f"[✓] New best {metric_name} {best_val:.6f} at epoch {e}. Saved → {best_model_path}")

    if is_main_process:
        log.info("Starting training...")

    # Pheno: early stop on full val rocauc (higher = better); others: val loss (lower = better)
    best_val = float("-inf") if mod == "pheno" else float("inf")
    bad_epochs = 0
    for e in range(train_cfg["epochs"]):
        if hasattr(train_sampler, "set_epoch"):
            train_sampler.set_epoch(e)

        run_epoch(
            model=model,
            mod=mod,
            target_idx=target_idx,
            loader=train_loader,
            device=device,
            train_cfg=train_cfg,
            e=e,
            mod_cfgs=mod_cfgs,
            is_train=True,
            optimizer=optimizer,
            scaler=scaler if use_amp else None,
            pheno_pos_weights=pheno_pos_weights,
            pheno_is_binary=pheno_is_binary,
            max_batches=max_train_batches,
            pheno_cat_idx=pheno_cat_idx,
        )

        do_val = (val_loader is not None) and (e % val_scheduler == 0)
        if do_val:
            val_metric = run_validation(e)
            step_scheduler(val_metric if mod != "pheno" else None)

            if mod == "pheno":
                improved = val_metric > best_val
            else:
                improved = val_metric < (1 - (min_delta or 0.0)) * best_val
            if improved:
                best_val = val_metric
                bad_epochs = 0
                save_best(e, best_val)
            else:
                bad_epochs += 1

            stop_flag = t.tensor(int(bad_epochs >= patience), device=device)
            utils.ddp_all_reduce_sum(stop_flag)
            if stop_flag.item() > 0:
                if is_main_process:
                    log.info(f"[✓] Early stopping triggered at epoch {e}.")
                break
        else:
            step_scheduler()

    if utils.is_dist():
        dist.barrier()
        dist.destroy_process_group()

    if train_cfg["monitor"] and is_main_process:
        wandb.finish()
        log.info("[✓] Finished training.")

if __name__ == "__main__": 
    Fire(main)
