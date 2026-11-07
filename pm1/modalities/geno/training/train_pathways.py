"""Train the PM1 genotype encoder: a pathway autoencoder (SNP -> gene -> pathway -> gene -> SNP).

Writes ``<ckpt_base_dir>/exp<exp_id>/{best_ckpt.pt, config.yaml, fusion_config.yaml}``; per-pathway
embeddings are then extracted with ``pm1.modalities.geno.training.get_embeddings``.

Paper run (exp202; 2 GPUs via torchrun):
    OMP_NUM_THREADS=8 uv run torchrun --nproc_per_node=2 --master_port=29500 \
        -m pm1.modalities.geno.training.train_pathways \
        --exp_id 202 --model_type ae --pheno_aux True \
        --pway_path /path/to/all_significant_pathways.tsv \
        --gene_data_path /path/to/raw_gene_data.pkl \
        --ckpt_base_dir /path/to/geno_ckpts

Single GPU / CPU: replace ``torchrun --nproc_per_node=2 --master_port=29500`` with ``python``.
Add ``--use_wandb True`` (requires ``wandb``) to log metrics to Weights & Biases.

Env vars (read via python-dotenv): SAMPLE_IDS_PATH, GENO_DATA_PATH (gene_meta_data.pkl from
``pm1.modalities.geno.data.save_raw_pways``), PHENO_DATA_PATH, IMG_DATA_PATH. The phenotype and image
meta files are needed by the shared FusionStore (phenotype labels/covariate predictions feed the
auxiliary phenotype heads; image data is only used for sample bookkeeping and never loaded).
"""
import contextlib
import logging
import os
import pickle
from pathlib import Path
from typing import Dict, List, Literal, Optional

import numpy as np
import torch as t
import torch.distributed as dist
import torch.nn.functional as F
import yaml
from dotenv import load_dotenv
from fire import Fire
from jaxtyping import Float, Int
from sklearn.metrics import roc_auc_score
from torch import autocast
from torch.amp import GradScaler
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, WeightedRandomSampler
from tqdm import tqdm

from .... import utils as fusion_utils
from ....fusion_model.data.fusion_collator import FusionCollator
from ....fusion_model.data.fusion_dataset import FusionStore, ModalityConfig
from ..data import PwayDataset
from ..model import PwayAE, PwayAEConfig

load_dotenv()
logging.basicConfig(level=logging.INFO)


class _NoWandb:
    """No-op stand-in used when --use_wandb is False (wandb is an optional dependency)."""
    def init(self, *args, **kwargs):
        pass

    def log(self, *args, **kwargs):
        pass

    def finish(self, *args, **kwargs):
        pass


wandb = _NoWandb()



def get_beta_kl(epoch: int, beta_max: float, warmup_epochs: int, ramp_epochs: int) -> float:
    """
    epoch_f: float epoch counter (e.g., epoch + batch_idx/num_batches)
    """
    epoch = float(epoch) + 1.0

    if epoch <= warmup_epochs:
        return 0.0
    if ramp_epochs <= 0:
        return beta_max

    t = (epoch - warmup_epochs) / ramp_epochs
    t = max(0.0, min(1.0, t))
    return beta_max * t

def get_lambda(epoch: int, beta_max: float, warmup_epochs: int, ramp_epochs: int) -> float:
    """
    epoch_f: float epoch counter (e.g., epoch + batch_idx/num_batches)
    """
    epoch = float(epoch) + 1.0

    if epoch <= warmup_epochs:
        return 0.0
    if ramp_epochs <= 0:
        return beta_max

    t = (epoch - warmup_epochs) / ramp_epochs
    t = max(0.0, min(1.0, t))
    return beta_max * t


def per_pathway_metrics(
    x: Int[t.Tensor, "b g seq"],
    preds: Int[t.Tensor, "b g seq"],
    mask: Int[t.Tensor, "b g seq"], # (1=valid)
    p2g_map: Float[t.Tensor, "p g"],
    class_weights: t.Tensor,
    eps: float = 1e-4
):
    x = x.long()
    preds = preds.long()
    m = mask.bool()

    b, g, d = x.shape
    x_flat = x.view(b, g * d)
    p_flat = preds.view(b, g * d)
    m_flat = m.view(b, g * d)

    p2gd = p2g_map.repeat_interleave(d, dim=1) # p g*d

    totals = []
    corrects = []
    for c in range(3):
        is_c = (x_flat == c) & m_flat
        is_correct_c = is_c & (p_flat == c)

        tot_p = (is_c.float() @ p2gd.T).sum(0)         # p
        cor_p = (is_correct_c.float() @ p2gd.T).sum(0) # p

        totals.append(tot_p)
        corrects.append(cor_p)

    totals = t.stack(totals, dim=1)    # p 3
    corrects = t.stack(corrects, dim=1) # p 3

    recall = corrects / (totals + eps)  # p 3  

    acc_p = recall.mean(dim=1) 

    w = class_weights.view(1, 3)  # 1 3
    weighted_acc_p = (recall * w).sum(dim=1) / (w.sum() + eps)  # p

    valid_sites_p = totals.sum(dim=1)  # p

    acc_mean = (acc_p * valid_sites_p).sum() / (valid_sites_p.sum() + eps)
    weighted_acc_mean = (weighted_acc_p * valid_sites_p).sum() / (valid_sites_p.sum() + eps)            

    return {
        "acc": acc_mean, 
        "weighted_acc": weighted_acc_mean
    }

def compute_confusion_matrix(
    labels: t.Tensor,
    preds: t.Tensor,
    mask: Optional[t.Tensor] = None
) -> t.Tensor:
    """
    Compute confusion matrix for genotype predictions.
    
    Args:
        labels: Ground truth labels (b, g, d_g) with values in {0, 1, 2}
        preds: Predictions (b, g, d_g), will be rounded and clamped to {0, 1, 2}
        mask: Optional mask (b, g, d_g) indicating valid positions
    
    Returns:
        Confusion matrix of shape (n_classes, n_classes)
    """
    labels = labels.long()
    preds  = preds.long()

    if mask is not None:
        mask = mask.bool()
        labels = labels[mask]
        preds  = preds[mask]
    else:
        labels = labels.flatten()
        preds  = preds.flatten()

    conf_idxs = labels * 3 + preds
    cm_flat = t.bincount(conf_idxs, minlength=3**2)
    
    return cm_flat.view(3, 3)


def compute_accuracy_from_cm(
    cm: t.Tensor,
    class_weights: Optional[t.Tensor] = None
) -> Dict[str, t.Tensor]:
    """
    Compute accuracy metrics from confusion matrix.
    
    Args:
        cm: Confusion matrix of shape (n_classes, n_classes)
        class_weights: Optional weights for each class
    
    Returns:
        Dictionary with accuracy metrics
    """
    # Per-class accuracy (recall)
    class_totals = cm.sum(dim=1)
    acc_per_class = cm.diag() / (class_totals + 1e-8)
    
    # Overall accuracy (macro average)
    acc = acc_per_class.mean()
    
    # Weighted accuracy (by inverse class frequency)
    if class_weights is not None:
        class_weights = class_weights.to(cm.device)
        weighted_acc = (class_weights * acc_per_class).sum() / class_weights.sum()
    else:
        # Weight by inverse of observed class frequency
        inv_freq = 1.0 / (class_totals + 1e-8)
        weighted_acc = (inv_freq * acc_per_class).sum() / inv_freq.sum()
    
    return {
        "acc": acc,
        "weighted_acc": weighted_acc,
        "acc_per_class": acc_per_class,
    }


def compute_kl_loss(
    mu: Float[t.Tensor, "b p d_zp"], 
    logsigma: Float[t.Tensor, "b p d_zp"],
    p2g_map: Float[t.Tensor, "p g"],
    eps: float = 1e-8
) -> t.Tensor:
    """
    KL divergence from N(mu, sigma^2) to N(0, 1).
    KL = -0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
       = -0.5 * sum(1 + 2*logsigma - mu^2 - exp(2*logsigma))
    """
    mu = mu.float()
    logsigma = logsigma.float()

    kl = -0.5 * (1 + 2 * logsigma - mu.pow(2) - (2 * logsigma).exp()) # b g d_seq

    #snp_per_g = g_mask.float().sum(-1)
    #p_den = snp_per_g.sqrt() @ p2g_map.T

    #kl = kl.sum(-1) / p_den.clamp(min=eps)

    #kl = kl.mean(-1) / p2g_map.sum(1) # b p
    
    return kl.sum(dim=(-1, -2)).mean() 


def compute_pheno_aux_loss(
    plogits: Float[t.Tensor, "b n_pheno"],
    pheno_labels: Float[t.Tensor, "b n_pheno"],
    pheno_covar: Float[t.Tensor, "b n_pheno"],
    isna: Int[t.Tensor, "b n_pheno"],
    pos_weights: Float[t.Tensor, "n_pheno"],
    loss_mode: str = "covar-aware",
    pheno_resid: Optional[t.Tensor] = None,
) -> t.Tensor:
    """
    Auxiliary phenotype loss.

    loss_mode="covar-aware" (default): BCE on binary labels using logit-space fusion.
        logit_hat = logit(p_covar) + r_hat; gradient is p_hat - y with no saturation.
    loss_mode="resid": MSE between plogits and covariate-residualized labels.
        Requires pheno_resid to be provided.
    """
    valid = ~isna.bool()
    total_n = valid.sum().float().clamp_min(1.0)

    if loss_mode == "resid":
        if pheno_resid is None:
            raise ValueError("loss_mode='resid' requires pheno_resid to be provided")
        mse_el = (plogits - pheno_resid.float()).square()
        return mse_el[valid].sum() / total_n

    # covar-aware: logit-space BCE
    covar_logit = t.logit(pheno_covar.clamp(1e-7, 1 - 1e-7))  # B n_pheno
    logit_hat = covar_logit + plogits                           # B n_pheno
    bce_el = F.binary_cross_entropy_with_logits(
        logit_hat, pheno_labels.float(), pos_weight=pos_weights, reduction="none"
    )
    return bce_el[valid].sum() / total_n


def compute_recon_loss(
    x: Int[t.Tensor, "b g d_seq"],
    probs: Float[t.Tensor, "b g d_seq 3"],
    g_mask: Int[t.Tensor, "b g d_seq"],
    p2g_map: Float[t.Tensor, "p g"],
    class_weights: Float[t.Tensor, "3"],
    eps: float = 1e-8
) -> t.Tensor:
    x = x.long()
    if probs.shape[-1] != class_weights.numel():
        raise ValueError(
            f"Reconstruction probabilities have {probs.shape[-1]} classes, "
            f"but class_weights has {class_weights.numel()} entries."
        )

    log_probs = probs.log()
    m = g_mask.bool()
    x_safe = t.where(m, x, t.zeros_like(x)).clamp(0, 2)   # avoid gather with -1
    logp_y = log_probs.gather(dim=-1, index=x_safe.unsqueeze(-1)).squeeze(-1)  # b g d
    nll = -logp_y
    nll = t.where(m, nll, t.zeros_like(nll))

    w_nll = nll * class_weights[x_safe]

    g_mask = g_mask.float()
    snp_per_g = g_mask.sum(-1).clamp(min=1.0)  # b g

    g_loss = w_nll.sum(-1) / snp_per_g  # mean weighted NLL per gene: b g

    genes_per_p = p2g_map.sum(1).clamp(min=1.0)  # p
    p_loss = (g_loss @ p2g_map.T) / genes_per_p  # mean over genes per pathway: b p

    return p_loss.mean()


def compute_loss(
    x: t.Tensor,
    ord_logits: t.Tensor,
    mask: t.Tensor,
    stats: Dict[str, t.Tensor],
    is_vae: bool,
    beta_kl: float,
    p2g_map: Int[t.Tensor, "p g"],
    ord_class_weights: t.Tensor,
    pheno_aux: bool,
    plogits: t.Tensor,
    pheno_labels: t.Tensor,
    pheno_covar: t.Tensor,
    pheno_lambda: float,
    pheno_target_idxs: t.Tensor,
    pheno_isna: t.Tensor,
    pos_weights: t.Tensor,
    loss_type: str = "ordinal",
    pheno_aux_loss_type: str = "covar-aware",
    pheno_resid: Optional[t.Tensor] = None,
) -> Dict[str, t.Tensor]:
    """
    Compute full VAE loss: reconstruction + KL divergence + optional pheno aux.

    Args:
        pheno_labels: original binary labels (B, P) — BCE targets
        pheno_covar: covariate predictions in prob space (B, P)
        pos_weights: class-balance weights for BCE (n_pheno,)
        pheno_lambda: weight for the auxiliary phenotype loss
        loss_type: "ordinal" uses cumulative-link probs; "ce" uses softmax
    """
    if loss_type == "ordinal":
        probs = PwayAE.get_probs(ord_logits)
    else:
        probs = F.softmax(ord_logits, dim=-1)
    recon_loss = compute_recon_loss(
        x,
        probs,
        mask,
        p2g_map,
        ord_class_weights,
    )
    loss = recon_loss

    if is_vae:
        kl_loss = compute_kl_loss(stats["mu_p"], stats["logsigma_p"], p2g_map)
        loss += beta_kl * kl_loss
    else:
        kl_loss = t.tensor(0.0, device=x.device)

    # Phenotype auxiliary loss: BCE on fused (residual + covar) probability
    pheno_labels_sel = pheno_labels[:, pheno_target_idxs]
    pheno_covar_sel = pheno_covar[:, pheno_target_idxs]
    pheno_isna_sel = pheno_isna[:, pheno_target_idxs]
    pheno_resid_sel = pheno_resid[:, pheno_target_idxs] if pheno_resid is not None else None
    pheno_loss = compute_pheno_aux_loss(
        plogits,
        pheno_labels_sel,
        pheno_covar_sel,
        isna=pheno_isna_sel,
        pos_weights=pos_weights,
        loss_mode=pheno_aux_loss_type,
        pheno_resid=pheno_resid_sel,
    )

    if pheno_aux:
        loss += pheno_lambda * pheno_loss

    return {
        "loss": loss,
        "recon_loss": recon_loss,
        "kl_loss": kl_loss,
        "pheno_loss": pheno_loss,
    }


def run_epoch(
    model: t.nn.Module,
    dl: DataLoader,
    pos: t.Tensor,
    device: t.device,
    is_train: bool,
    epoch: int,
    cfg: Dict,
    class_weights: t.Tensor,
    eval_class_weights: t.Tensor,
    p2g_map: Int[t.Tensor, "p g"],
    pheno_aux: bool,
    pheno_target_idxs: t.Tensor,
    pway2pheno_map: t.Tensor,
    pheno_ids: List[str],
    pos_weights: t.Tensor,
    is_vae: bool = False,
    rank: int = 0,
    world_size: int = 1,
    optimizer: Optional[t.optim.Optimizer] = None,
    scaler: Optional[GradScaler] = None,
    global_step: int = 0,
    loss_type: str = "ordinal",
    pheno_aux_loss_type: str = "covar-aware",
) -> tuple[float, int]:
    """
    Run one epoch of training or validation.
    
    Args:
        cfg: training config dict from yaml
        class_weights: weights for each allele dosage class (0, 1, 2)
        pheno_lambda: weight for auxiliary phenotype MSE loss
    
    Returns:
        tuple of (average loss, updated global step)
    """
    if is_train:
        model.train()
        assert optimizer is not None, "optimizer required for training"
        assert scaler is not None, "scaler required for training"
    else:
        model.eval()

    is_main = (rank == 0)
    prefix = "train" if is_train else "val"
    it = tqdm(dl, desc=f"{prefix.capitalize()} epoch {epoch}") if is_main else dl

    grad_context = contextlib.nullcontext() if is_train else t.no_grad()

    total_loss = 0.0
    total_recon = 0.0
    total_kl = 0.0
    total_pheno = 0.0
    num_batches = 0

    # Accumulated confusion matrix for epoch-level accuracy
    epoch_cm = t.zeros((3, 3), device=device)

    beta_cfg = cfg["beta_scheduler"]
    beta_kl = get_beta_kl(epoch, beta_cfg["max"], beta_cfg["warmup_epochs"], beta_cfg["ramp_epochs"])

    lambda_cfg = cfg["lambda_scheduler"]
    pheno_lambda = get_lambda(epoch, lambda_cfg["max"], lambda_cfg["warmup_epochs"], lambda_cfg["ramp_epochs"])

    max_norm = cfg.get("max_norm", 1.0)
    metric_every = cfg.get("metric_every", 150)
    use_mixed_precision = cfg.get("mixed_precision", True)
    mp_dtype = t.float16 if use_mixed_precision else t.float32

    # CPU accumulators for exact per-epoch ROCAUC (no GPU memory used)
    cpu_scores: List[t.Tensor] = []       # raw residual logits, shape B×T each
    cpu_fused: List[t.Tensor] = []        # fused probabilities,  shape B×T each
    cpu_labels: List[t.Tensor] = []       # binary labels,        shape B×T each
    cpu_isna: List[t.Tensor] = []         # NA mask,              shape B×T each

    with grad_context:
        for batch_idx, batch in enumerate(it):
            # FusionCollator batch: {"geno": {...}, "pheno": {...}, "img": {...}}
            geno = batch["geno"]
            x = geno["raw"].to(device, non_blocking=True)
            mask = geno["raw_mask"].to(device, non_blocking=True)

            pheno = batch["pheno"]
            pheno_raw = pheno["raw"].to(device, non_blocking=True).squeeze(1)      # B d_pheno  (original 0/1)
            pheno_covar = pheno["covar"].to(device, non_blocking=True).squeeze(1)  # B d_pheno  (covariate prob preds)
            pheno_isna = pheno["isna_mask"].to(device, non_blocking=True).squeeze(1)  # B d_pheno
            pheno_resid = pheno["resid"].to(device, non_blocking=True).squeeze(1) if "resid" in pheno else None  # B d_pheno

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            # Forward pass with mixed precision
            with autocast(device_type=device.type, dtype=mp_dtype):
                preds, ord_logits, plogits, stats = model(x, pos, mask, pway2pheno_map=pway2pheno_map, detach_phead=(pheno_lambda == 0.0))

            ord_logits = ord_logits.float()
            plogits = plogits.float()
            stats = {k: v.float() for k, v in stats.items()}

            # Fuse residual predictions with covariate in logit space
            covar_sel = pheno_covar[:, pheno_target_idxs]                                      # B T
            covar_logit = t.logit(covar_sel.clamp(1e-7, 1 - 1e-7))                            # B T
            pheno_probs = t.sigmoid(covar_logit + plogits)                                     # B T (uses real covar for AUC tracking)

            # Covariate dropout: zero out covar signal for a random fraction of samples,
            # forcing the genetic head to predict without covariate support.
            covar_drop_p = cfg.get("covar_drop_p", 0.0)
            if is_train and covar_drop_p > 0.0:
                drop_mask = t.rand(pheno_covar.shape[0], 1, device=device) < covar_drop_p
                covar_for_loss = t.where(drop_mask, t.full_like(pheno_covar, 0.5), pheno_covar)
            else:
                covar_for_loss = pheno_covar

            losses = compute_loss(
                x,
                ord_logits,
                mask,
                stats,
                is_vae,
                beta_kl,
                p2g_map,
                class_weights,
                pheno_aux=pheno_aux,
                plogits=plogits,
                pheno_labels=pheno_raw,
                pheno_covar=covar_for_loss,
                pheno_lambda=pheno_lambda,
                pheno_target_idxs=pheno_target_idxs,
                pheno_isna=pheno_isna,
                pos_weights=pos_weights,
                loss_type=loss_type,
                pheno_aux_loss_type=pheno_aux_loss_type,
                pheno_resid=pheno_resid,
            )
            loss = losses["loss"]

            log_dict = {}
            if is_train:
                # Backward pass with gradient scaling
                scaler.scale(loss).backward()
                
                # Gradient clipping
                scaler.unscale_(optimizer)
                grad_norm = t.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm)
                
                # Optimizer step
                scaler.step(optimizer)
                scaler.update()

                global_step += x.shape[0]

                if is_main and not isinstance(wandb, _NoWandb):  # debug-only grad logging
                    for n, p in model.named_parameters():
                        if "pheads" in n and p.grad is not None:
                            wandb.log({"debug/phead_grad_norm": p.grad.norm().item()}, step=global_step)

                # Log training metrics
                if is_main:
                    log_dict.update({
                        "train/loss": loss.item(),
                        "train/recon_loss": losses["recon_loss"].item(),
                        "train/kl_loss": losses["kl_loss"].item(),
                        "train/pheno_loss": losses["pheno_loss"].item(),
                        "train/grad_norm": grad_norm.item(),
                        "global_step": global_step
                    })
                
            # Accumulate metrics
            total_loss += loss.item()
            total_recon += losses["recon_loss"].item()
            total_kl += losses["kl_loss"].item()
            total_pheno += losses["pheno_loss"].item()
            num_batches += 1

            # Accumulate scores/labels on CPU for exact epoch-end ROCAUC
            with t.no_grad():
                cpu_scores.append(plogits.detach().cpu())
                cpu_fused.append(pheno_probs.detach().cpu())
                cpu_labels.append(pheno_raw[:, pheno_target_idxs].detach().cpu())
                cpu_isna.append(pheno_isna[:, pheno_target_idxs].detach().cpu())

            if (batch_idx % metric_every == 0) or (not is_train):
                with t.no_grad():
                    # per snp stats
                    batch_cm = fusion_utils.compute_confusion_matrix(x[mask].long(), preds[mask].long())
                    epoch_cm += batch_cm

                    # per pway stats
                    batch_pway_metrics = per_pathway_metrics(x, preds, mask, p2g_map, eval_class_weights)

                batch_metrics = compute_accuracy_from_cm(batch_cm, eval_class_weights)
                
                log_dict[f"{prefix}/pway_acc"] = batch_pway_metrics["acc"].item()
                log_dict[f"{prefix}/pway_weighted_acc"] = batch_pway_metrics["weighted_acc"].item()
                log_dict[f"{prefix}/acc"] = batch_metrics["acc"].item()
                log_dict[f"{prefix}/weighted_acc"] = batch_metrics["weighted_acc"].item()

            if is_main:
                wandb.log(log_dict, step=global_step)

                # Update progress bar
                postfix = {
                    "loss": f"{loss.item():.4f}",
                    "recon": f"{losses['recon_loss'].item():.4f}",
                    "kl": f"{losses['kl_loss'].item():.4f}",
                }
                if pheno_aux:
                    postfix["pheno"] = f"{losses['pheno_loss'].item():.4f}"
                if isinstance(it, tqdm):
                    it.set_postfix(postfix)

    # Aggregate metrics across all ranks before computing epoch stats
    if world_size > 1:
        # Sum scalar accumulators
        stats_tensor = t.tensor(
            [total_loss, total_recon, total_kl, total_pheno, float(num_batches)],
            device=device, dtype=t.float64
        )
        dist.all_reduce(stats_tensor, op=dist.ReduceOp.SUM)
        total_loss, total_recon, total_kl, total_pheno, num_batches_sum = stats_tensor.tolist()
        num_batches = int(num_batches_sum)

        dist.all_reduce(epoch_cm, op=dist.ReduceOp.SUM)
        # Gather CPU score/label tensors from all ranks to rank 0
        gathered = [None] * world_size
        dist.all_gather_object(gathered, (
            t.cat(cpu_scores, dim=0),
            t.cat(cpu_fused, dim=0),
            t.cat(cpu_labels, dim=0),
            t.cat(cpu_isna, dim=0),
        ))
        if is_main:
            cpu_scores = [g[0] for g in gathered]
            cpu_fused  = [g[1] for g in gathered]
            cpu_labels = [g[2] for g in gathered]
            cpu_isna   = [g[3] for g in gathered]

    # Compute epoch averages
    avg_loss = total_loss / max(num_batches, 1)
    avg_recon = total_recon / max(num_batches, 1)
    avg_kl = total_kl / max(num_batches, 1)
    avg_pheno = total_pheno / max(num_batches, 1)

    # Compute epoch-level geno metrics
    epoch_acc_metrics = compute_accuracy_from_cm(epoch_cm, eval_class_weights)
    epoch_acc = epoch_acc_metrics["acc"].item()
    epoch_weighted_acc = epoch_acc_metrics["weighted_acc"].item()
    acc_per_class = epoch_acc_metrics["acc_per_class"]

    if not is_main:
        return avg_loss, global_step

    # Exact per-phenotype ROCAUC on CPU
    all_scores = t.cat(cpu_scores, dim=0).numpy()   # N T
    all_fused  = t.cat(cpu_fused,  dim=0).numpy()   # N T
    all_labels = t.cat(cpu_labels, dim=0).numpy()   # N T
    all_isna   = t.cat(cpu_isna,   dim=0).bool().numpy()  # N T

    auc_vals, auc_fused_vals = [], []
    for i in range(len(pheno_ids)):
        valid = ~all_isna[:, i]
        y = all_labels[valid, i]
        if y.sum() == 0 or (1 - y).sum() == 0:
            auc_vals.append(float("nan"))
            auc_fused_vals.append(float("nan"))
            continue
        auc_vals.append(roc_auc_score(y, all_scores[valid, i]))
        auc_fused_vals.append(roc_auc_score(y, all_fused[valid, i]))

    # Log epoch metrics (rank 0 only)
    epoch_log = {
        f"{prefix}/epoch_loss": avg_loss,
        f"{prefix}/epoch_recon_loss": avg_recon,
        f"{prefix}/epoch_kl_loss": avg_kl,
        f"{prefix}/epoch_pheno_loss": avg_pheno,
        f"{prefix}/epoch_acc": epoch_acc,
        f"{prefix}/epoch_weighted_acc": epoch_weighted_acc,
        "epoch": epoch,
    }

    for j, pid in enumerate(pheno_ids):
        epoch_log[f"{prefix}/pheno/rocauc/pheno_{pid}"] = auc_vals[j]
        epoch_log[f"{prefix}/pheno/rocauc_fused/pheno_{pid}"] = auc_fused_vals[j]
    finite_auc       = [v for v in auc_vals       if not np.isnan(v)]
    finite_auc_fused = [v for v in auc_fused_vals if not np.isnan(v)]
    epoch_log[f"{prefix}/pheno/avg_rocauc_mean"]       = float(np.mean(finite_auc))       if finite_auc       else float("nan")
    epoch_log[f"{prefix}/pheno/avg_rocauc_fused_mean"] = float(np.mean(finite_auc_fused)) if finite_auc_fused else float("nan")

    for i, acc_i in enumerate(acc_per_class.tolist()):
        epoch_log[f"{prefix}/epoch_acc_class_{i}"] = acc_i

    if is_train:
        epoch_log[f"{prefix}/beta_kl"] = beta_kl
        epoch_log[f"{prefix}/pheno_lambda"] = pheno_lambda
    
    wandb.log(epoch_log, step=global_step)
    
    pheno_str = f", pheno={avg_pheno:.6f}" if pheno_aux else ""
    print(f"[{prefix.upper()}] Epoch {epoch}: loss={avg_loss:.6f}, recon={avg_recon:.6f}, "
          f"kl={avg_kl:.6f}{pheno_str}, acc={epoch_acc:.4f}, weighted_acc={epoch_weighted_acc:.4f}")
    
    return avg_loss, global_step

def main(
    exp_id: int | str,
    pway_path: str,
    gene_data_path: str,
    ckpt_base_dir: str,
    model_type: Literal["ae", "vae"] = "ae",
    pheno_aux: bool = False,
    cfg_path: str = str(Path(__file__).resolve().parent / "config.yml"),
    fusion_cfg_path: str = str(Path(__file__).resolve().parents[3] / "config.yml"),
    use_wandb: bool = False,
    wandb_project: str = "PM1",
    seed: int = 42,
    pheno_ids = ["HC434", "BIN_FC1006148", "BIN_FC2006148", "BIN_FC4006148", "HC299", "HC1578", "HC326", "HC710", "HC1584"],
):
    """
    Args:
        exp_id: run id; outputs go to <ckpt_base_dir>/exp<exp_id>/.
        pway_path: pathway TSV (columns ``pathway``, ``phenos``, ``genes``; stringified lists). Must be the
            same file used to build GENO_DATA_PATH so pathway/gene order matches.
        gene_data_path: raw_gene_data.pkl from ``pm1.modalities.geno.data.gene_to_snps`` (SNP positions and
            pathway->gene map are derived from it).
        ckpt_base_dir: root directory for checkpoints.
        model_type: "ae" (deterministic bottleneck; used in the paper) or "vae".
        pheno_aux: train the auxiliary per-phenotype heads on the pathway embeddings (True in the paper).
        cfg_path: model/training YAML (default: config.yml next to this file = exp202 settings).
        fusion_cfg_path: PM1 fusion config (default: pm1/config.yml), used for modality loader settings.
        use_wandb: log to Weights & Biases (requires ``wandb``).
        pheno_ids: phenotype IDs (as in PHENO_DATA_PATH) used as auxiliary targets.
    """
    global wandb
    if use_wandb:
        import wandb as _wandb
        wandb = _wandb

    # Set seed for reproducibility
    t.manual_seed(seed)
    if t.cuda.is_available():
        t.cuda.manual_seed_all(seed)

    # Distributed setup (torchrun sets LOCAL_RANK; fall back to single-GPU)
    local_rank = int(os.environ.get("LOCAL_RANK", -1))
    is_distributed = local_rank >= 0
    if is_distributed:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        device = t.device(f"cuda:{local_rank}")
        t.cuda.set_device(device)
    else:
        rank = 0
        world_size = 1
        device = t.device("cuda" if t.cuda.is_available() else "cpu")
    is_main = (rank == 0)

    print(f"Using device: {device} (rank {rank}/{world_size})")

    cfg_path = Path(cfg_path)
    ckpt_base_dir = Path(ckpt_base_dir)
    ckpt_dir = ckpt_base_dir / f"exp{exp_id}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "best_ckpt.pt"
    ckpt_cfg_path = ckpt_dir / "config.yaml"

    # Load config
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)
    model_cfg = cfg["model"]
    train_cfg = cfg["training"]
    abs_cw_eval = t.tensor(cfg["stats"]["abs_class_weights"], device=device)
    abs_cw = abs_cw_eval.clone()
    abs_cw[1] = abs_cw[1] / 1.0
    abs_cw[2] = abs_cw[2] / 1.5

    with open(ckpt_cfg_path, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False)

    with open(fusion_cfg_path, "r") as f:
        fusion_cfg = yaml.safe_load(f)
    with open(ckpt_dir / "fusion_config.yaml", "w") as f:
        yaml.dump(fusion_cfg, f, default_flow_style=False)

    print("Loading data...")
    geno_mod_cfg = ModalityConfig(
        id=fusion_cfg["geno"]["id"],
        seq_ids=None,
        raw_data_path=os.environ["GENO_DATA_PATH"],
        emb_data_path=os.environ.get("GENO_EMBEDDINGS_PATH", ""),  # unused: all embeddings are skipped below
        d_mod=None,
        d_emb=fusion_cfg["geno"]["d_emb"],
        mask_prob=fusion_cfg["geno"]["mask_prob"],
        imputation_val=fusion_cfg["geno"]["imputation_val"],
        raw_dtype=fusion_cfg["geno"]["raw_dtype"],
        emb_dtype=fusion_cfg["geno"]["emb_dtype"],
        mask_mode="per_modality",
        emb_load_mode=fusion_cfg["geno"]["emb_load_mode"],
        raw_load_mode=fusion_cfg["geno"]["raw_load_mode"],
        seq_len=fusion_cfg["geno"]["seq_len"],
    )
    pheno_mod_cfg = ModalityConfig(
        id=fusion_cfg["pheno"]["id"],
        seq_ids=fusion_cfg["pheno"]["seq_ids"],
        raw_data_path=os.environ["PHENO_DATA_PATH"],
        emb_data_path=os.environ.get("PHENO_EMBEDDINGS_PATH", ""),
        d_mod=fusion_cfg["pheno"]["d_mod"],
        d_emb=fusion_cfg["pheno"]["d_emb"],
        mask_prob=fusion_cfg["pheno"]["mask_prob"],
        imputation_val=fusion_cfg["pheno"]["imputation_val"],
        raw_dtype=fusion_cfg["pheno"]["raw_dtype"],
        emb_dtype=fusion_cfg["pheno"]["emb_dtype"],
        mask_mode="per_modality",
        emb_load_mode=fusion_cfg["pheno"]["emb_load_mode"],
        raw_load_mode=fusion_cfg["pheno"]["raw_load_mode"],
        raw_seq_len=fusion_cfg["pheno"].get("raw_seq_len"),
    )
    img_mod_cfg = ModalityConfig(
        id=fusion_cfg["img"]["id"],
        seq_ids=fusion_cfg["img"].get("seq_ids"),
        raw_seq_ids=fusion_cfg["img"].get("raw_seq_ids"),
        token_pool_grid=fusion_cfg["img"].get("token_pool_grid"),
        raw_data_path=os.environ["IMG_DATA_PATH"],
        emb_data_path=os.environ.get("IMG_EMBEDDINGS_PATH", ""),
        d_mod=fusion_cfg["img"]["d_mod"],
        d_emb=fusion_cfg["img"]["d_emb"],
        mask_prob=fusion_cfg["img"]["mask_prob"],
        imputation_val=fusion_cfg["img"]["imputation_val"],
        raw_dtype=fusion_cfg["img"]["raw_dtype"],
        emb_dtype=fusion_cfg["img"]["emb_dtype"],
        mask_mode="per_modality",
        emb_load_mode=fusion_cfg["img"]["emb_load_mode"],
        raw_load_mode=fusion_cfg["img"]["raw_load_mode"],
    )

    store = FusionStore(
        sample_ids_path=os.environ["SAMPLE_IDS_PATH"],
        geno_cfg=geno_mod_cfg,
        pheno_cfg=pheno_mod_cfg,
        img_cfg=img_mod_cfg,
        splits=["train", "val"],
        skip_raw_mods=["img"],
        skip_emb_mods=["geno", "pheno", "img"]
    )

    train_dataset = store.get_split(split="train", no_missing_mods=["geno", "pheno"])
    val_dataset = store.get_split(split="val", no_missing_mods=["geno", "pheno"])

    print("Loading pheno meta data")
    pheno_is_binary, pos_weights, pway2pheno_map, target_idxs = fusion_utils.load_pheno_meta_data(os.environ["PHENO_DATA_PATH"], device, target_ids=pheno_ids, pway_path=pway_path)
    if train_cfg.get("pheno_weights", True):
        pos_weights = fusion_utils.scale_posw(w=pos_weights, wtop=train_cfg.get("max_pheno_weight")).squeeze(0)  # T
    else:
        pos_weights = t.ones(pos_weights.squeeze(0).shape, device=device)

    print(f"Shape of pheno_is_binary: {pheno_is_binary.shape}, pway2pheno_map: {pway2pheno_map.shape}, target_idxs: {target_idxs.shape}")
    n_pheno = len(target_idxs)
    print(f"[pheno_aux] FusionStore ready. n_pheno={n_pheno}, "
            f"train={len(train_dataset)}, val={len(val_dataset)}")

    if is_distributed:
        train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
        val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False)
    elif train_cfg["upsample_cases"]:
        sample_weights = train_dataset.get_sample_weights(target_idxs)
        train_sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True,
        )
        val_sampler = None
    else:
        train_sampler = None
        val_sampler = None

    train_dl = DataLoader(
        train_dataset,
        batch_size=train_cfg["batch_size"],
        sampler=train_sampler,
        shuffle=(train_sampler is None),
        num_workers=train_cfg["num_workers"],
        prefetch_factor=train_cfg["prefetch_factor"],
        persistent_workers=True,
        pin_memory=True,
        collate_fn=FusionCollator(store),
    )
    val_dl = DataLoader(
        val_dataset,
        batch_size=train_cfg["batch_size"],
        sampler=val_sampler,
        shuffle=False,
        num_workers=train_cfg["num_workers"],
        prefetch_factor=train_cfg["prefetch_factor"],
        persistent_workers=True,
        pin_memory=True,
        collate_fn=FusionCollator(store),
    )

    print("Loading PwayData set for snp_pos and p2g map data...")
    if is_main:
        sample_ids_path = os.environ["SAMPLE_IDS_PATH"]
        with open(sample_ids_path, "rb") as f:
            data = pickle.load(f)
        meta = PwayDataset(data["train_sample_ids"], max_seq=model_cfg["d_g"], meta_only=True, pway_path=pway_path, gene_data_path=gene_data_path)
        snp_pos = meta.get_snp_pos()
        p2g_map = t.from_numpy(meta.get_ptogmap())
        del meta, data
    else:
        snp_pos = None
        p2g_map = None

    if is_distributed:
        container = [snp_pos, p2g_map]
        dist.broadcast_object_list(container, src=0)
        snp_pos, p2g_map = container

    snp_pos = snp_pos.to(device)
    p2g_map = p2g_map.to(device)
    print(f"Got snp pos of shape {snp_pos.shape}")

    loss_type = train_cfg.get("geno_loss_type", "ordinal")

    # Create model
    assert model_type in ("vae", "ae"), f"Unknown model_type: {model_type}. Must be one of: ae, vae"
    print(f"Creating model (type={model_type}, pheno_aux={pheno_aux})...")
    model_cfg["n_pheno"] = n_pheno
    model_cfg["loss_type"] = loss_type
    pway_cfg = PwayAEConfig(**model_cfg)
    rel_pways = train_cfg["aux_loss_on_rel_pways"]
    _pway2pheno = pway2pheno_map.cpu() if pheno_aux else None
    if model_type == "vae":
        model = PwayAE(cfg=pway_cfg, p2g_map=p2g_map, mode="vae", phead_trainable=pheno_aux, rel_pways=rel_pways, pway2pheno_map=_pway2pheno)
    elif model_type == "ae":
        model = PwayAE(cfg=pway_cfg, p2g_map=p2g_map, mode="ae", phead_trainable=pheno_aux, rel_pways=rel_pways, pway2pheno_map=_pway2pheno)
    model.to(device)
    is_vae = model_type == "vae"
    model = t.compile(model, mode="reduce-overhead")
    if is_distributed:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=not pheno_aux)

    # Count parameters
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if is_main:
        print(f"Model has {num_params:,} trainable parameters")
    
    # Create optimizer
    opt_cfg = train_cfg["optimizer"]
    head_lr_scale = opt_cfg.get("head_lr_scale", 0.1)
    head_wd_scale = opt_cfg.get("head_wd_scale", 10.0)
    head_params = [p for n, p in model.named_parameters() if "pheads" in n]
    base_params  = [p for n, p in model.named_parameters() if "pheads" not in n]
    optimizer = t.optim.AdamW(
        [
            {"params": base_params},
            {"params": head_params, "lr": opt_cfg["lr"] * head_lr_scale, "weight_decay": opt_cfg["wdecay"] * head_wd_scale},
        ],
        betas=tuple(opt_cfg.get("betas", [0.9, 0.98])),
        lr=opt_cfg["lr"],
        weight_decay=opt_cfg["wdecay"],
    )
    
    # Create scheduler
    sched_cfg = train_cfg["scheduler"]
    sched_type = sched_cfg.get("type", "step").lower()
    if sched_type == "step":
        lr_scheduler = t.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=sched_cfg["step"],
            gamma=sched_cfg["gamma"],
        )
    elif sched_type == "cosine":
        lr_scheduler = t.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=sched_cfg.get("t_max", train_cfg["epochs"]),
            eta_min=sched_cfg.get("eta_min", 0.0),
        )
    else:
        raise ValueError(f"Unknown scheduler type: {sched_type}")
    
    # Create gradient scaler for mixed precision
    use_mixed_precision = train_cfg.get("mixed_precision", True)
    scaler = GradScaler(enabled=(device.type == "cuda" and use_mixed_precision))

    # Initialize wandb (rank 0 only)
    if is_main:
        wandb.init(
            project=wandb_project,
            name=f"exp{exp_id}-{model_type}{'-pheno' if pheno_aux else ''}",
            config={
                **cfg,
                "model_type": model_type,
                "pheno_aux": pheno_aux,
                "max_pheno_lambda": train_cfg["lambda_scheduler"]["max"],
                "seed": seed,
                "num_params": num_params,
                "world_size": world_size,
            }
        )

    # Training loop
    best_val = float("inf")
    length_beta_schedule = train_cfg["beta_scheduler"]["warmup_epochs"] + train_cfg["beta_scheduler"]["ramp_epochs"]
    length_lambda_schedule = train_cfg["lambda_scheduler"]["warmup_epochs"] + train_cfg["lambda_scheduler"]["ramp_epochs"]
    start_early_stopping = max(length_beta_schedule, length_lambda_schedule)
    epochs = train_cfg["epochs"]
    patience = train_cfg["early_stopping_patience"]
    bad_epochs = 0
    global_step = 0

    print("Starting training...")
    print(f"  Epochs: {epochs}")
    print(f"  Batch size: {train_cfg['batch_size']}")
    print(f"  Learning rate: {opt_cfg['lr']}")
    print(f"  Early stopping patience: {patience}. Starting early stopping after epoch {start_early_stopping}.")

    pheno_aux_loss_type = train_cfg.get("pheno_aux_loss_type", "covar-aware")

    shared_epoch_kwargs = dict(
        pos=snp_pos,
        device=device,
        cfg=train_cfg,
        class_weights=abs_cw,
        eval_class_weights=abs_cw_eval,
        p2g_map=p2g_map.float(),
        pheno_aux=pheno_aux,
        pheno_target_idxs=target_idxs,
        pway2pheno_map=pway2pheno_map,
        pheno_ids=pheno_ids,
        pos_weights=pos_weights,
        is_vae=is_vae,
        loss_type=loss_type,
        rank=rank,
        world_size=world_size,
        pheno_aux_loss_type=pheno_aux_loss_type,
    )

    for epoch in range(epochs):
        if is_distributed:
            train_sampler.set_epoch(epoch)

        # Training epoch
        _, global_step = run_epoch(
            model=model,
            dl=train_dl,
            is_train=True,
            epoch=epoch,
            optimizer=optimizer,
            scaler=scaler,
            global_step=global_step,
            **shared_epoch_kwargs,
        )

        # Validation epoch
        val_loss, global_step = run_epoch(
            model=model,
            dl=val_dl,
            is_train=False,
            epoch=epoch,
            global_step=global_step,
            **shared_epoch_kwargs,
        )

        # Step scheduler
        lr_scheduler.step()
        if is_main:
            wandb.log({"learning_rate": optimizer.param_groups[0]["lr"]}, step=global_step)

        # Early stopping check (rank 0 decides; all ranks break together)
        if epoch >= start_early_stopping:
            if val_loss < best_val:
                best_val = val_loss
                bad_epochs = 0
                if is_main:
                    raw_model = model.module if is_distributed else model
                    checkpoint = {
                        "epoch": epoch,
                        "model_state_dict": raw_model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": lr_scheduler.state_dict(),
                        "val_loss": val_loss,
                        "config": cfg,
                    }
                    t.save(checkpoint, ckpt_path)
                    print(f"[✓] New best val loss {best_val:.6f} at epoch {epoch}. Saved → {ckpt_path}")
            else:
                bad_epochs += 1
                if is_main:
                    print(f"[!] No improvement for {bad_epochs}/{patience} epochs")

        if bad_epochs >= patience:
            if is_main:
                print(f"[✗] Triggered early stopping after epoch {epoch}...")
            break

    if is_main:
        wandb.log({"best_val_loss": best_val, "final_epoch": epoch})
        wandb.finish()
        print(f"[✓] Finished training. Best val loss: {best_val:.6f}")

    if is_distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    Fire(main)
