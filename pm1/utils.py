import os
import pickle
import random
from pathlib import Path
import logging
from typing import Dict, Literal, Optional, List, Tuple

import numpy as np
import pandas as pd
import torch as t
import torch.distributed as dist
import torch.nn.functional as F
from jaxtyping import Bool, Float, Int32
from sklearn.metrics import roc_auc_score
import torch.multiprocessing as mp

from pm1.modalities.geno.model.pway_ae import PwayAE
from pm1.modalities.pheno.category_ac import compute_category_loss as _compute_category_loss

from .fusion_model.losses.utils import multiscale_l1, smooth_l1, ssim

def build_pheno_categories(meta_path: str, category_mapping_path: str) -> list:
    """Build per-category info dicts (sorted by slug) for PhenoDecoder."""
    import pickle
    from pm1.modalities.pheno.category_ac import build_category_info, load_category_mapping

    with open(meta_path, "rb") as f:
        meta = pickle.load(f)
    pheno_ids   = meta['pheno_ids']
    is_binary   = meta['is_binary'].flatten()

    binary_features     = [pid for pid, ib in zip(pheno_ids, is_binary) if ib]
    continuous_features = [pid for pid, ib in zip(pheno_ids, is_binary) if not ib]

    # Identity normalization — data is already residualized
    n = len(pheno_ids)
    train_mean = np.zeros(n, dtype=np.float64)
    train_std  = np.ones(n,  dtype=np.float64)

    category_mapping = load_category_mapping(category_mapping_path)
    categories, _, _ = build_category_info(
        feature_order=pheno_ids,
        continuous_features=continuous_features,
        binary_features=binary_features,
        category_mapping=category_mapping,
        train_mean=train_mean,
        train_std=train_std,
    )
    return categories


def maybe_prestart_fork_workers(train_loader, val_loader, device: t.device, is_main_process: bool, log: logging.Logger) -> bool:
    if device.type != "cuda":
        return False

    num_workers = int(getattr(train_loader, "num_workers", 0))
    if num_workers <= 0:
        return False

    start_method = mp.get_start_method(allow_none=True) or "fork"
    if start_method != "fork":
        return False

    # Force worker spawn before later CUDA-heavy setup.
    if is_main_process:
        log.info("[i] Prestarting forked DataLoader workers before CUDA-heavy setup.")
    _ = iter(train_loader)
    _ = iter(val_loader)
    return True

def print_param_count(
    *models, display_df=False, use_state_dict=False, display_max_rows=None, filename: str | None = None
):
    """
    Print parameter counts and shapes for PyTorch models in a console-friendly format.
    
    Args:
        *models: One or more PyTorch models
        display_df: If True, returns DataFrame instead of printing (default: False)
        use_state_dict: If True, includes buffers from state_dict() (default: False)
        display_max_rows: Maximum rows to display (default: None = all rows)
        filename: Optional file path to save parameter info as CSV (default: None)
    """
    df_list = []
    
    for i, model in enumerate(models, start=1):
        total_params = sum([param.numel() for name, param in model.named_parameters()])
        print(f"Model {i}, total params = {total_params:,}")
        
        iterator = model.state_dict().items() if use_state_dict else model.named_parameters()
        param_data = [
            {
                f"name_{i}": name,
                f"shape_{i}": str(tuple(param.shape)),
                f"num_params_{i}": param.numel(),
            }
            for name, param in iterator
        ]
        
        df = pd.DataFrame(param_data)
        df_list.append(df)
        
        # Print parameters in a table format for this model
        if not display_df:
            print(f"\nParameter details for Model {i}:")
            print(f"{'Parameter Name':<50} {'Shape':<20} {'Num Params'}")
            print("-" * 80)
            
            # Sort by parameter size (largest first)
            sorted_params = sorted(param_data, key=lambda x: x[f"num_params_{i}"], reverse=True)
            
            # Limit the number of rows displayed if specified
            params_to_show = sorted_params[:display_max_rows] if display_max_rows else sorted_params
            
            for param in params_to_show:
                name = param[f"name_{i}"]
                shape = param[f"shape_{i}"]
                num = param[f"num_params_{i}"]
                print(f"{name:<50} {shape:<20} {num:,}")
            
            if display_max_rows and len(sorted_params) > display_max_rows:
                print(f"... and {len(sorted_params) - display_max_rows} more parameters")
            
            print("-" * 80)
    
    # Create combined DataFrame
    df = df_list[0] if len(df_list) == 1 else pd.concat(df_list, axis=1).fillna(0)
    for i in range(1, len(models) + 1):
        df[f"num_params_{i}"] = df[f"num_params_{i}"].astype(int)
    
    # Compare models if multiple models provided
    if len(models) > 1:
        param_shapes = [df[f"shape_{i}"].values.tolist() for i in range(1, len(models) + 1)]
        param_shapes_sorted = [sorted(df[f"shape_{i}"].values.tolist()) for i in range(1, len(models) + 1)]
        
        if all([param_shapes[0] == param_shapes[i] for i in range(1, len(param_shapes))]):
            print("All parameter shapes match, and are in the same order!")
        elif all([param_shapes_sorted[0] == param_shapes_sorted[i] for i in range(1, len(param_shapes_sorted))]):
            print("Models have the same parameter shapes, but they're in a different order.")
        else:
            print("Mismatch detected: models do not have the exact same parameter shapes (even up to permutations).")
    
    # Save to file if filename is provided
    if filename is not None:
        if filename.endswith('.csv'):
            df.to_csv(filename, index=False)
        else:
            # Default to CSV if no extension or unrecognized extension
            df.to_csv(filename + '.csv' if '.' not in filename else filename, index=False)
        print(f"Parameter information saved to {filename}")
    
    # Return DataFrame if requested
    if display_df:
        return df

def strip_module_prefix(sd: dict, prefixes=("module.", "_orig_mod.")) -> dict:
    out = {}
    for k, v in sd.items():
        changed = True
        while changed:
            changed = False
            for p in prefixes:
                if k.startswith(p):
                    k = k[len(p):]
                    changed = True
                    break
        out[k] = v
    return out
    
def kl_div_loss(mu: Float[t.Tensor, "b d_latent"], logsigma: Float[t.Tensor, "b d_latent"]) -> float:
    kl_div = (((2 * logsigma).exp() + mu.square() - 1) / 2) - logsigma
    return kl_div.mean()

def compute_confusion_matrix(
    label: Int32[t.Tensor, "n seq"],
    pred: Int32[t.Tensor, "n seq"],
) -> t.Tensor:  # (3,3)
    """Return a 3×3 confusion matrix for a biallelic SNP representation."""
    conf_idxs = (label * 3 + pred).flatten()
    conf_matrix_flat = t.bincount(conf_idxs, minlength=3 ** 2)
    return conf_matrix_flat.view(3, 3)

def set_seed(seed: int, *, seed_cuda: bool = True):
    random.seed(seed)
    np.random.seed(seed)
    if seed_cuda:
        t.manual_seed(seed)
    else:
        # torch.manual_seed() also seeds accelerator RNGs; avoid it before forking workers.
        t.default_generator.manual_seed(seed)
    t.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)
    t.backends.cudnn.deterministic = True

def unwrap_model(m: t.nn.Module) -> t.nn.Module:
    if isinstance(m, t.nn.parallel.DistributedDataParallel):
        m = m.module
    # torch.compile returns an OptimizedModule with ._orig_mod
    if hasattr(m, "_orig_mod"):
        m = m._orig_mod
    return m

def is_dist() -> bool:
    return dist.is_available() and dist.is_initialized()

def set_requires_grad(module: t.nn.Module, flag: bool):
    for p in module.parameters():
        p.requires_grad = flag

def set_group_lr(optimizer: t.optim.Optimizer, group_name: str, lr: float):
    for pg in optimizer.param_groups:
        if pg.get("name") == group_name:
            pg["lr"] = lr

def get_rank() -> int:
    return dist.get_rank() if is_dist() else 0

def get_world_size() -> int:
    return dist.get_world_size() if is_dist() else 1

def ddp_all_reduce_sum(x: t.Tensor) -> t.Tensor:
    """Sum-reduce a scalar tensor across ranks."""
    if is_dist():
        dist.all_reduce(x, op=dist.ReduceOp.SUM)
    return x

def ddp_all_gather_object(obj):
    if not is_dist():
        return [obj]
    world = get_world_size()
    out = [None for _ in range(world)]
    dist.all_gather_object(out, obj)
    return out

def list_to_device(x, device, non_blocking=True):
    return [t.to(device, non_blocking=non_blocking) for t in x]

def safe_roc_auc(y_true_np: np.ndarray, y_score_np: np.ndarray) -> float:
    try:
        return float(roc_auc_score(y_true_np, y_score_np, average="macro"))
    except ValueError:
        return float("nan")

@t.no_grad()
def auc_from_hists(pos_hist, neg_hist):
    # If no positives or no negatives, AUC undefined
    P = pos_hist.sum().item()
    N = neg_hist.sum().item()
    if P == 0 or N == 0:
        return float("nan")

    # Approx AUC: sum over bins from high score to low score
    # AUC = (sum_pos [neg_below + 0.5*neg_same]) / (P*N)
    neg_cum_below = t.cumsum(neg_hist, dim=0) - neg_hist  # below current bin
    contrib = pos_hist * (neg_cum_below + 0.5 * neg_hist)
    auc = contrib.sum().item() / (P * N + 1e-12)
    return float(auc)

def build_pway_to_pheno_map(pway_path: str, pheno_ids: List[str]) -> np.ndarray:
    """Build a (n_pathways, n_phenos) 0/1 membership matrix from a pathway TSV.

    The TSV must have a "phenos" column holding a stringified list of pheno
    IDs associated with each pathway row.
    """
    import ast

    pway_df = pd.read_csv(pway_path, sep="\t")
    pheno_id_to_idx = {pid: i for i, pid in enumerate(pheno_ids)}
    pmap = np.zeros((len(pway_df), len(pheno_ids)), dtype=np.int64)
    for i, row in enumerate(pway_df.itertuples(index=False)):
        try:
            pway_phenos = ast.literal_eval(row.phenos) if isinstance(row.phenos, str) else row.phenos
        except (ValueError, SyntaxError):
            pway_phenos = []
        for pid in pway_phenos:
            if pid in pheno_id_to_idx:
                pmap[i, pheno_id_to_idx[pid]] = 1
    return pmap

def load_pheno_meta_data(meta_path: str, device: t.device, target_ids: List[str] = None, pway_path: str = None):
    meta_path = Path(meta_path)
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)

    is_binary = t.from_numpy(meta["is_binary"]).view(1, 1, -1).to(t.bool).to(device)
    control_case_ratio = t.from_numpy(meta["control_case_ratio"]).squeeze(0).to(device)
    if pway_path is not None:
        pway_to_pheno_map = t.from_numpy(build_pway_to_pheno_map(pway_path, meta["pheno_ids"])).to(device)
    else:
        pway_to_pheno_map = t.from_numpy(meta["pway_to_pheno_map"]).to(device)

    n_binary = int(is_binary.sum().item())
    assert control_case_ratio.numel() == n_binary, "pos weights must match #binary phenos"

    P = is_binary.shape[-1]
    pos_weights = t.zeros((P), device=device, dtype=t.float32)
    pos_weights[is_binary.view(-1)] = control_case_ratio.float()
    pos_weights = pos_weights.view(1, 1, -1)

    if target_ids is not None:
        # Normalize to list[str]
        if isinstance(target_ids, str):
            target_ids_list = [target_ids]
        else:
            target_ids_list = list(target_ids)

        pheno_id_to_idx = dict(zip(meta['pheno_ids'], range(len(meta['pheno_ids']))))
        missing = [pid for pid in target_ids_list if pid not in pheno_id_to_idx]
        if missing:
            raise KeyError(f"Unknown target_ids: {missing[:10]}{'...' if len(missing) > 10 else ''}")

        target_idx = t.tensor(
            [pheno_id_to_idx[pid] for pid in target_ids_list],
            device=device, dtype=t.long
        )  # T

        pos_weights = pos_weights.index_select(dim=2, index=target_idx)       # 1 1 T
        is_binary = is_binary.index_select(dim=2, index=target_idx)           # 1 1 T
        pway_to_pheno_map = pway_to_pheno_map.index_select(dim=1, index=target_idx)  # P T

        if not bool(is_binary.all().item()):
            nonbin = [pid for pid, b in zip(target_ids_list, is_binary.view(-1).tolist()) if not b]
            raise AssertionError(f"Non-binary targets requested: {nonbin}")

        return is_binary, pos_weights, pway_to_pheno_map, target_idx
    
    return is_binary, pos_weights, pway_to_pheno_map, None

def compute_geno_loss(
    ord_logits: Float[t.Tensor, "B G seq_max 2"], 
    labels: Float[t.Tensor, "B G seq_max"],
    loss_mask: Bool[t.Tensor, "B G seq_max"],
    p2g_map: Float[t.Tensor, "p g"],
    class_weights: Float[t.Tensor, "n_classes"],
    eps: float = 1e-8,
):
    probs = PwayAE.get_probs(ord_logits) # B G seq_max 3
    log_probs = probs.log() # B G seq_max 3

    x_safe = t.where(loss_mask, labels, t.zeros_like(labels)).clamp(0, 2)   # avoid gather with -1
    logp_y = log_probs.gather(dim=-1, index=x_safe.unsqueeze(-1)).squeeze(-1)  # b g d
    nll = -logp_y
    nll = t.where(loss_mask, nll, t.zeros_like(nll))

    w_nll = nll * class_weights[x_safe]
    g_loss = w_nll.sum(-1)

    snp_per_g = loss_mask.float().sum(-1)

    p_num = g_loss @ p2g_map.T # b p (higher weight for more snps)
    p_den = snp_per_g.sqrt() @ p2g_map.T # b p
    p_loss = p_num / p_den.clamp(min=eps)
    
    return p_loss.mean(), {}

def compute_pheno_loss(
    logits: Float[t.Tensor, "B seq d_seq"], 
    labels: Float[t.Tensor, "B seq d_seq"],
    loss_mask: Bool[t.Tensor, "B seq d_seq"],
    is_bin: Bool[t.Tensor, "1 seq d_seq"],
    pheno_pos_weights: Optional[Float[t.Tensor, "d_seq"]] = None,
    eps: float = 1e-8,
):
    bce_el = F.binary_cross_entropy_with_logits(logits, labels.float(), pos_weight=pheno_pos_weights, reduction="none")
    mse_el = (logits - labels).pow(2)

    is_cont = ~is_bin
    bin_mask = loss_mask & is_bin
    cont_mask = loss_mask & is_cont

    bin_sum = (bce_el * bin_mask.float()).sum()
    cont_sum = (mse_el * cont_mask.float()).sum()

    bin_n = bin_mask.sum().clamp_min(1).float()
    cont_n = cont_mask.sum().clamp_min(1).float()

    bin_mean = bin_sum / (bin_n + eps)
    cont_mean = cont_sum / (cont_n + eps)

    total_n = (bin_n + cont_n).clamp_min(1.0)
    total = (bin_sum + cont_sum) / (total_n + eps)

    return total, {"bin_mean": float(bin_mean.detach().cpu()), "cont_mean": float(cont_mean.detach().cpu())}

def compute_pheno_loss_grouped(
    pheno_hat: t.Tensor,        # [B, 1, total_phenos]
    pheno_raw: t.Tensor,        # [B, 1, total_phenos]
    pheno_loss_mask: t.Tensor,  # [B, n_cats]  — per-category token mask
    pheno_isna_mask: t.Tensor,  # [B, 1, total_phenos]
    categories: list,           # from build_category_info, sorted by slug
    pos_weights: Optional[t.Tensor] = None,  # [1, total_phenos] or None
) -> Tuple[t.Tensor, dict]:
    """Per-category pheno reconstruction loss using compute_category_loss."""
    device = pheno_hat.device
    cat_losses = []
    total_bin_loss = 0.0
    total_cont_loss = 0.0
    n_cats_with_obs = 0

    for i, cat in enumerate(categories):
        src_idx = t.as_tensor(cat['source_indices'], device=device, dtype=t.long)
        cont_split = int(cat['cont_binary_split'])

        yhat_i     = pheno_hat[:, 0, src_idx]           # [B, n_i]
        target_i   = pheno_raw[:, 0, src_idx]           # [B, n_i]
        isna_i     = pheno_isna_mask[:, 0, src_idx]     # [B, n_i]
        observed_i = pheno_loss_mask[:, i, None] & ~isna_i  # [B, n_i]

        n_i = len(cat['source_indices'])
        mean_i = t.zeros(n_i, device=device, dtype=t.float32)
        std_i  = t.ones(n_i,  device=device, dtype=t.float32)

        pw_i = pos_weights.view(-1)[src_idx[cont_split:]] if pos_weights is not None else None

        result = _compute_category_loss(yhat_i, target_i, observed_i, cat, mean_i, std_i, pw_i)

        if result.observed_count.item() > 0:
            cat_losses.append(result.loss)
            total_bin_loss  += float(result.binary_loss.detach().cpu())
            total_cont_loss += float(result.cont_loss.detach().cpu())
            n_cats_with_obs += 1

    if not cat_losses:
        return pheno_hat.sum() * 0.0, {"bin_mean": 0.0, "cont_mean": 0.0}

    total = t.stack(cat_losses).mean()
    denom = max(n_cats_with_obs, 1)
    return total, {
        "bin_mean":  total_bin_loss  / denom,
        "cont_mean": total_cont_loss / denom,
    }


def build_pheno_metric_mask(
    pheno_loss_mask: t.Tensor,  # [B, n_cats]
    pheno_isna_mask: t.Tensor,  # [B, 1, total_phenos]
    categories: list,
) -> t.Tensor:                  # [B, 1, total_phenos]
    """Map per-category loss mask to a per-pheno mask for metric computation."""
    B, _, P = pheno_isna_mask.shape
    device = pheno_loss_mask.device
    mask = t.zeros(B, 1, P, dtype=t.bool, device=device)
    for i, cat in enumerate(categories):
        src_idx = t.as_tensor(cat['source_indices'], device=device, dtype=t.long)
        mask[:, 0, src_idx] = pheno_loss_mask[:, i, None] & ~pheno_isna_mask[:, 0, src_idx]
    return mask


def compute_img_loss(
    logits: Float[t.Tensor, "B s 3 H W"],
    labels: Float[t.Tensor, "B s 3 H W"],
    loss_mask: Bool[t.Tensor, "B s"],
    lam_pix: float = 1.0,
    lam_lap: float = 0.5,
    lam_ssim: float = 0.2,
    pixel_mask: Optional[Bool[t.Tensor, "B s 1 H W"]] = None,
):
    assert logits.shape == labels.shape, (logits.shape, labels.shape)
    assert logits.ndim == 5, logits.shape
    assert loss_mask.shape == logits.shape[:2], (loss_mask.shape, logits.shape[:2])

    B, S = logits.shape[:2]

    def masked_mean(x: t.Tensor, mask: t.Tensor, eps: float = 1e-8) -> t.Tensor:
        if mask.shape[1] == 1 and x.shape[1] != 1:
            mask = mask.expand(-1, x.shape[1], -1, -1)
        return (x * mask).sum() / mask.sum().clamp_min(eps)

    def masked_multiscale_l1(x: t.Tensor, y: t.Tensor, mask: t.Tensor, scales=(1, 2, 4, 8), weights=None) -> t.Tensor:
        if weights is None:
            weights = [1.0, 0.5, 0.25, 0.125][:len(scales)]
            wsum = sum(weights)
            weights = [w / wsum for w in weights]

        loss = x.new_tensor(0.0)
        for s, w in zip(scales, weights):
            if s == 1:
                xd, yd, md = x, y, mask
            else:
                xd = F.avg_pool2d(x, kernel_size=s, stride=s)
                yd = F.avg_pool2d(y, kernel_size=s, stride=s)
                md = F.avg_pool2d(mask, kernel_size=s, stride=s)
            loss = loss + w * masked_mean((xd - yd).abs(), md)
        return loss

    if pixel_mask is not None:
        assert pixel_mask.shape == logits.shape[:2] + (1, logits.shape[-2], logits.shape[-1]), (
            pixel_mask.shape,
            logits.shape[:2] + (1, logits.shape[-2], logits.shape[-1]),
        )

        p = logits.reshape(B * S, *logits.shape[2:]).float()
        y = labels.reshape(B * S, *labels.shape[2:]).float()
        m = pixel_mask.reshape(B * S, 1, *pixel_mask.shape[-2:]).float()
        selected = m.flatten(start_dim=1).any(dim=1)

        if not selected.any():
            return logits.sum() * 0.0, {}  # differentiable zero

        p = p[selected]
        y = y[selected]
        m = m[selected]

        lp = masked_mean(t.sqrt((p - y) ** 2 + 1e-3**2), m)
        lms = masked_multiscale_l1(p, y, m, scales=(1, 2, 4, 8))

        full_image = m.flatten(start_dim=1).all(dim=1)
        if bool(full_image.all().item()):
            lss = 1.0 - ssim(p, y)
        else:
            lss = p.new_tensor(0.0)

        return lam_pix * lp + lam_lap * lms + lam_ssim * lss, {}

    # Flatten (B,S) -> (B*S) so we can mask once
    p = logits.reshape(B * S, *logits.shape[2:])
    y = labels.reshape(B * S, *labels.shape[2:])
    m = loss_mask.reshape(B * S).bool()

    if not m.any():
        return logits.sum() * 0.0, {}  # differentiable zero

    p = p[m].float()
    y = y[m].float()

    lp  = smooth_l1(p, y)
    lms = multiscale_l1(p, y, scales=(1, 2, 4, 8))
    lss = 1.0 - ssim(p, y)

    return lam_pix * lp + lam_lap * lms + lam_ssim * lss, {}


def reduce_seq_mask_to_raw_seq(
    mask: Bool[t.Tensor, "B s"],
    seq_to_raw_seq_idx: list[int] | None,
    raw_seq_len: int,
    *,
    reduce: Literal["any", "all"] = "any",
) -> Bool[t.Tensor, "B r"]:
    if seq_to_raw_seq_idx is None or mask.shape[1] == raw_seq_len:
        return mask
    if reduce not in {"any", "all"}:
        raise ValueError(f"Unsupported reduce={reduce!r}")

    idx = t.as_tensor(seq_to_raw_seq_idx, dtype=t.long, device=mask.device)
    if idx.numel() != mask.shape[1]:
        raise ValueError(
            f"Mask width {mask.shape[1]} does not match seq_to_raw_seq_idx length {idx.numel()}"
        )

    reduced = []
    for raw_idx in range(raw_seq_len):
        group = mask[:, idx == raw_idx]
        if group.shape[1] == 0:
            raise ValueError(f"No sequence positions map to raw index {raw_idx}")
        reduced.append(group.any(dim=1) if reduce == "any" else group.all(dim=1))

    return t.stack(reduced, dim=1)

def expand_raw_seq_mask_to_seq(
    raw_mask: Bool[t.Tensor, "B r"],
    seq_to_raw_seq_idx: list[int] | None,
    seq_len: int,
) -> Bool[t.Tensor, "B s"]:
    if seq_to_raw_seq_idx is None:
        if raw_mask.shape[1] != seq_len:
            raise ValueError(
                f"Raw mask width {raw_mask.shape[1]} does not match sequence length {seq_len}"
            )
        return raw_mask

    idx = t.as_tensor(seq_to_raw_seq_idx, dtype=t.long, device=raw_mask.device)
    if idx.numel() != seq_len:
        raise ValueError(
            f"seq_to_raw_seq_idx length {idx.numel()} does not match sequence length {seq_len}"
        )

    return raw_mask.index_select(dim=1, index=idx)

def _block_dim_candidates(grid: int, target_tokens: int) -> list[tuple[int, int]]:
    best_diff = None
    candidates: list[tuple[int, int]] = []
    for height in range(1, grid + 1):
        for width in range(1, grid + 1):
            diff = abs((height * width) - target_tokens)
            if best_diff is None or diff < best_diff:
                best_diff = diff
                candidates = [(height, width)]
            elif diff == best_diff:
                candidates.append((height, width))
    return candidates

def sample_img_pretrain_loss_mask(
    cfg: "ModalityConfig",
    missing_mask: Bool[t.Tensor, "B seq"],
    *,
    strategy: Literal["token", "eye", "block", "mixed_eye_block"] = "token",
    mix_prob: float = 0.5,
    block_mask_ratio: float = 0.5,
    always_mask: bool = False,
) -> tuple[Bool[t.Tensor, "B seq"], str]:
    if always_mask:
        # Ablation: reconstruct every present token, regardless of eye/block strategy.
        return sample_loss_mask(cfg, missing_mask, always_mask=True), "always"

    if strategy == "token":
        return sample_loss_mask(cfg, missing_mask), "token"

    if strategy == "mixed_eye_block":
        strategy = "eye" if random.random() < mix_prob else "block"

    raw_seq_len = int(cfg.raw_seq_len or cfg.seq_len)
    raw_missing_mask = reduce_seq_mask_to_raw_seq(
        missing_mask,
        cfg.seq_to_raw_seq_idx,
        raw_seq_len,
        reduce="all",
    )
    raw_loss_mask = (t.rand((missing_mask.shape[0], raw_seq_len), device=missing_mask.device) < float(cfg.mask_prob))
    raw_loss_mask = raw_loss_mask & ~raw_missing_mask

    if strategy == "eye":
        seq_loss_mask = expand_raw_seq_mask_to_seq(raw_loss_mask, cfg.seq_to_raw_seq_idx, cfg.seq_len)
        return seq_loss_mask & ~missing_mask, "eye"

    if strategy != "block":
        raise ValueError(f"Unsupported image pretraining mask strategy: {strategy}")

    token_grid = int(cfg.token_pool_grid or 1)
    if token_grid <= 1:
        seq_loss_mask = expand_raw_seq_mask_to_seq(raw_loss_mask, cfg.seq_to_raw_seq_idx, cfg.seq_len)
        return seq_loss_mask & ~missing_mask, "eye"

    target_tokens = int(round(block_mask_ratio * (token_grid * token_grid)))
    target_tokens = max(1, min((token_grid * token_grid) - 1, target_tokens))
    candidates = _block_dim_candidates(token_grid, target_tokens)

    if cfg.seq_to_raw_seq_idx is None:
        raise ValueError("Grouped image block masking requires seq_to_raw_seq_idx")

    idx = t.as_tensor(cfg.seq_to_raw_seq_idx, dtype=t.long, device=missing_mask.device)
    seq_loss_mask = t.zeros_like(missing_mask)
    for raw_idx in range(raw_seq_len):
        positions = (idx == raw_idx).nonzero(as_tuple=False).flatten()
        if positions.numel() == 0:
            raise ValueError(f"No sequence positions map to raw index {raw_idx}")
        if positions.numel() != token_grid * token_grid:
            raise ValueError(
                f"Expected {token_grid * token_grid} tokens for raw index {raw_idx}, got {positions.numel()}"
            )

        batch_idxs = raw_loss_mask[:, raw_idx].nonzero(as_tuple=False).flatten().tolist()
        for batch_idx in batch_idxs:
            block_h, block_w = random.choice(candidates)
            top = 0 if block_h == token_grid else random.randint(0, token_grid - block_h)
            left = 0 if block_w == token_grid else random.randint(0, token_grid - block_w)
            block = t.zeros((token_grid, token_grid), dtype=t.bool, device=missing_mask.device)
            block[top:top + block_h, left:left + block_w] = True
            seq_loss_mask[batch_idx, positions] = block.flatten()

    return seq_loss_mask & ~missing_mask, "block"

def img_seq_mask_to_pixel_mask(
    mask: Bool[t.Tensor, "B seq"],
    cfg: "ModalityConfig",
    *,
    d_img: int,
) -> Bool[t.Tensor, "B raw_seq 1 H W"]:
    raw_seq_len = int(cfg.raw_seq_len or cfg.seq_len)
    if cfg.seq_to_raw_seq_idx is None:
        if mask.shape[1] != raw_seq_len:
            raise ValueError(
                f"Cannot map image sequence mask of width {mask.shape[1]} to raw_seq_len {raw_seq_len}"
            )
        return mask.view(mask.shape[0], raw_seq_len, 1, 1, 1).expand(-1, -1, 1, d_img, d_img)

    idx = t.as_tensor(cfg.seq_to_raw_seq_idx, dtype=t.long, device=mask.device)
    pixel_masks = []
    for raw_idx in range(raw_seq_len):
        positions = (idx == raw_idx).nonzero(as_tuple=False).flatten()
        if positions.numel() == 0:
            raise ValueError(f"No sequence positions map to raw index {raw_idx}")

        eye_mask = mask.index_select(dim=1, index=positions)
        if eye_mask.shape[1] == 1:
            eye_pixel_mask = eye_mask.view(mask.shape[0], 1, 1, 1).expand(-1, 1, d_img, d_img)
        else:
            grid = int(round(eye_mask.shape[1] ** 0.5))
            if grid * grid != eye_mask.shape[1]:
                raise ValueError(
                    f"Expected square token grid for raw index {raw_idx}, got {eye_mask.shape[1]} tokens"
                )
            eye_grid = eye_mask.view(mask.shape[0], 1, grid, grid).float()
            eye_pixel_mask = F.interpolate(eye_grid, size=(d_img, d_img), mode="nearest").to(dtype=t.bool)
        pixel_masks.append(eye_pixel_mask)

    return t.stack(pixel_masks, dim=1)

def compute_loss(
    logits: t.Tensor,
    labels: t.Tensor,
    loss_mask: t.Tensor,
    mod: Literal["geno", "pheno", "img"],
    geno_class_weights: Optional[Float[t.Tensor, "n_classes"]] = None,
    is_bin: Optional[Bool[t.Tensor, "1 seq d_seq"]] = None,
    p2g_map: Optional[Float[t.Tensor, "p g"]] = None,
    pos_weights: Optional[Float[t.Tensor, "d_seq"]] = None,
    img_pixel_mask: Optional[Bool[t.Tensor, "B raw_seq 1 H W"]] = None,
):
    if mod == "geno":
        assert geno_class_weights is not None, "Need geno class weights to compute geno loss"
        assert p2g_map is not None, "Need p2g mapping to compute geno loss"
        return compute_geno_loss(
            logits,
            labels,
            loss_mask,
            p2g_map=p2g_map,
            class_weights=geno_class_weights
        )
    elif mod == "pheno":
        assert is_bin is not None, "Need ordinary class weights to compute geno loss"
        return compute_pheno_loss(
            logits,
            labels,
            loss_mask,
            is_bin,
            pos_weights   
        )
    else:
        return compute_img_loss(
            logits,
            labels,
            loss_mask,
            pixel_mask=img_pixel_mask,
        )

@t.no_grad()
def init_counts(
    mods: List[Literal["geno", "pheno", "img"]] | Literal["geno", "pheno", "img"], 
    device, 
    approx_rocauc: bool = True,
    n_bins: int = 2000,
):
    if not isinstance(mods, list):
        mods = [mods]
    
    counts: Dict[str, Dict[str, t.Tensor]] = {}
    for mod in mods:
        counts[mod] = {}

        if mod == "geno":
            counts[mod]["conf"] = t.zeros((3, 3), device=device, dtype=t.long)
            counts[mod]["total"] = t.zeros((), device=device, dtype=t.long)

            counts[mod]["pconf"] = None  # [P,3,3] long  
        elif mod == "pheno":
            counts[mod]["bin_correct"] = t.zeros((), device=device, dtype=t.long)
            counts[mod]["bin_total"] = t.zeros((), device=device, dtype=t.long)

            counts[mod]["cont_sse"] = t.zeros((), device=device, dtype=t.float32)
            counts[mod]["cont_total"] = t.zeros((), device=device, dtype=t.long)
            
            if approx_rocauc:
                counts[mod]["n_bins"] = t.as_tensor(n_bins, device=device, dtype=t.long)
                counts[mod]["pos_hist"] = t.zeros((n_bins,), device=device, dtype=t.long)
                counts[mod]["neg_hist"] = t.zeros((n_bins,), device=device, dtype=t.long)
            else:
                counts[mod]["scores"] = [] 
                counts[mod]["labels"] = []
        else: # img
            counts[mod]["ssim_sum"] = t.zeros((), device=device, dtype=t.float32)
            counts[mod]["ssim_total"] = t.zeros((), device=device, dtype=t.long)

    return counts

def scale_posw(w: t.Tensor, wtop: float | None):
    if wtop is None:
        return w

    wmax = w.max().sqrt()
    if wmax <= 1.0:
        w_scaled = w
    else:
        w_scaled = w.sqrt() * wtop / wmax
        w_scaled = w_scaled.clamp(min=1.0)  
    
    return w_scaled.squeeze(0)

@t.no_grad()
def update_counts(
    counts, 
    logits: t.Tensor,
    labels: t.Tensor,
    loss_mask: t.Tensor,
    mod: Literal["geno", "pheno", "img"],
    is_bin: Optional[t.Tensor] = None,
    approx_rocauc: bool = True,
    p2g_map: t.Tensor = None
):
    if mod == "geno":
        probs = PwayAE.get_probs(logits) # B G max_seq 3
        geno_preds = t.argmax(probs, dim=-1) # B G max_seq

        cm = compute_confusion_matrix(labels[loss_mask].long(), geno_preds[loss_mask].long())

        counts["geno"]["conf"] += cm
        counts["geno"]["total"] += loss_mask.sum()

        if p2g_map is not None:
            B, _, S = labels.shape
            dev = labels.device

            y = labels.clamp(0, 2).long()
            p = geno_preds.clamp(0, 2).long()
            all_idx = (y * 3 + p)
            
            oh = F.one_hot(all_idx, num_classes=9).to(t.long)  # B G S 9
            valid_oh = oh * loss_mask.unsqueeze(-1).to(t.long) # B G S 9
            gene_cm = valid_oh.sum(dim=0).sum(dim=1) # G 9

            p2g = p2g_map.to(dtype=t.float32)
            pway_cm = (p2g @ gene_cm.to(t.float32))
            pway_cm = pway_cm.view(-1, 3, 3).to(t.long)

            if counts["geno"]["pconf"] is None:
                P = pway_cm.shape[0]
                counts["geno"]["pconf"] = t.zeros((P, 3, 3), device=dev, dtype=t.long)

            counts["geno"]["pconf"] += pway_cm.view(-1, 3, 3)

    elif mod == "pheno":
        assert is_bin is not None, "Need to provide is_bin to update pheno count"

        is_cont = ~is_bin
        pheno_bin_mask = loss_mask & is_bin
        pheno_cont_mask = loss_mask & is_cont

        if pheno_bin_mask.any():
            scores = t.sigmoid(logits)
            preds = (scores >= 0.5).to(labels.dtype)

            counts["pheno"]["bin_correct"] += (preds[pheno_bin_mask] == labels[pheno_bin_mask]).sum().to(t.long)
            counts["pheno"]["bin_total"] += pheno_bin_mask.sum().to(t.long)
            
            if approx_rocauc:
                n_bins = int(counts["pheno"]["n_bins"].item())
                scores_m = scores[pheno_bin_mask]
                labels_m = labels[pheno_bin_mask]

                if scores_m.numel() > 0:
                    s = scores_m.clamp_(0.0, 1.0)
                    bin_ids = t.floor(s * n_bins).to(t.long).clamp_(0, n_bins - 1)

                    pos = (labels_m >= 0.5)
                    neg = ~pos

                    if pos.any():
                        counts["pheno"]["pos_hist"] += t.bincount(bin_ids[pos], minlength=n_bins).to(counts["pheno"]["pos_hist"].dtype)
                    if neg.any():
                        counts["pheno"]["neg_hist"] += t.bincount(bin_ids[neg], minlength=n_bins).to(counts["pheno"]["neg_hist"].dtype)
            else:
                counts[mod]["scores"].append(scores[pheno_bin_mask].detach().float().cpu())
                counts[mod]["labels"].append(labels[pheno_bin_mask].detach().float().cpu())

        if pheno_cont_mask.any():
            se = (logits - labels).pow(2)
            counts["pheno"]["cont_sse"] += se[pheno_cont_mask].sum().to(t.float32)
            counts["pheno"]["cont_total"] += pheno_cont_mask.sum().to(t.long)

    else: # img
        B, S = logits.shape[:2]
        p = logits.reshape(B * S, *logits.shape[2:])   # (B*S, 3, H, W)
        y = labels.reshape(B * S, *labels.shape[2:]) # (B*S, 3, H, W)
        m = loss_mask.reshape(B * S).bool()

        if m.any():
            pm = p[m].float()
            ym = y[m].float()

            # imported ssim() returns a scalar mean over the batch
            ssim_mean = ssim(pm, ym)  # scalar
            n = pm.shape[0]

            counts["img"]["ssim_sum"] += ssim_mean * float(n)
            counts["img"]["ssim_total"] += t.as_tensor(n, device=counts["img"]["ssim_total"].device, dtype=t.long)

    return counts

@t.no_grad()
def compute_metrics(
    counts, 
    mods: List[Literal["geno", "pheno", "img"]] | Literal["geno", "pheno", "img"],
    *,
    geno_cw: Optional[t.Tensor] = None,
    prefix: str,
    approx_rocauc: bool = True,
    eps: float = 1e-8
):
    if not isinstance(mods, list):
        mods = [mods]

    metrics: Dict[str, float] = {}
    for mod in mods:
        if mod == "geno":
            ddp_all_reduce_sum(counts["geno"]["conf"])
            ddp_all_reduce_sum(counts["geno"]["total"])

            if counts["geno"]["total"].item() == 0:
                acc = float("nan")
                wacc = float("nan")
            else:
                cm = counts["geno"]["conf"].to(t.float32)
                class_totals = cm.sum(dim=1)
                acc_per_class = cm.diag() / (class_totals + eps)
                acc = float(acc_per_class.mean().item())

                assert geno_cw is not None, "Need to provide dataset level geno class weights"
                class_weights = geno_cw.to(cm.device)
                wacc = float(((class_weights * acc_per_class).sum() / (class_weights.sum() + eps)).item())

            metrics[f"{prefix}/geno/acc_masked"] = acc
            metrics[f"{prefix}/geno/weighted_acc_masked"] = wacc

            if counts["geno"]["pconf"] is not None:
                ddp_all_reduce_sum(counts["geno"]["pconf"])  # sum across ranks

                pway_cm = counts["geno"]["pconf"].to(t.float32) # P 3 3
                p_class_totals = pway_cm.sum(dim=2) # P 3 (label)
                p_acc_per_class = pway_cm.diagonal(dim1=1, dim2=2) / (p_class_totals + eps) # P 3 (correct)

                # per-pathway acc (mean over classes, then mean over pathways)
                metrics[f"{prefix}/geno/pway_acc_masked"] = (
                    float(p_acc_per_class.mean().item())
                )

                # per-pathway weighted acc
                class_weights = geno_cw.unsqueeze(0).to(cm.device) # P 3
                p_wacc = (class_weights * p_acc_per_class).sum(dim=1) / (class_weights.sum() + eps) # P
                metrics[f"{prefix}/geno/pway_weighted_acc_masked"] = (
                    float(p_wacc.mean().item())
                )
        elif mod == "pheno":
            ddp_all_reduce_sum(counts["pheno"]["bin_correct"])
            ddp_all_reduce_sum(counts["pheno"]["bin_total"])
            ddp_all_reduce_sum(counts["pheno"]["cont_sse"])
            ddp_all_reduce_sum(counts["pheno"]["cont_total"])

            if counts["pheno"]["bin_total"].item() == 0:
                ph_bin_acc = float("nan")
            else:
                ph_bin_acc = float(
                    (counts["pheno"]["bin_correct"].float() / (counts["pheno"]["bin_total"].float() + 1e-12)).item()
                )

            if counts["pheno"]["cont_total"].item() == 0:
                ph_cont_mse = float("nan")
            else:
                ph_cont_mse = float(
                    (counts["pheno"]["cont_sse"] / (counts["pheno"]["cont_total"].float() + 1e-12)).item()
                )

            metrics[f"{prefix}/pheno/bin_acc_masked"] = ph_bin_acc
            metrics[f"{prefix}/pheno/cont_mse_masked"] = ph_cont_mse
            
            if approx_rocauc:
                ddp_all_reduce_sum(counts["pheno"]["pos_hist"])
                ddp_all_reduce_sum(counts["pheno"]["neg_hist"])

                ph_bin_auc = auc_from_hists(counts["pheno"]["pos_hist"], counts["pheno"]["neg_hist"])
                metrics[f"{prefix}/pheno/bin_rocauc_hist_masked"] = ph_bin_auc
            else:
                scores_local = t.cat(counts["pheno"]["scores"]) if len(counts["pheno"]["scores"]) else t.empty(0)
                labels_local = t.cat(counts["pheno"]["labels"]) if len(counts["pheno"]["labels"]) else t.empty(0)

                gathered = ddp_all_gather_object((scores_local, labels_local))

                all_scores = t.cat([s for (s, _) in gathered if s.numel() > 0]).numpy()
                all_labels = t.cat([l for (_, l) in gathered if l.numel() > 0]).numpy()

                ph_bin_auc = safe_roc_auc(all_labels, all_scores)  # y_true, y_score
                metrics[f"{prefix}/pheno/bin_rocauc_masked"] = ph_bin_auc

        else: # img
            ddp_all_reduce_sum(counts["img"]["ssim_sum"])
            ddp_all_reduce_sum(counts["img"]["ssim_total"])

            if counts["img"]["ssim_total"].item() == 0:
                img_ssim = float("nan")
            else:
                img_ssim = float((counts["img"]["ssim_sum"] / (counts["img"]["ssim_total"].float() + 1e-12)).item())

            metrics[f"{prefix}/img/ssim_masked"] = img_ssim

    return metrics

def sample_loss_mask(
    cfg: "ModalityConfig",
    dm: Float[t.Tensor, "B seq"],
    always_mask: bool = False,
    always_present: bool = False
) -> Bool[t.Tensor, "B seq"]:
    """
    Returns bool mask [B, S] where True means "include token in loss / corrupt this token".
    - per_sequence: independent per (b, s) using cfg.seq_mask_probs
    - per_modality: one Bernoulli per sample, expanded to all sequences
    """
    device = dm.device 
    B, seq_len = dm.shape

    assert not (always_mask and always_present), f"Modality {cfg.id} cannot be always masked and always present at the same time"
    
    if always_mask:
        lm = t.ones((B, seq_len), dtype=t.bool, device=device)
        return lm & ~dm

    if always_present:
        lm = t.zeros((B, seq_len), dtype=t.bool, device=device)
        return lm & ~dm

    if cfg.mask_mode == "per_modality":
        lm = (t.rand((B,), device=device) < float(cfg.mask_prob))  # B
        lm = lm[:, None].expand(B, seq_len)
    else:
        r = t.rand((B, seq_len), device=device)
        if cfg.mask_mode == "per_modality_balanced":
            probs = cfg.seq_mask_probs.to(device=device) 
        else: # per_sequence 
            probs = t.full((seq_len,), cfg.mask_prob, device=device, dtype=r.dtype)
        lm = r < probs[None, :]

    return lm & ~dm

def save_standard_stats(standard_stats: dict, save_path: str | Path):
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    to_save = {}
    for mod, d in standard_stats.items():
        to_save[f"{mod}.mean"] = np.asarray(d["mean"])
        to_save[f"{mod}.std"]  = np.asarray(d["std"])

    np.savez_compressed(save_path, **to_save)

def load_standard_stats(stats_path):
    stats_path = Path(stats_path)
    z = np.load(stats_path, allow_pickle=False)

    out = {}
    mods = sorted({k.split(".", 1)[0] for k in z.files})
    for mod in mods:
        out[mod] = {
            "mean": z[f"{mod}.mean"],
            "std":  z[f"{mod}.std"],
        }
    return out
