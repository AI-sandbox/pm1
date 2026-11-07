import json
import logging
import os
import time
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np
import torch as t
import yaml
from dotenv import load_dotenv
from fire import Fire
from torch.utils.data import DataLoader
from tqdm import tqdm

from . import utils
from .fusion_model.data.fusion_collator import FusionCollator
from .fusion_model.data.fusion_dataset import FusionStore, ModalityConfig
from .fusion_model.model import (PM1, FusionConfig, GenoDecoderConfig,
                                 ImgDecoderConfig, PhenoDecoderConfig,
                                 PM1Config)
from .modalities.geno.model.pway_ae import PwayAEConfig

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

load_dotenv()

def get_benchmarks(
    mod: Literal["geno", "img", "pheno"],
) -> List[Dict]:
    """
    Each benchmark entry specifies:
      - name: label for metrics prefix
      - sources: modalities that are visible
      - target: modality being evaluated (predicted / scored)
      - mode: target modality masked via loss_mask; phenotype uses the target category token
    """
    if mod == "geno":
        # Want P->G and I->G
        return [
            {"name": "P->G", "sources": ["pheno"], "target": "geno"},
            {"name": "I->G", "sources": ["img"], "target": "geno"},
            {"name": "P+I->G", "sources": ["pheno", "img"], "target": "geno"},
        ]
    if mod == "img":
        # Want G->I and P->I
        return [
            {"name": "G->I", "sources": ["geno"], "target": "img"},
            {"name": "P->I", "sources": ["pheno"], "target": "img"},
            {"name": "G+P->I", "sources": ["geno", "pheno"], "target": "img"},
        ]
    if mod == "pheno":
        # Want I->P and G->P and P'->P
        return [
            {"name": "I->P", "sources": ["img"], "target": "pheno"},
            {"name": "G->P", "sources": ["geno"], "target": "pheno"},
            # P'->P: dataloader loads masked embeddings into P if target_id provided.
            {"name": "P'->P", "sources": ["masked_pheno"], "target": "pheno"},
            {"name": "I+G->P", "sources": ["img", "geno"], "target": "pheno"},
            {"name": "G+P'->P", "sources": ["geno", "masked_pheno"], "target": "pheno"},
            {"name": "I+P'->P", "sources": ["img", "masked_pheno"], "target": "pheno"},
            {"name": "I+G+P'->P", "sources": ["img", "geno", "masked_pheno"], "target": "pheno"},
        ]
    raise ValueError(f"Unknown tune_mod: {mod}")

def bootstrap_roc_auc_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    n_bootstrap: int = 1000,
    alpha: float = 0.95,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[float, float, float]:
    """Percentile bootstrap CI for ROC-AUC, stratified by class: each draw resamples
    positives and negatives separately (with replacement) to preserve the original
    class balance, avoiding degenerate single-class draws under label imbalance."""
    rng = rng or np.random.default_rng()
    auc = utils.safe_roc_auc(y_true, y_score)

    pos_idx = np.flatnonzero(y_true >= 0.5)
    neg_idx = np.flatnonzero(y_true < 0.5)
    n_pos, n_neg = len(pos_idx), len(neg_idx)
    if n_pos == 0 or n_neg == 0:
        return auc, float("nan"), float("nan")

    boot_aucs = np.empty(n_bootstrap, dtype=float)
    for b in range(n_bootstrap):
        idx = np.concatenate([
            pos_idx[rng.integers(0, n_pos, size=n_pos)],
            neg_idx[rng.integers(0, n_neg, size=n_neg)],
        ])
        boot_aucs[b] = utils.safe_roc_auc(y_true[idx], y_score[idx])
    boot_aucs = boot_aucs[~np.isnan(boot_aucs)]

    if boot_aucs.size == 0:
        return auc, float("nan"), float("nan")
    lo, hi = np.percentile(boot_aucs, [(1 - alpha) / 2 * 100, (1 + alpha) / 2 * 100])
    return auc, float(lo), float(hi)


@t.no_grad()
def evaluate(
    model: PM1, 
    data_loader: DataLoader, 
    mod_cfgs: List[ModalityConfig],
    device: t.device, 
    mod: Literal["geno", "pheno", "img"],
    target_idx: Optional[int],
    pheno_cat_idx: Optional[int],
    ptog_map: t.Tensor,
    use_amp: bool = True,
    pheno_is_binary: Optional[t.Tensor] = None,
    ci: bool = False,
    n_bootstrap: int = 1000,
    seed: int = 42,
    geno_cw: Optional[t.Tensor] = None,
):
    """Run evaluation on a dataset and return metrics."""
    model.eval()
    amp_dtype = t.bfloat16 if t.cuda.is_bf16_supported() else t.float16
    use_amp = (device.type == "cuda") and use_amp

    geno_cfg, pheno_cfg, img_cfg = mod_cfgs

    benches = get_benchmarks(mod)
    all_results: Dict[str, Dict[str, float]] = {}
    bootstrap_rng = np.random.default_rng(seed) if ci else None

    ptog_map = ptog_map.to(device=device, dtype=t.bool)

    for bench in benches:
        name = bench["name"]
        sources = bench["sources"]
        target = bench["target"]

        always_mask_geno = ("geno" not in sources) or ("geno" == target)
        pheno_visible = ("pheno" in sources) or ("masked_pheno" in sources)
        if target == "pheno":
            # pheno target: mask it unless P' is provided as source
            always_mask_pheno = ("masked_pheno" not in sources)
        else:
            # pheno not target: mask if not visible
            always_mask_pheno = (not pheno_visible)
        always_mask_img = ("img" not in sources) or ("img" == target)

        counts = utils.init_counts(mods=target, device=device, approx_rocauc=False)
        pheno_pred_cpu: list[t.Tensor] = []   # sigmoid(pred_logits) with no covariate
        pheno_fused_cpu: list[t.Tensor] = []  # sigmoid(covar + pred_logits)
        pheno_labels_cpu: list[t.Tensor] = []

        it = tqdm(data_loader, desc=f"Eval {name}") if utils.get_rank() == 0 else data_loader
        for batch in it:
            geno = batch["geno"]
            geno_emb = geno["emb"].to(device, non_blocking=True)
            geno_missing_mask = geno["missing_mask"].to(device, non_blocking=True)
            geno_loss_mask = utils.sample_loss_mask(geno_cfg, geno_missing_mask, always_mask=always_mask_geno, always_present=not always_mask_geno)

            pheno = batch["pheno"]
            pheno_emb = pheno["emb"].to(device, non_blocking=True)
            pheno_missing_mask_raw = pheno["missing_mask"].to(device, non_blocking=True)
            pheno_missing_mask = pheno_missing_mask_raw
            pheno_loss_mask = utils.sample_loss_mask(pheno_cfg, pheno_missing_mask, always_mask=always_mask_pheno, always_present=not always_mask_pheno) # never always mask because using masked embeddings in case tune_mod == "pheno"

            img = batch["img"]
            img_emb = img["emb"].to(device, non_blocking=True)
            img_missing_mask = img["missing_mask"].to(device, non_blocking=True)
            img_loss_mask = utils.sample_loss_mask(img_cfg, img_missing_mask, always_mask=always_mask_img, always_present=not always_mask_img)
            img_raw_missing_mask = img.get("raw_missing_mask")
            if img_raw_missing_mask is not None:
                img_raw_missing_mask = img_raw_missing_mask.to(device, non_blocking=True)
            img_label_mask = utils.reduce_seq_mask_to_raw_seq(
                img_loss_mask,
                img_cfg.seq_to_raw_seq_idx,
                int(img_cfg.raw_seq_len),
                reduce="any",
            )
            if img_raw_missing_mask is not None:
                img_label_mask = img_label_mask & ~img_raw_missing_mask

            use_return_tokens = target == "pheno" and pheno_cat_idx is not None
            with t.amp.autocast(device.type, enabled=use_amp, dtype=amp_dtype):
                model_out = model(
                    z={"geno": geno_emb, "pheno": pheno_emb, "img": img_emb},
                    loss_mask={"geno": geno_loss_mask, "pheno": pheno_loss_mask, "img": img_loss_mask},
                    data_mask={"geno": geno_missing_mask, "pheno": pheno_missing_mask, "img": img_missing_mask},
                    # Pheno fine-tuning trains the head on the target category token.
                    decode=(target != "pheno"),
                    return_tokens=use_return_tokens,
                )
                if use_return_tokens:
                    logits, _, _, z_tok = model_out
                    base_model = model.module if hasattr(model, "module") else model
                    pred_logits = base_model.head(z_tok["pheno"][:, pheno_cat_idx, :])
                else:
                    logits, _, pred_logits = model_out

            # get labels
            if target == "geno":
                labels = geno["raw"].to(device, non_blocking=True)
                
                ptog_map = t.as_tensor(geno_cfg.ptog_map, device=geno_loss_mask.device, dtype=t.bool)
                gene_loss_mask = ((geno_loss_mask.float() @ ptog_map.float()) > 0)
                
                gene_raw_mask = geno["raw_mask"].to(device, non_blocking=True)
                label_mask = gene_loss_mask.unsqueeze(-1) & gene_raw_mask
            elif target == "pheno":
                labels = pheno["raw"].to(device, non_blocking=True)
                labels = labels[:, :, target_idx]  # [B, 1, 1]

                pheno_isna_mask = pheno["isna_mask"].to(device, non_blocking=True)
                pheno_isna_mask = pheno_isna_mask[:, :, target_idx]  # [B, 1, 1]

                # The phenotype head outputs one scalar per sample. Mask is [B, 1, 1].
                if not always_mask_pheno:
                    # P' is visible source: only include samples with pheno embeddings present.
                    pheno_present = (~pheno_missing_mask_raw).any(dim=1, keepdim=True).unsqueeze(-1)  # [B, 1, 1]
                    label_mask = pheno_present & (~pheno_isna_mask)
                else:
                    label_mask = ~pheno_isna_mask  # [B, 1, 1]

                # Evaluate against original labels via fused probability
                raw_covar = pheno.get("covar")
                if raw_covar is not None:
                    pheno_covar = raw_covar.to(device, non_blocking=True)
                    covar_logit = t.logit(pheno_covar[:, :, target_idx].float().clamp(1e-7, 1 - 1e-7))
                    pheno_eval_logit = covar_logit + pred_logits.unsqueeze(1)
                else:
                    pheno_eval_logit = pred_logits.unsqueeze(1)
            else: # img
                labels = img["raw"].to(device, non_blocking=True)
                label_mask = img_label_mask

            # make sure to only evaluate when all source modalities present
            B = geno_emb.shape[0]
            eligible = t.ones((B,), dtype=t.bool, device=device)
            for s in [("pheno" if s == "masked_pheno" else s) for s in sources]:
                dm = {"geno": geno_missing_mask, "pheno": pheno_missing_mask_raw, "img": img_missing_mask}[s]
                eligible &= (~dm).all(dim=1)

            if label_mask.ndim == 2:
                label_mask = label_mask & eligible[:, None]
            elif label_mask.ndim == 3:
                label_mask = label_mask & eligible[:, None, None]

            counts = utils.update_counts(
                counts=counts,
                logits=logits[target] if target != "pheno" else pheno_eval_logit,
                labels=labels,
                loss_mask=label_mask,
                mod=target,
                is_bin=pheno_is_binary,
                approx_rocauc=False
            )

            if target == "pheno" and label_mask.any():
                pheno_pred_cpu.append(t.sigmoid(pred_logits.unsqueeze(1).float())[label_mask].cpu())
                pheno_fused_cpu.append(t.sigmoid(pheno_eval_logit.float())[label_mask].cpu())
                pheno_labels_cpu.append(labels.float()[label_mask].cpu())

        bench_metrics = utils.compute_metrics(counts, mods=target, prefix="test", approx_rocauc=False, geno_cw=geno_cw)

        if target == "pheno":
            # Keep pheno metrics aligned with explicit prediction heads.
            fused_acc = bench_metrics.pop("test/pheno/bin_acc_masked", None)
            if fused_acc is not None:
                bench_metrics["test/pheno/covar_pred_acc"] = fused_acc
            bench_metrics.pop("test/pheno/bin_rocauc_masked", None)

        if target == "pheno" and pheno_labels_cpu:
            all_y = t.cat(pheno_labels_cpu).numpy()
            pred_scores = t.cat(pheno_pred_cpu).numpy()
            fused_scores = t.cat(pheno_fused_cpu).numpy()
            all_y_bin = all_y >= 0.5

            bench_metrics["test/pheno/pred_only_rocauc"] = utils.safe_roc_auc(all_y, pred_scores)
            bench_metrics["test/pheno/covar_pred_rocauc"] = utils.safe_roc_auc(all_y, fused_scores)

            if ci:
                _, pred_lo, pred_hi = bootstrap_roc_auc_ci(
                    all_y, pred_scores, n_bootstrap=n_bootstrap, rng=bootstrap_rng
                )
                _, fused_lo, fused_hi = bootstrap_roc_auc_ci(
                    all_y, fused_scores, n_bootstrap=n_bootstrap, rng=bootstrap_rng
                )
                bench_metrics["test/pheno/pred_only_rocauc_ci_lo"] = pred_lo
                bench_metrics["test/pheno/pred_only_rocauc_ci_hi"] = pred_hi
                bench_metrics["test/pheno/covar_pred_rocauc_ci_lo"] = fused_lo
                bench_metrics["test/pheno/covar_pred_rocauc_ci_hi"] = fused_hi

            if "test/pheno/covar_pred_acc" not in bench_metrics:
                bench_metrics["test/pheno/covar_pred_acc"] = float(
                    ((fused_scores >= 0.5) == all_y_bin).mean()
                )

        all_results[name] = bench_metrics

    return all_results

def main(
    exp_id: int,
    mod: Literal["geno", "img", "pheno"],
    pheno_id: Optional[str] = None,
    ft_id: Optional[str] = None,
    split: str = "test",
    checkpoint: str | Path | None = None,
    batch_size: int | None = None,
    load_mode: Literal["tensor", "mmap"] = "mmap",
    seed: int = 42,
    ci: bool = False,
    n_bootstrap: int = 1000,
):
    utils.set_seed(seed)

    device = t.device("cuda" if t.cuda.is_available() else "cpu")
    log.info(f"[✓] Using device: {device}")

    # ========================= CONFIG ========================= #
    out_root = os.environ.get("OUT_PATH", "./out")
    exp_path = Path(out_root) / f"exp_{exp_id}"
    if not exp_path.exists():
        raise RuntimeError(f"Experiment folder not found: {exp_path}")
    
    config_path = exp_path / "config.yaml"
    log.info(f"[i] Loading config from: {config_path}")
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    train_cfg = cfg["training"]
    pm1_hyperparams = cfg["pm1"]

    ft_id = pheno_id + f"_{ft_id}" if ft_id is not None else ""
    if checkpoint is None:
        checkpoint = exp_path / "checkpoints" / f"best_model_ft_pheno_{ft_id}.pt"
    checkpoint = Path(checkpoint)
    if not checkpoint.exists():
        raise RuntimeError(f"Checkpoint not found: {checkpoint}")

    # ========================= LOAD DATA ========================= #
    log.info(f"[i] Loading {split} data...")
    ini = time.perf_counter()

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
        emb_load_mode=load_mode,
        raw_load_mode=load_mode,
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
        emb_load_mode=load_mode,
        raw_load_mode=load_mode,
        mask_mode=train_cfg["mask_mode"],
        target_id=pheno_id,  # for P'->P: dataloader loads masked embeddings for that phenotype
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
        emb_load_mode=load_mode,
        raw_load_mode=load_mode,
        mask_mode=train_cfg["mask_mode"],
    )

    store = FusionStore(
        sample_ids_path=os.environ["SAMPLE_IDS_PATH"],
        geno_cfg=geno_cfg,
        pheno_cfg=pheno_cfg,
        img_cfg=img_cfg,
        splits=[split],
        skip_raw_mods=[m for m in ["geno", "pheno", "img"] if m != mod],
        ukb_only=train_cfg.get("ukb_only", False),
    )
    dataset = store.get_split(split=split, standardize=train_cfg.get("standardize_embeddings", True))

    if train_cfg.get("standardize_embeddings", True):
        stats_path = Path(exp_path) / f"standard_stats_ft_{ft_id}.npz"
        train_standard_stats = utils.load_standard_stats(stats_path)
    else:
        train_standard_stats = None

    loader_batch_size = batch_size or train_cfg["loader_batch_size"]
    data_loader = DataLoader(
        dataset,
        batch_size=loader_batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=1,
        collate_fn=FusionCollator(store)
    )

    elapsed = time.perf_counter() - ini
    log.info(f"[✓] Loaded {len(dataset)} samples in {elapsed:.2f}s")

    ptog_map = t.as_tensor(geno_cfg.ptog_map, dtype=t.bool)
    geno_cw = t.tensor(train_cfg["geno_abs_class_weights"], dtype=t.float32, device=device)

    pheno_is_binary = None
    target_idx = None
    if mod == "pheno":
        if pheno_id is None:
            raise ValueError("tune_mod=pheno requires --pheno_id (fine-tuned per phenotype).")
        pheno_is_binary, _, _, target_idx = utils.load_pheno_meta_data(os.environ["PHENO_DATA_PATH"], device, target_ids=pheno_id)

    pheno_categories = utils.build_pheno_categories(
        meta_path=os.environ["PHENO_DATA_PATH"],
        category_mapping_path=os.environ["PHENO_CATEGORY_MAPPING_PATH"],
    )
    pheno_cat_idx = None
    if mod == "pheno" and target_idx is not None:
        target_raw_idx = int(target_idx.item()) if hasattr(target_idx, "item") else int(target_idx)
        for i, cat in enumerate(pheno_categories):
            if target_raw_idx in cat["source_indices"]:
                pheno_cat_idx = i
                break
        if pheno_cat_idx is None:
            raise RuntimeError(f"Could not find phenotype category for pheno_id={pheno_id}")
        log.info(f"[i] Using category token #{pheno_cat_idx} ({pheno_categories[pheno_cat_idx]['slug']!r}) for pheno evaluation.")

    # ========================= LOAD MODEL ========================= #
    log.info("[i] Building model...")
    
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
    model = PM1(cfg=pm1_cfg)
    model.to(device)

    # Load checkpoint
    log.info(f"[i] Loading fine-tuned checkpoint: {checkpoint}")
    state = t.load(checkpoint, map_location="cpu")
    # fine-tune script saves raw state_dict; handle wrapped formats + strip module prefix if needed
    if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
        state = state["state_dict"]
    state = utils.strip_module_prefix(state)

    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        log.warning(f"Missing keys (first 50): {missing[:50]}{'...' if len(missing) > 50 else ''}")
    if unexpected:
        log.warning(f"Unexpected keys (first 50): {unexpected[:50]}{'...' if len(unexpected) > 50 else ''}")
    log.info("[✓] Model loaded")

    # ========================= EVALUATE ========================= #
    log.info(f"[i] Running fine-tune evaluation ({mod}) benchmarks on {split} split...")
    results = evaluate(
        model=model,
        data_loader=data_loader,
        mod_cfgs=mod_cfgs,
        device=device,
        mod=mod,
        target_idx=target_idx,
        pheno_cat_idx=pheno_cat_idx,
        ptog_map=ptog_map,
        use_amp=train_cfg.get("use_amp", True),
        pheno_is_binary=pheno_is_binary,
        ci=ci,
        n_bootstrap=n_bootstrap,
        seed=seed,
        geno_cw=geno_cw,
    )

    elapsed = time.perf_counter() - ini
    log.info(f"[✓] Evaluation completed in {elapsed:.2f}s")

    print("\n" + "=" * 80)
    print(f"FT EVAL RESULTS | exp={exp_id} | split={split} | tune_mod={mod} | ft_id={ft_id}")
    print("=" * 80)
    for name, mets in results.items():
        print(f"\n--- {name} ---")
        for k, v in sorted(mets.items()):
            if isinstance(v, float) and np.isnan(v):
                continue
            print(f"{k:40s} {v:.6f}" if isinstance(v, float) else f"{k:40s} {v}")

    # Save JSON
    output_file = exp_path / f"metrics_ft_{ft_id}_{split}.json"
    output_file = Path(output_file)

    out = {}
    for name, mets in results.items():
        out[name] = {k: v for k, v in mets.items() if not (isinstance(v, float) and np.isnan(v))}

    with open(output_file, "w") as f:
        json.dump(out, f, indent=2)
    log.info(f"[✓] Saved metrics → {output_file}")


if __name__ == "__main__":
    Fire(main)
