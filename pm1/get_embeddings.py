"""Extract per-sample PM1 embeddings from a trained checkpoint.

Writes a `.pt` dict with per-modality mean-pooled tokens (`pool_embeddings`,
shape N x 3 x d_model), the CLS token when `use_cls` is on (`cls_token`, N x d_model), `sample_ids`,
and modality-availability masks; optionally per-token embeddings as .npy memmaps.

Example:
    uv run python -m pm1.get_embeddings --exp_id 1 --split test
"""
import logging
import os
from pathlib import Path
from typing import Optional

import numpy as np
import torch as t
import yaml
from dotenv import load_dotenv
from fire import Fire
from torch.utils.data import DataLoader
from tqdm import tqdm

from . import utils
from .fusion_model.data.fusion_collator import FusionCollator
from .fusion_model.data.fusion_dataset import FusionSplit, FusionStore, ModalityConfig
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


def main(
    exp_id: int,
    split: str = "all",
    ckpt_name: str = "best_model_pretraining.pt",
    batch_size: int = 128,
    num_workers: int = 4,
    output_path: Optional[str] = None,
    save_tokens: bool = False,
    token_output_dir: Optional[str] = None,
    seed: int = 42,
):
    """
    Extract pooled embeddings from a trained PM1 model for all samples.

    Args:
        exp_id: Experiment ID to load config and checkpoint from.
        split: Which data split to embed. One of "train", "val", "test", or "all".
        ckpt_name: Checkpoint filename under <exp_path>/checkpoints/.
        batch_size: Batch size for inference.
        num_workers: DataLoader workers.
        output_path: Where to save the embeddings .pt file.
                     Defaults to <exp_path>/embeddings_{split}.pt.
        save_tokens: If True, also save per-modality token embeddings as disk-backed
                     .npy memmaps instead of holding them all in RAM.
        token_output_dir: Directory for token memmap files. Defaults to
                          <output_path_stem>_tokens next to output_path.
        seed: Random seed.
    """
    utils.set_seed(seed)

    device = t.device("cuda" if t.cuda.is_available() else "cpu")
    log.info(f"[✓] Using device: {device}")

    # ========================= PATHS ========================= #
    out_root = os.environ.get("OUT_PATH", "./out")
    exp_path = Path(out_root) / f"exp_{exp_id}"
    if not exp_path.exists():
        raise RuntimeError(f"Experiment folder not found: {exp_path}")

    config_path = exp_path / "config.yaml"
    ckpt_path = exp_path / "checkpoints" / ckpt_name

    if not ckpt_path.exists():
        raise RuntimeError(f"Checkpoint not found: {ckpt_path}")

    if output_path is None:
        output_path = exp_path / f"embeddings_{split}.pt"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # ========================= CONFIG ========================= #
    log.info(f"[i] Loading config from: {config_path}")
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    train_cfg = cfg["training"]
    pm1_hyperparams = cfg["pm1"]
    log.info("[✓] Config ready.")

    # ========================= DATA ========================= #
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
        emb_load_mode="mmap",
        raw_load_mode="mmap",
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
        emb_load_mode="mmap",
        raw_load_mode="mmap",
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
        mask_mode=train_cfg["mask_mode"],
        emb_load_mode="mmap",
        raw_load_mode="mmap",
    )

    # Determine which splits to load into the store.
    # Always include "train" so we can use its stats to standardize.
    if split == "all":
        store_splits = None  # load everything from the pickle
    else:
        store_splits = list({split, "train"})

    store = FusionStore(
        sample_ids_path=os.environ["SAMPLE_IDS_PATH"],
        geno_cfg=geno_cfg,
        pheno_cfg=pheno_cfg,
        img_cfg=img_cfg,
        splits=store_splits,
        skip_raw_mods=["geno", "pheno", "img"],  # raw data not needed for inference
        ukb_only=train_cfg.get("ukb_only", False),
    )

    # Standardize all in-memory embeddings using train-split statistics.
    train_dataset = store.get_split(split="train", standardize=train_cfg.get("standardize_embeddings", True))
    if train_cfg.get("standardize_embeddings", True):
        train_standard_stats = train_dataset.get_standard_stats()
        log.info("[✓] Standardization applied.")
    else:
        train_standard_stats = None
        log.info("[i] Embedding standardization disabled.")

    # Build the inference dataset for the requested split(s).
    if split == "all":
        # Use all samples in the store regardless of split assignment.
        infer_dataset = FusionSplit(
            sample_ids=store.global_sample_ids,
            store=store,
            standardize=False,  # already standardized above
        )
    else:
        infer_dataset = store.get_split(split=split, standardize=False)

    log.info(f"Inference dataset: {len(infer_dataset)} samples.")

    pheno_categories = utils.build_pheno_categories(
        meta_path=os.environ["PHENO_DATA_PATH"],
        category_mapping_path=os.environ["PHENO_CATEGORY_MAPPING_PATH"],
    )

    infer_loader = DataLoader(
        infer_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
        collate_fn=FusionCollator(store),
    )
    log.info("[✓] Data loader ready.")

    # ========================= MODEL ========================= #
    mod_cfgs = [geno_cfg, pheno_cfg, img_cfg]
    pm1_cfg = PM1Config(
        mod_ids=[c.id for c in mod_cfgs],
        fusion_cfg=FusionConfig(
            modalities=[c.id for c in mod_cfgs],
            latent_dims={c.id: c.d_emb for c in mod_cfgs},
            seq_lens={c.id: c.seq_len for c in mod_cfgs},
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
            refine=pm1_hyperparams["img_decoder"]["refine"],
            refine_ch=pm1_hyperparams["img_decoder"]["refine_ch"],
            refine_blocks=pm1_hyperparams["img_decoder"]["refine_blocks"],
            seq_img=img_cfg.raw_seq_len,
            token_to_img_idx=img_cfg.seq_to_raw_seq_idx,
        ),
        emb_standard_stats=train_standard_stats,
    )
    model = PM1(cfg=pm1_cfg)
    model.to(device)

    log.info(f"[i] Loading checkpoint from: {ckpt_path}")
    state = t.load(ckpt_path, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
        state = state["state_dict"]
    state = utils.strip_module_prefix(state)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        log.warning(f"[PM1] Missing keys: {missing[:50]}{'...' if len(missing) > 50 else ''}")
    if unexpected:
        log.warning(f"[PM1] Unexpected keys: {unexpected[:50]}{'...' if len(unexpected) > 50 else ''}")
    log.info("[✓] Model ready.")

    # ========================= INFERENCE ========================= #
    MOD_ORDER = ["geno", "pheno", "img"]

    model.eval()
    amp_dtype = t.bfloat16 if t.cuda.is_bf16_supported() else t.float16
    use_amp = device.type == "cuda"

    # Pool + CLS are compact enough to collect in memory. Full token embeddings are
    # streamed to memmaps when requested because they can exceed 100 GB for all UKB.
    all_pool:      list[t.Tensor] = []  # (B, 3, d_model)
    all_cls:       list[t.Tensor] = []  # (B, d_model)
    all_mod_masks: list[t.Tensor] = []  # (B, 3)
    all_img_eye_available: list[t.Tensor] = []  # (B, raw_seq_img), usually left/right

    token_arrays: dict[str, np.memmap] = {}
    token_paths: dict[str, Path] = {}
    token_shapes: dict[str, tuple[int, int, int]] = {}
    token_write_pos = 0
    if save_tokens:
        token_dir = Path(token_output_dir) if token_output_dir is not None else output_path.parent / f"{output_path.stem}_tokens"
        token_dir.mkdir(parents=True, exist_ok=True)

        n_samples = len(infer_dataset)
        d_model = int(pm1_hyperparams["fusion_cfg"]["d_model"])
        token_shapes = {
            "geno": (n_samples, geno_cfg.seq_len, d_model),
            "pheno": (n_samples, pheno_cfg.seq_len, d_model),
            "img": (n_samples, img_cfg.seq_len, d_model),
        }
        for mod, shape in token_shapes.items():
            path = token_dir / f"{mod}_tokens.npy"
            token_paths[mod] = path
            token_arrays[mod] = np.lib.format.open_memmap(
                path,
                mode="w+",
                dtype=np.float32,
                shape=shape,
            )

        total_gb = sum(np.prod(shape) * np.dtype(np.float32).itemsize for shape in token_shapes.values()) / 1024**3
        log.info(f"[i] Saving token embeddings to {token_dir} ({total_gb:.1f} GiB float32 memmaps).")

    with t.no_grad():
        for batch in tqdm(infer_loader, desc="Extracting embeddings"):
            geno = batch["geno"]
            geno_emb = geno["emb"].to(device, non_blocking=True)
            geno_missing_mask = geno["missing_mask"].to(device, non_blocking=True)

            pheno = batch["pheno"]
            pheno_emb = pheno["emb"].to(device, non_blocking=True)
            pheno_missing_mask = pheno["missing_mask"].to(device, non_blocking=True)

            img = batch["img"]
            img_emb = img["emb"].to(device, non_blocking=True)
            img_missing_mask = img["missing_mask"].to(device, non_blocking=True)
            img_raw_missing_mask = img.get("raw_missing_mask")
            if img_raw_missing_mask is not None:
                img_raw_missing_mask = img_raw_missing_mask.to(device, non_blocking=True)

            B = geno_emb.size(0)
            zero_loss_mask = {
                "geno":  t.zeros((B, geno_cfg.seq_len),  dtype=t.bool, device=device),
                "pheno": t.zeros((B, pheno_cfg.seq_len), dtype=t.bool, device=device),
                "img":   t.zeros((B, img_cfg.seq_len),   dtype=t.bool, device=device),
            }

            with t.amp.autocast(device.type, enabled=use_amp, dtype=amp_dtype):
                model_out = model(
                    z={"geno": geno_emb, "pheno": pheno_emb, "img": img_emb},
                    loss_mask=zero_loss_mask,
                    data_mask={"geno": geno_missing_mask, "pheno": pheno_missing_mask, "img": img_missing_mask},
                    decode=False,
                    return_tokens=save_tokens,
                )
                if save_tokens:
                    _, z_pool, z_cls, z_tok = model_out
                else:
                    _, z_pool, z_cls = model_out
                    z_tok = None

            all_pool.append(t.stack([z_pool[m] for m in MOD_ORDER], dim=1).cpu().float())
            if z_cls is not None:
                all_cls.append(z_cls.cpu().float())
            if save_tokens:
                if z_tok is None:
                    raise RuntimeError("Expected token embeddings from model when save_tokens=True")
                batch_end = token_write_pos + B
                for mod in MOD_ORDER:
                    token_arrays[mod][token_write_pos:batch_end] = z_tok[mod].detach().cpu().float().numpy()
                token_write_pos = batch_end

            all_mod_masks.append(t.stack([
                (~geno_missing_mask).any(dim=1),
                (~pheno_missing_mask).any(dim=1),
                (~img_missing_mask).any(dim=1),
            ], dim=1).cpu())
            if img_raw_missing_mask is not None:
                img_eye_available = ~img_raw_missing_mask
            else:
                img_eye_available = ~utils.reduce_seq_mask_to_raw_seq(
                    img_missing_mask,
                    img_cfg.seq_to_raw_seq_idx,
                    int(img_cfg.raw_seq_len),
                    reduce="all",
                )
            all_img_eye_available.append(img_eye_available.cpu())

    pool_emb  = t.cat(all_pool,      dim=0)  # (N, 3, d_model)
    mod_mask  = t.cat(all_mod_masks, dim=0)  # (N, 3)
    img_eye_available = t.cat(all_img_eye_available, dim=0)  # (N, raw_seq_img)
    sample_ids = infer_dataset.sample_ids

    if save_tokens:
        expected = len(infer_dataset)
        if token_write_pos != expected:
            raise RuntimeError(f"Wrote {token_write_pos} token rows, expected {expected}")
        for arr in token_arrays.values():
            arr.flush()
        token_arrays.clear()

    out = {
        "pool_embeddings": pool_emb,   # (N, 3, d_model) — per-modality mean-pool tokens
        "embeddings":      pool_emb,   # backwards-compat alias
        "sample_ids":      sample_ids,
        "mod_order":       MOD_ORDER,
        "mod_available":   mod_mask,
        "img_eye_available": img_eye_available,
        "img_eye_order":    img_cfg.raw_seq_ids or img_cfg.seq_ids,
    }
    if all_cls:
        out["cls_token"] = t.cat(all_cls, dim=0)            # (N, d_model) — global cross-modal token
    if save_tokens:
        out["token_format"] = "npy_memmap"
        out["token_files"] = {mod: str(path) for mod, path in token_paths.items()}
        out["token_shapes"] = token_shapes
        out["token_dtype"] = "float32"

    log.info(f"[✓] Pool embeddings: {tuple(pool_emb.shape)}")
    if "cls_token" in out:
        log.info(f"[✓] CLS token: {tuple(out['cls_token'].shape)}")
    if save_tokens:
        log.info("[✓] Per-modality tokens saved as npy memmaps: "
                 f"geno:{token_shapes['geno']} pheno:{token_shapes['pheno']} img:{token_shapes['img']}")
    log.info(f"[✓] Samples with each modality: {mod_mask.sum(0).tolist()}")
    log.info(f"[✓] Image eye availability ({out['img_eye_order']}): {img_eye_available.sum(0).tolist()}")

    t.save(out, output_path)
    log.info(f"[✓] Saved to: {output_path}")


if __name__ == "__main__":
    Fire(main)
