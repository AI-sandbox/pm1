"""Extract per-pathway embeddings from a trained pathway autoencoder (input to PM1).

Paper run (exp202):
    uv run python -m pm1.modalities.geno.training.get_embeddings \
        --exp_id 202 --model_type ae \
        --pway_path /path/to/all_significant_pathways.tsv \
        --gene_data_path /path/to/raw_gene_data.pkl \
        --ckpt_base_dir /path/to/geno_ckpts

Reads <ckpt_base_dir>/exp<exp_id>/{best_ckpt.pt, config.yaml} and env var SAMPLE_IDS_PATH
(pickle with ``{split}_sample_ids`` arrays of ``"ukb_<IID>"`` strings). Samples are processed in
``splits`` order (train, val, test) and the encoder mean (``mu_p``; ``z_p`` for "ae") is stored.

Writes to <ckpt_base_dir>/exp<exp_id>/:
    pway_embeddings[_<out_tag>].npy  raw (headerless) np.memmap, float16, shape (N, P, d_zp), C order
    pway_emb_data[_<out_tag>].pkl    {"sample_ids", "data_path", "shape", "dtype", "load_mode",
                                      "standardized", "train_mu", "train_std", "pways"}
Point PM1's GENO_EMBEDDINGS_PATH at the .pkl. The paper used standardize=False.
"""
import os
import pickle
from pathlib import Path
from typing import List, Literal

import numpy as np
import torch as t
import yaml
from dotenv import load_dotenv
from fire import Fire
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..data import PwayDataset
from ..model import PwayAE, PwayAEConfig

load_dotenv()


def main(
    exp_id: int,
    pway_path: str,
    gene_data_path: str,
    ckpt_base_dir: str,
    model_type: Literal["ae", "vae"] = "ae",
    standardize: bool = False,
    splits: List[Literal["train", "val", "test"]] = ["train", "val", "test"],
    seed: int = 42,
    eps: float = 1e-6,
    batch_size: int = 16,
    std_chunk: int = 8_192,
    out_tag: str | None = None,
):
    """
    Args:
        exp_id: run id; reads/writes <ckpt_base_dir>/exp<exp_id>/.
        pway_path: pathway TSV used for training (defines pathway order of the output).
        gene_data_path: raw_gene_data.pkl from ``pm1.modalities.geno.data.gene_to_snps``.
        ckpt_base_dir: checkpoint root used by train_pathways.
        model_type: "ae" (paper) or "vae"; must match the trained model.
        standardize: standardize embeddings in place with train-split mean/std per latent dim.
        splits: sample-id splits to embed (need "train" for train_mu/train_std).
        out_tag: optional suffix for the output files.
    """
    # Set seed for reproducibility
    t.manual_seed(seed)
    if t.cuda.is_available():
        t.cuda.manual_seed_all(seed)

    assert model_type in ("vae", "ae"), \
        f"Unknown model_type: {model_type}. Must be one of: ae, vae"
    ckpt_base_dir = Path(ckpt_base_dir)
    ckpt_dir = ckpt_base_dir / f"exp{exp_id}"
    ckpt_dir = Path(ckpt_dir)
    ckpt_path = ckpt_dir / "best_ckpt.pt"
    ckpt_cfg_path = ckpt_dir / "config.yaml"
    suffix = f"_{out_tag}" if out_tag else ""
    out_emb_path = ckpt_dir / f"pway_emb_data{suffix}.pkl"

    # Load config
    with open(ckpt_cfg_path, "r") as f:
        cfg = yaml.safe_load(f)
    train_cfg = cfg["training"]
    model_cfg = cfg["model"]

    device = t.device("cuda" if t.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load sample IDs
    print("Loading sample_ids...")
    sample_ids_path = os.environ["SAMPLE_IDS_PATH"]
    with open(sample_ids_path, "rb") as f:
        data = pickle.load(f)

    inf_sids: List[str] = []
    split_ranges: dict[str, tuple[int, int]] = {}
    cur = 0
    for split in splits:
        sids = list(data[f"{split}_sample_ids"])
        inf_sids.extend(sids)
        split_ranges[split] = (cur, cur + len(sids))
        cur += len(sids)

    has_train = "train" in split_ranges
    if not has_train and standardize:
        raise ValueError("Need 'train' in splits to standardize on train.")

    train_start, train_end = split_ranges["train"] if has_train else (0, 0)

    # Load datasets
    print("Loading data...")
    ds = PwayDataset(
        sample_ids=inf_sids,
        max_seq=model_cfg["d_g"],
        pway_path=pway_path,
        gene_data_path=gene_data_path,
    )
    # get positional data
    snp_pos = ds.get_snp_pos()
    snp_pos = snp_pos.to(device)

    p2g_map = t.from_numpy(ds.get_ptogmap())

    dl = DataLoader(
        ds, 
        batch_size=batch_size, 
        num_workers=train_cfg["num_workers"], 
        prefetch_factor=train_cfg["prefetch_factor"],
        persistent_workers=True,
        shuffle=False,
        pin_memory=True,
        collate_fn=ds.get_collate_fn()
    )

    # Loading model
    print(f"Loading model (type={model_type}) from checkpoint {ckpt_path}...")
    pway_cfg = PwayAEConfig(**model_cfg)
    if model_type == "vae":
        model = PwayAE(cfg=pway_cfg, p2g_map=p2g_map, mode="vae")
    elif model_type == "ae":
        model = PwayAE(cfg=pway_cfg, p2g_map=p2g_map, mode="ae")
    model = t.compile(model, mode="reduce-overhead")
    state = t.load(ckpt_path, map_location=device)
    missing, unexpected = model.load_state_dict(state['model_state_dict'], strict=False)
    if missing:
        print(f"Missing keys: {missing}")
    if unexpected:
        print(f"Unexpected keys: {unexpected}")

    model.to(device)
    model.eval()
    
    # get mmap fro emb data
    emb_path = ckpt_dir / f"pway_embeddings{suffix}.npy"
    P = ds.P
    N = len(ds)
    D = model.cfg.d_zp
    emb_shape = (N, P, D)
    emb = np.memmap(
        emb_path,
        dtype=np.float16,
        mode='w+',
        shape=emb_shape,
        order="C",
    )

    # init running variable for standardizing
    zp_sum = t.zeros((D), dtype=t.float64)
    zp_sumsq = t.zeros((D), dtype=t.float64)
    n_train_seen = 0

    it = tqdm(dl, desc="Inference")
    with t.no_grad():
        for i, batch in enumerate(it):
            sidx = batch_size * i
            eidx = min(batch_size * (i + 1), len(ds))

            x, mask = batch
            x = x.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)

            z_p, stats = model.encode(x, snp_pos, mask)

            # vae has mu_p in stats; ae mode uses z_p directly
            mu_p = stats.get("mu_p", z_p)
            
            batch_emb = mu_p.cpu().numpy().astype(np.float16, copy=False)
            emb[sidx:eidx] = batch_emb

            if has_train:
                batch_global = t.arange(sidx, eidx, device=device)
                train_mask = (batch_global >= train_start) & (batch_global < train_end)
                if train_mask.any():
                    zpt = mu_p[train_mask].detach().to("cpu", dtype=t.float64)  # [b_train, P, D]
                    zp_sum += zpt.sum(dim=(0, 1))
                    zp_sumsq += (zpt * zpt).sum(dim=(0, 1))
                    n_train_seen += int(zpt.shape[0] * zpt.shape[1])

    emb.flush()

    if has_train:
        Ntr = n_train_seen
        mu = (zp_sum / Ntr).to(t.float32)
        var = (zp_sumsq / Ntr - (zp_sum / Ntr) * (zp_sum / Ntr)).to(t.float32)
        std = var.clamp_min(eps).sqrt()
    else:
        mu = std = None

    if standardize:
        print(f"Standardizing embeddings in-place using TRAIN stats (n_train={Ntr})...")
        mu_np = mu.numpy().astype(np.float16, copy=False)
        std_np = std.numpy().astype(np.float16, copy=False)

        for s in tqdm(range(0, N, std_chunk), desc="Standardize"):
            e = min(s + std_chunk, N)
            chunk = np.array(emb[s:e, :, :], dtype=np.float32, copy=True)  # [P, chunk, D]
            chunk -= mu_np[None, None , :].astype(np.float32)
            chunk /= std_np[None, None, :].astype(np.float32)
            emb[s:e, :, :] = chunk.astype(np.float16)

        emb.flush()

    with open(out_emb_path, "wb") as f:
        pickle.dump({
            "sample_ids": ds.sids,
            "data_path": str(emb_path),
            "shape": emb_shape,
            "dtype": "float16",
            "load_mode": "mmap",
            "standardized": standardize,
            "train_mu": mu.numpy().astype(np.float16, copy=False) if mu is not None else None,
            "train_std": std.numpy().astype(np.float16, copy=False) if std is not None else None,
            "pways": ds.pways
        }, f)
    
    print(f"[✓] Finished Inference. Output embeddings saved to: {out_emb_path}")


if __name__ == "__main__":

    Fire(main)
