"""Extract RETFound image embeddings (optionally LoRA-adapted) from a folder of retina images.

Load a RETFound checkpoint (MAE or DINOv2) from Hugging Face, optionally apply PEFT LoRA
adapters (from ``ukb_adapt_pretrain``) or a merged checkpoint, run the encoder on a retina
image folder, and pickle the embeddings. Supports left/right/both-eye handling.

Input layout (``--data-path``):
    <data-path>/phenotypes.csv              # must contain an ``image_id`` column
    <data-path>/<image_id>[.png]            # one PNG per image_id
``image_id`` must be ``{dataset}_{left|right}_{sample_id}[.png]`` (exactly two underscores,
e.g. ``ukb_left_1000171.png``); the per-sample key is ``{dataset}_{sample_id}``. Images are resized
(bilinear) + center-cropped to 224 and ImageNet-normalized.

Outputs are written next to the data folder (in ``dirname(--data-path)``):
  * ``--token-pool-grid 1``: ``retinas_embeddings_{model}{suffix}_{side}.pkl`` with
    ``{"sample_ids": (N,) object array, "data": (N, D) or (N, 2D) tensor}``.
  * ``--token-pool-grid G > 1``: one pickle per token,
    ``retinas_embeddings_{model}{suffix}_grid{G}_{eye}_r{RR}c{CC}.pkl``, each with
    ``{"sample_ids": (N,) object array, "data": (N, 1024) float16}``; tokens are the
    G x G adaptive-average-pooled patch tokens (+ final norm) of each eye.
  ``{suffix}`` is ``lora_adapted_<basename of --lora-adapter-dir>`` (or
  ``merged_adapted_<basename of --merged-checkpoint>``) and ``{side}`` is
  ``left``/``right``/``combined``.

PM1's image embeddings (32 tokens, left/right x r00c00..r03c03) were produced with the
LoRA-adapted MAE and ``--token-pool-grid 4``, run once per eye so that each eye keeps all
samples with that eye (``--side both`` keeps only samples with both eyes). Point
``IMG_EMBEDDINGS_PATH`` at the per-token template, e.g.
``<parent>/retinas_embeddings_maelora_adapted_lora_full_mae_adapters_final_grid4_{}.pkl``.

Example (from the repo root):
    uv run --with peft --with timm --with datasets --with huggingface-hub \\
        python -m pm1.modalities.img.encoder.img_to_emb \\
        --data-path /path/to/retinas \\
        --lora-adapter-dir ukb_adapt_output/<run>/lora_full_mae_adapters_final \\
        --token-pool-grid 4 --side left
    # ...then the same command with --side right

Downloads ``YukunZhou/RETFound_mae_natureCFP`` (or ``YukunZhou/RETFound_dinov2_meh``) from
the Hugging Face Hub; set ``HF_TOKEN`` in ``.env`` if the repo requires authentication.
"""

import os
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm.auto import tqdm
from huggingface_hub import hf_hub_download
import pickle
from dotenv import load_dotenv

from peft import PeftModel
from pm1.modalities.img.encoder.retfound import models_vit as models
from pm1.modalities.img.utils.dataloader import get_dataloader
from pm1.modalities.img.encoder.token_pooling import (
    encode_retina_tokens,
    eye_token_names,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract embeddings from RETFound models (dinov2 or mae), optionally with LoRA adapters."
    )
    parser.add_argument(
        "--model", "-m",
        choices=["dinov2", "mae"],
        default="mae",
        help="Which RETFound model to use: 'dinov2' or 'mae'."
    )
    parser.add_argument(
        "--data-path", "-d",
        required=True,
        help="Path to folder of retina images (with phenotypes.csv)."
    )
    parser.add_argument(
        "--batch-size", "-b",
        type=int,
        default=512,
        help="Batch size for DataLoader."
    )
    parser.add_argument(
        "--workers", "-w",
        type=int,
        default=8,
        help="Number of DataLoader workers."
    )
    parser.add_argument(
        "--side", "-s",
        choices=["right", "left", "both"],
        default="both",
        help="Which eye side to process: 'right', 'left', or 'both'."
    )
    parser.add_argument(
        "--lora-adapter-dir",
        type=str,
        default=None,
        help="(optional) path to a PEFT LoRA adapter folder from `save_pretrained()`."
    )
    parser.add_argument(
        "--merged-checkpoint",
        type=str,
        default=None,
        help="(optional) path to a fully merged .pth checkpoint (from `merge_and_unload()`)."
    )
    parser.add_argument(
        "--token-pool-grid",
        type=int,
        default=1,
        help="Spatial token grid per eye after patch compression. 1 keeps one token per eye; 4 gives 16 tokens per eye.",
    )
    return parser.parse_args()


def prepare_model(model_choice, chkpt_path, device, args):
    # Load base RETFound model
    torch.serialization.add_safe_globals([argparse.Namespace])
    if model_choice == "mae":
        arch = 'vit_large_patch16'
        ckpt = torch.load(chkpt_path, map_location='cpu', weights_only=True)
        m = models.RETFound_mae(
            img_size=224,
            num_classes=5,
            drop_path_rate=0,
            global_pool=True,
        )
        m.load_state_dict(ckpt['model'], strict=False)
    else:
        arch = 'dinov2_large'
        ckpt = torch.load(chkpt_path, map_location='cpu', weights_only=True)
        m = models.RETFound_dinov2(
            num_classes=5,
            drop_path_rate=0,
            args=None,
        )
        m.load_state_dict(ckpt['teacher'], strict=False)

    # Move to device and use channels_last for efficiency
    m = m.to(device)
    m = m.to(memory_format=torch.channels_last)

    # Optionally load LoRA adapters
    if args.lora_adapter_dir:
        # stitches in your LoRA adapters without merging
        m = PeftModel.from_pretrained(m, args.lora_adapter_dir)
        m = m.to(device)
    # Or, optionally load a merged checkpoint
    elif args.merged_checkpoint:
        sd = torch.load(args.merged_checkpoint, map_location='cpu')
        m.load_state_dict(sd, strict=False)
        m = m.to(device)

    m.eval()
    if args.token_pool_grid == 1:
        m = torch.compile(m)
    return m, arch


def parse_image_id(iid: str) -> tuple[str, str, str, str]:
    dataset, eye, sample_id = iid.split("_")
    sample_id = sample_id.split(".")[0]
    key = f"{dataset}_{sample_id}"
    return dataset, eye.lower(), sample_id, key


def build_sample_key_order(data_path: str, side: str) -> list[str]:
    df = pd.read_csv(f"{data_path}/phenotypes.csv", low_memory=False)
    left_keys: set[str] = set()
    right_keys: set[str] = set()
    side_keys: dict[str, set[str]] = {"left": set(), "right": set()}

    for iid in df["image_id"].astype(str):
        _, eye, _, key = parse_image_id(iid)
        if eye in side_keys:
            side_keys[eye].add(key)
        if eye == "left":
            left_keys.add(key)
        elif eye == "right":
            right_keys.add(key)

    if side == "both":
        return sorted(left_keys & right_keys)
    return sorted(side_keys[side])


def init_token_memmaps(
    output_template: str,
    token_names: list[str],
    *,
    n_samples: int,
    emb_dim: int,
) -> tuple[dict[str, Path], dict[str, np.memmap], dict[str, np.ndarray]]:
    temp_paths: dict[str, Path] = {}
    memmaps: dict[str, np.memmap] = {}
    written: dict[str, np.ndarray] = {}

    template_path = Path(output_template)
    for token_name in token_names:
        token_path = Path(output_template.format(token_name))
        temp_path = token_path.with_suffix(token_path.suffix + ".tmp")
        temp_paths[token_name] = temp_path
        memmaps[token_name] = np.memmap(
            temp_path,
            mode="w+",
            dtype=np.float16,
            shape=(n_samples, emb_dim),
        )
        written[token_name] = np.zeros((n_samples,), dtype=bool)
    return temp_paths, memmaps, written


def main():
    load_dotenv()
    args = parse_args()

    # choose checkpoint repo & filename
    if args.model == "mae":
        repo_id = "YukunZhou/RETFound_mae_natureCFP"
        filename = "RETFound_mae_natureCFP.pth"
    else:
        repo_id = "YukunZhou/RETFound_dinov2_meh"
        filename = "RETFound_dinov2_meh.pth"

    # download checkpoint
    chkpt_path = hf_hub_download(repo_id=repo_id, filename=filename)

    # prepare paths
    data_path = args.data_path
    base_dir = os.path.dirname(data_path)
    side_str = args.side if args.side != "both" else "combined"
    model_suffix = ""
    if args.lora_adapter_dir:
        model_suffix = f"lora_adapted_{os.path.basename(args.lora_adapter_dir)}"
    elif args.merged_checkpoint:
        model_suffix = f"merged_adapted_{os.path.basename(args.merged_checkpoint)}"
    if args.token_pool_grid == 1:
        output_file = os.path.join(base_dir, f"retinas_embeddings_{args.model}{model_suffix}_{side_str}.pkl")
    else:
        output_file = os.path.join(
            base_dir,
            f"retinas_embeddings_{args.model}{model_suffix}_grid{args.token_pool_grid}" + "_{}.pkl",
        )

    # dataloader
    loader, _ = get_dataloader(
        args.data_path,
        conditions_type=None,
        batch_size=args.batch_size,
        resolution=224,
        dataloader_num_workers=args.workers,
        shuffle=False,
    )

    # model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, arch = prepare_model(args.model, chkpt_path, device, args)

    # we'll accumulate embeddings here
    embeddings = {} if args.token_pool_grid == 1 else None
    sample_info = {} if args.token_pool_grid == 1 else None
    token_names = None
    sample_ids = None
    sample_index = None
    token_temp_paths = None
    token_memmaps = None
    token_written = None

    if args.token_pool_grid > 1:
        eye_order = ["left", "right"] if args.side == "both" else [args.side]
        token_names = eye_token_names(eye_order, pool_grid=args.token_pool_grid)
        sample_ids = np.asarray(build_sample_key_order(args.data_path, args.side), dtype=object)
        if len(sample_ids) == 0:
            print(f"No samples found with {args.side} eye(s)!")
            return
        sample_index = {sid: idx for idx, sid in enumerate(sample_ids)}

    # inference & accumulate
    with torch.inference_mode():
        for batch in tqdm(loader, desc="Embedding batches"):
            iids, imgs = batch["image_id"], batch["image"].to(device, memory_format=torch.channels_last)
            if args.token_pool_grid == 1:
                feats = model.forward_features(imgs)
                if arch == 'dinov2_large':
                    feats = feats[:, 1:, :].mean(1, keepdim=True)
                    feats = nn.LayerNorm(feats.shape[-1], eps=1e-6).to(device)(feats)
                feats = feats.squeeze(1).cpu()  # shape (B, D)
            else:
                feats = encode_retina_tokens(
                    model,
                    imgs,
                    pool_grid=args.token_pool_grid,
                ).to(dtype=torch.float16).cpu()  # shape (B, K, D)

                if token_memmaps is None:
                    token_temp_paths, token_memmaps, token_written = init_token_memmaps(
                        output_file,
                        token_names,
                        n_samples=len(sample_ids),
                        emb_dim=feats.shape[-1],
                    )

            for iid, emb in zip(iids, feats):
                _, eye, _, key = parse_image_id(iid)

                if args.token_pool_grid == 1:
                    # Store embedding along with file information
                    embeddings[iid] = emb
                    sample_info[iid] = {
                        'dataset': key.split("_", 1)[0],
                        'eye': eye.lower(),
                        'sample_id': key.split("_", 1)[1],
                        'key': key
                    }
                    continue

                if args.side != "both" and eye != args.side:
                    continue

                row_idx = sample_index.get(key)
                if row_idx is None:
                    continue
                eye_tokens = eye_token_names([eye], pool_grid=args.token_pool_grid)
                emb_np = emb.numpy()
                for idx, token_name in enumerate(eye_tokens):
                    token_memmaps[token_name][row_idx, :] = emb_np[idx]
                    token_written[token_name][row_idx] = True

    # Process embeddings based on side parameter
    if args.side == "both" and args.token_pool_grid == 1:
        left_embeds = {}
        right_embeds = {}

        # Organize embeddings by side
        for iid, info in sample_info.items():
            key = info['key']
            eye = info['eye']
            if eye == 'left':
                left_embeds[key] = embeddings[iid]
            elif eye == 'right':
                right_embeds[key] = embeddings[iid]

        # Now find keys that have both left and right eyes
        common_keys = sorted(set(left_embeds.keys()) & set(right_embeds.keys()))

        # Build final arrays only for samples that have both eyes
        latents_list = []
        sample_ids = []
        for key in common_keys:
            L = left_embeds[key]
            R = right_embeds[key]
            latents_list.append(torch.cat([L, R], dim=0))
            sample_ids.append(key)

        if not latents_list:
            print("No samples found with both left and right eyes!")
            return
        latents = torch.stack(latents_list, dim=0)
        sample_ids = np.array(sample_ids, dtype=object)
    else:
        if args.token_pool_grid == 1:
            # Single side processing (left or right)
            target_side = args.side
            filtered_files = [sid for sid, info in sample_info.items() if info['eye'] == target_side]
            latents_list = []
            sample_ids = []
            for iid in filtered_files:
                info = sample_info[iid]
                latents_list.append(embeddings[iid])
                sample_ids.append(info['key'])
            if latents_list:
                latents = torch.stack(latents_list, dim=0)
                sample_ids = np.array(sample_ids, dtype=object)
            else:
                print(f"No samples found with {target_side} eye!")
                return

            with open(output_file, 'wb') as f:
                pickle.dump({'sample_ids': sample_ids, 'data': latents}, f)

            print(f"Done! Saved embeddings file: {output_file}")
            print(f"Processed {len(sample_ids)} samples with {args.side} eye(s).")
            return

        for token_name in token_names:
            missing = np.flatnonzero(~token_written[token_name])
            if missing.size:
                raise RuntimeError(
                    f"Token {token_name} missing embeddings for {missing.size} samples; "
                    f"first missing sample {sample_ids[int(missing[0])]!r}"
                )
            token_memmaps[token_name].flush()
            token_path = output_file.format(token_name)
            data = np.memmap(
                token_temp_paths[token_name],
                mode="r",
                dtype=np.float16,
                shape=(len(sample_ids), token_memmaps[token_name].shape[1]),
            )
            with open(token_path, "wb") as f:
                pickle.dump({"sample_ids": sample_ids, "data": data}, f, protocol=pickle.HIGHEST_PROTOCOL)
            del data
            del token_memmaps[token_name]
            os.remove(token_temp_paths[token_name])

        print(f"Done! Saved token embeddings template: {output_file}")
        print(
            f"Processed {len(sample_ids)} samples with {args.side} eye(s) and "
            f"{args.token_pool_grid * args.token_pool_grid} tokens per eye."
        )
        return

    # save one pickled dict
    with open(output_file, 'wb') as f:
        pickle.dump({'sample_ids': sample_ids, 'data': latents}, f)

    print(f"Done! Saved embeddings file: {output_file}")
    print(f"Processed {len(sample_ids)} samples with {args.side} eye(s).")


if __name__ == "__main__":
    main()
