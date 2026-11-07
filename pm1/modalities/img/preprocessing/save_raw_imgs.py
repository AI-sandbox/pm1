"""Build PM1's raw retina image store (``IMG_DATA_PATH``, e.g. ``raw_img_data_v2.meta``).

Merged from two research-code steps: a script that transformed every image in the retina
folder and saved per-eye ``.npy`` arrays, and a notebook that unioned the two eyes into one
memmap with a per-eye missing mask. This version writes the memmap directly (no per-eye
``.npy`` intermediates, so the full image set never has to fit in RAM) but produces the same
layout and sample order.

Input (``img_data_dir``, same folder as ``encoder.img_to_emb --data-path``):
    <img_data_dir>/phenotypes.csv   # columns: image_id, dataset_ID, "right eye" (0/1), ...
    <img_data_dir>/<image_id>.png
``dataset_ID`` is the per-sample key (``{dataset}_{sample_id}``, e.g. ``ukb_1000171``); it must
match the ``sample_ids`` of the image embeddings and PM1's other modalities.

Output in ``out_dir``:
    raw_img_data_v2.dat    float16 memmap, shape (N, 2, 3, R, R); eye axis is [left, right];
                           images resized (bilinear) + center-cropped to R and
                           ImageNet-normalized; zeros where an eye is missing
    raw_img_data_v2.meta   pickle: {"data_path", "mmap_path", "shape", "dtype", "sample_ids",
                           "missing" (N, 2) bool, "load_mode": "mmap"}
Sample order: left-eye samples in ``phenotypes.csv`` order, then right-only samples.

Example (from the repo root):
    uv run --with datasets --with timm python -m pm1.modalities.img.preprocessing.save_raw_imgs \\
        --img_data_dir /path/to/retinas --out_dir /path/to/pm1_data
    # then set IMG_DATA_PATH=/path/to/pm1_data/raw_img_data_v2.meta
"""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch as t
import torchvision
from datasets import Dataset, Image
from fire import Fire
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from torch.utils.data import DataLoader
from tqdm import tqdm


def main(
    img_data_dir: str,
    out_dir: str,
    resolution: int = 224,
    batch_size: int = 64,
    num_workers: int = 4,
):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(f"{img_data_dir}/phenotypes.csv", low_memory=False)
    df = df.set_index("image_id")

    unique_ids = pd.unique(df["dataset_ID"])
    n_ids = len(unique_ids)

    print(f"Got {len(df)} images and {n_ids} unique ids. That's {len(df) / n_ids:.2f} RFI per sample on average...")

    # global sample order: left-eye ids (csv order), then right-eye ids without a left eye
    is_right = df["right eye"].astype(int).to_numpy().astype(bool)
    left_sids = df["dataset_ID"].to_numpy()[~is_right]
    right_sids = df["dataset_ID"].to_numpy()[is_right]
    left_set = set(left_sids.tolist())
    global_sids = list(left_sids.tolist())
    global_sids += [sid for sid in right_sids.tolist() if sid not in left_set]
    global_sids = np.asarray(global_sids, dtype=object)
    N = len(global_sids)
    # last occurrence wins for duplicated (sample, eye) pairs, as in the original notebook
    sid_to_row = {sid: j for j, sid in enumerate(global_sids.tolist())}

    imgs_paths = [f"{img_data_dir}/{img_name}" for img_name in df.index]
    imgs_paths = [img_path + ".png" if not img_path.endswith(".png") else img_path for img_path in imgs_paths]

    dataset = Dataset.from_dict({
        "id": list(df["dataset_ID"]),
        "right_eye": list(df["right eye"]),
        "image": imgs_paths
    }).cast_column("image", Image())

    transforms = torchvision.transforms.Compose([
        torchvision.transforms.Resize(
            resolution, interpolation=torchvision.transforms.InterpolationMode.BILINEAR),
        torchvision.transforms.CenterCrop(resolution),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD),
    ])

    def preprocess_train(examples):
        preprocessed = {
            "id": examples["id"],
            "right_eye": examples["right_eye"],
            "image": [transforms(image.convert("RGB")) for image in examples["image"]]
        }
        return preprocessed

    dataset.set_transform(preprocess_train)

    def collate_fn(examples):
        return {
            "id": [ex["id"] for ex in examples],
            "right_eye": t.tensor([int(ex["right_eye"]) for ex in examples], dtype=t.long),
            "image": t.stack([example["image"] for example in examples]).to(memory_format=t.contiguous_format),
        }

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        pin_memory=False,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn
    )

    out_X_path = out_dir / "raw_img_data_v2.dat"
    out_meta_path = out_dir / "raw_img_data_v2.meta"
    shape = (N, 2, 3, resolution, resolution)
    X = np.memmap(out_X_path, mode="w+", dtype=np.float16, shape=shape, order="C")
    X[...] = 0.0
    missing = np.ones((N, 2), dtype=bool)

    for batch in tqdm(loader):
        img_np = batch["image"].to(t.float16).cpu().numpy()  # (B, 3, R, R)
        eye_idx = batch["right_eye"].numpy()  # 0 = left, 1 = right
        for sid, eye, img in zip(batch["id"], eye_idx, img_np):
            j = sid_to_row[sid]
            X[j, eye] = img
            missing[j, eye] = False

    X.flush()
    del X

    meta = {
        "data_path": str(out_X_path),  # read by pm1.fusion_model.data.mod_dataset
        "mmap_path": str(out_X_path),  # legacy key
        "shape": tuple(shape),
        "dtype": str(np.dtype("float16")),
        "sample_ids": global_sids,
        "missing": missing,
        "load_mode": "mmap",
    }
    with open(out_meta_path, "wb") as f:
        pickle.dump(meta, f)
    print(f"Saved {out_meta_path} ({N} samples, {int((~missing).sum())} images)")


if __name__ == "__main__":
    Fire(main)
