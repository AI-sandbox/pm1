"""Retina image dataloader shared by the image encoder scripts.

Reads ``<data_dir>/phenotypes.csv`` (indexed by ``image_id``; optional ``split`` and
``dataset`` columns are used for filtering) and loads ``<data_dir>/<image_id>.png``, resized
(bilinear) + center-cropped to ``resolution`` and ImageNet-normalized. Batches are dicts with
``image_id``, ``image`` (B, 3, H, W) and ``condition`` (None unless ``conditions_type`` is set).
"""

from typing import Optional

import pandas as pd
import numpy as np
import torch
import torchvision
from datasets import Dataset, Image
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD


def get_dataloader(data_dir, datasets='ALL', split=None,
                   conditions_type: Optional[str] = None,
                   tabular_conditions=None,
                   num_info_cols=7,  # note that num_info_cols does not include image_id, which is the index (TODO: all this is not elegant and very error prone)
                   batch_size=32,
                   dataloader_num_workers=0,  # 0 means that the data will be loaded in the main process
                   resolution=299,  # 299 is the resolution used for FID and KID, RETFound uses smaller
                   shuffle=True,
                   image_ids: Optional[set[str]] = None):
    assert conditions_type in [None, "embedding", "tabular"]

    df = pd.read_csv(f"{data_dir}/phenotypes.csv", low_memory=False)  # should at least have: image_id, ID, dataset, split
    df = df.set_index("image_id")
    if split is not None:
        df = df[df["split"] == split]
    if datasets != 'ALL':
        df = df[df["dataset"].isin(datasets.split(","))]
    if image_ids is not None:
        df = df[df.index.astype(str).isin(image_ids)]
    imgs_paths = [f"{data_dir}/{img_name}" for img_name in df.index]
    imgs_paths = [img_path + ".png" if not img_path.endswith(".png") else img_path for img_path in imgs_paths]  # add extension if not present (TODO: detect extension)
    dataset = Dataset.from_dict({
        "image_id": list(df.index.astype(str)),
        "image": imgs_paths
    })
    dataset = dataset.cast_column("image", Image())

    if conditions_type == "tabular":
        assert tabular_conditions is not None
        if tabular_conditions == "ALL":
            condition_indices = list(range(num_info_cols, df.shape[1]))
        else:
            if isinstance(tabular_conditions, str):
                tabular_conditions = tabular_conditions.split(",")
                if tabular_conditions[0].isdigit():
                    condition_indices = [int(i) + num_info_cols for i in tabular_conditions]
                else:
                    condition_indices = [df.columns.get_loc(condition) for condition in tabular_conditions]
            else:
                condition_indices = tabular_conditions
        tabular_conditions = df.iloc[:, condition_indices]
        if isinstance(tabular_conditions, pd.Series):
            tabular_conditions = tabular_conditions.to_frame()

    transforms = torchvision.transforms.Compose([
        torchvision.transforms.Resize(
            resolution, interpolation=torchvision.transforms.InterpolationMode.BILINEAR),
        torchvision.transforms.CenterCrop(resolution),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD),
    ])

    def preprocess_train(examples):
        preprocessed = {
            "image_id": examples["image_id"],
            "image": [transforms(image.convert("RGB")) for image in examples["image"]]
        }
        if conditions_type == "embedding":
            preprocessed["condition"] = torch.stack([torch.load(f"{data_dir}/emb_{image_id}.pt") for image_id in examples["image_id"]])
        elif conditions_type == "tabular":
            preprocessed["condition"] = torch.from_numpy(tabular_conditions.loc[examples["image_id"], :].to_numpy(dtype=np.float32))
        return preprocessed

    dataset.set_transform(preprocess_train)

    def collate_fn(examples):
        return {
            "image_id": [example["image_id"] for example in examples],
            "image": torch.stack([example["image"] for example in examples]).to(memory_format=torch.contiguous_format),
            "condition": (torch.stack([example["condition"] for example in examples]) if conditions_type is not None else None)
        }

    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=dataloader_num_workers,
        pin_memory=True,
        shuffle=shuffle,
        collate_fn=collate_fn,
    )

    if conditions_type == "embedding":
        return dataloader, range(tabular_conditions.shape[1])
    elif conditions_type == "tabular":
        return dataloader, tabular_conditions.columns
    return dataloader, None
