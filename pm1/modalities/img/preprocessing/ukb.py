"""Copy UK Biobank fundus images into the flat retina folder layout used by the image encoder.

UKB fundus images (data-fields 21015 left / 21016 right), already preprocessed/resized, are
expected under ``<input_root>/{left_eye,right_eye}/<eid>_<field>_<instance>_<array>_resized.png``.
Only the first assessment (instance 0, array 0) is kept, and each file is copied to
``<output_dir>/ukb_{left|right}_<eid>.png`` (the ``{dataset}_{eye}_{sample_id}`` naming that
``pm1.modalities.img.utils.dataloader`` / ``encoder.img_to_emb`` expect). The
``phenotypes.csv`` index file (``image_id``, ``dataset``, ``split``, ...) in ``output_dir`` is
built separately.

Example (from the repo root):
    uv run --with joblib python -m pm1.modalities.img.preprocessing.ukb \\
        --input-root /path/to/ukb_fundus/processed --output-dir /path/to/retinas
"""

import argparse
import glob
import os
import shutil

from joblib import Parallel, delayed
from tqdm import tqdm


def preprocess(input_image_path, input_folder, output_folder):
    output_image_path = input_image_path.replace(input_folder, output_folder)
    split_path = input_image_path.split('/')  # .../left_eye/1000171_21015_0_0_resized.png
    side = split_path[-2].split('_')[0]  # left
    input_filename = split_path[-1]  # 1000171_21015_0_0_resized.png
    identifier, _, assessment, repeat, _ = input_filename.split('_')  # 1000171, 21015 (data-field ID), 0, 0, resized.png
    if assessment != '0' or repeat != '0':
        return  # Skip files that are not the first assessment
    output_image_path = output_image_path.replace(input_filename, f'ukb_{side}_{identifier}.png')

    # Just copy the file as the image is already preprocessed
    shutil.copy(input_image_path, output_image_path)


def main():
    parser = argparse.ArgumentParser(description="Copy UKB fundus PNGs to <output-dir>/ukb_{left|right}_<eid>.png")
    parser.add_argument("--input-root", required=True,
                        help="Folder containing left_eye/ and right_eye/ subfolders of preprocessed UKB fundus PNGs.")
    parser.add_argument("--output-dir", required=True, help="Flat output folder of retina images.")
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    for subfolder in ["left_eye", "right_eye"]:
        input_folder = os.path.join(args.input_root, subfolder)
        output_folder = args.output_dir
        file_list = glob.glob(f'{input_folder}/*.png')
        Parallel(n_jobs=-1)(delayed(preprocess)(f, input_folder, output_folder)
                            for f in tqdm(file_list) if f.endswith(('.jpeg', '.jpg', '.png')))


if __name__ == "__main__":
    main()
