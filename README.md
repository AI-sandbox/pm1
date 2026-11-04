# PM1

Code for **PM1: A Multimodal Foundation Model for Genomes, Phenotypes, and Images at Biobank Scale** (NeurIPS 2026).

PM1 is a multimodal foundation model that learns a joint representation from genotype, phenotype and retinal fundus image data. It is trained on the UK Biobank.

PM1 works in three steps:
1. Frozen modality-specific encoders turn each modality into a sequence of interpretable token embeddings.
2. A transformer fusion model mixes the tokens across modalities.
3. Modality decoders reconstruct every modality from the fused representation.

Because it is trained with masked reconstruction ($\mathcal{L}_\text{MLM}$) and contrastive alignment ($\mathcal{L}_\text{CL}$), PM1 can predict from any subset of modalities and infer missing ones. The paper shows four uses:
- phenotype prediction
- cross-modal genotype inference
- conditional retinal image generation
- interpretable patient representations

<p align="center"><img src="assets/pm1_overview.png" alt="PM1 overview: frozen modality encoders (ViT for images, SHAE for genotypes, MAE for phenotypes) feed MLP projections into a transformer fusion model with a CLS token; modality decoders reconstruct each modality (L_MLM) and the CLS token is trained contrastively (L_CL). Downstream: conditional image generation, cross-modal genotype inference, patient representations, interpretability." width="900"></p>

Each modality is first encoded into a sequence of tokens:

| Modality | Encoder | Tokens | Token dim |
|---|---|---|---|
| Genotype | pathway autoencoder over SNPs → genes → pathways | 298 pathways (3,584 genes) | 128 |
| Phenotype | per-category autoencoder over ~3,400 UK Biobank fields | 21 phenotype categories | 64 |
| Retina | RETFound MAE, LoRA-adapted to the target images, patch tokens pooled on a 4×4 grid | 2 eyes × 16 tiles | 1024 |

A 32-layer fusion transformer (d_model 256, 8 heads, with a CLS token) is pre-trained on these tokens. It has two objectives:

- **Masked reconstruction.** Each modality has a decoder that predicts SNP genotypes, phenotype values and image pixels.
- **Contrastive alignment.** A contrastive loss aligns the CLS embeddings of different modality subsets of the same participant.

PM1 is then fine-tuned per target phenotype. Fine-tuning randomly varies which source modalities are visible, so one model can predict from any subset of G, P and I.

This repository contains the code to train PM1 on your own data (phenotype preprocessing aside, see [below](#phenotype-category-autoencoder-pm1modalitiespheno)):

- the modality encoders and embedding extraction,
- fusion pre-training,
- fine-tuning, evaluation and embedding extraction,
- the baselines and raw outputs behind the paper's benchmark table.

UK Biobank data and models trained on it cannot be redistributed (see [What's not included](#whats-not-included)).

## Installation

Dependencies are managed with [uv](https://docs.astral.sh/uv/) (Python ≥ 3.10; `.python-version` pins 3.12). From the repository root:

```bash
uv sync                    # PM1 fusion model: pre-training, fine-tuning, evaluation, baselines
uv sync --extra img        # + image encoder (RETFound / LoRA: peft, timm, datasets, huggingface-hub)
uv sync --extra geno       # + genotype store from plink2 pgen files (pgenlib, polars)
uv sync --extra medgemma   # + MedGemma baseline
uv sync --all-extras       # everything
```

Run every command from the repository root with `uv run ...`.

Not installed by uv:

- `cuml` ([RAPIDS](https://docs.rapids.ai/install)). The linear baselines use it for GPU Ridge/Lasso if it is present, and fall back to scikit-learn otherwise.
- `plink2` and R with `snpnet`, `pgenlibr`, `data.table` and `jsonlite`. These are only needed for the snpnet baseline.

## Configuration

PM1 has two configuration layers:

1. **`.env`: data and checkpoint paths.** Every entry point reads its paths from environment variables, which are loaded from `.env` with python-dotenv:

   ```bash
   cp .env.template .env   # then fill in paths to your own data
   ```

   `.env.template` documents every variable, which script reads it, and the expected format of each input.

2. **YAML: model and training hyperparameters.**
   - [`pm1/config.yml`](pm1/config.yml) configures the fusion model:
     - `geno` / `pheno` / `img`: token counts and dimensions per modality.
     - `pm1`: fusion transformer and decoders.
     - `training`: pre-training (optimizer, schedule, masking, contrastive loss, loss weights).
     - `fine_tune`: fine-tuning (learning rates, modality dropout, source-modality mix).
   - [`pm1/modalities/geno/training/config.yml`](pm1/modalities/geno/training/config.yml) configures the pathway autoencoder.

   The values in both files are the ones used in the paper. If you use your own data, adjust the data-dependent sizes:
   - `geno.seq_len` / `pm1.geno_decoder.n_pways` (number of pathways)
   - `pm1.n_genes`
   - `pheno.d_mod` (number of phenotype fields)
   - `img.seq_ids` (image tiles)

Each pre-training run writes its resolved config to `${OUT_PATH}/exp_<exp_id>/config.yaml`. Fine-tuning, evaluation and embedding extraction rebuild the model from that file.

Training is logged to [Weights & Biases](https://wandb.ai) when `training.monitor: true`. Set it to `false` (or run `wandb offline`) to disable this.

## Using PM1

The pipeline has five stages. Each stage reads the previous stage's outputs through the paths in `.env`.

```
1. Inputs        sample split, genotype store, phenotype store, raw image store
2. Encoders      pathway AE (G) · category AE (P) · RETFound+LoRA (I)  →  *_EMBEDDINGS_PATH
3. Pre-train     pm1.pre_train   →  exp_<id>/checkpoints/best_model_pretraining.pt
4. Fine-tune     pm1.fine_tune   →  exp_<id>/checkpoints/best_model_ft_pheno_<pheno_id>_<ft_hash>.pt
5. Use           pm1.evaluate_pheno_pm1 (metrics) · pm1.get_embeddings (participant embeddings)
```

All participant identifiers have the form `<dataset>_<id>` (e.g. `ukb_1234567`). The train/val/test split is a pickle with keys `train_sample_ids`, `val_sample_ids` and `test_sample_ids` (`SAMPLE_IDS_PATH`); every stage uses this split.

### 1–2. Modality encoders

Each encoder has its own entry points under `pm1/modalities/<mod>/`. Every script's module docstring gives the full argument list and the input/output formats.

#### Genotype: pathway autoencoder (`pm1/modalities/geno/`)

Inputs:
- per-chromosome plink2 `.pgen` files
- a gene annotation TSV (`symbol, chr, start, end`)
- a pathway TSV (`pathway, phenos, p_list, genes, n_phenos`; row order defines the pathway order)

Use the same pathway TSV in every step.

```bash
# a) per-gene SNP windows from pgen files → raw_gene_data.pkl
uv run --extra geno python -m pm1.modalities.geno.data.gene_to_snps \
    --unique_pway_path pathways.tsv --annotation_path genes.tsv --out_dir geno_data/ \
    --raw_geno_path "/path/to/pgen/chr{}"            # or set RAW_GENO_PATH_TEMPLATE

# b) pack the genotype store → gene_meta_data.pkl (= GENO_DATA_PATH)
uv run python -m pm1.modalities.geno.data.save_raw_pways \
    --out_dir geno_data/pway_128 --pway_path pathways.tsv \
    --gene_data_path geno_data/raw_gene_data.pkl --skip_gwas True

# c) train the pathway autoencoder → geno_ckpts/exp1/best_ckpt.pt
OMP_NUM_THREADS=8 uv run torchrun --nproc_per_node=2 \
    -m pm1.modalities.geno.training.train_pathways \
    --exp_id 1 --model_type ae --pheno_aux True \
    --pway_path pathways.tsv --gene_data_path geno_data/raw_gene_data.pkl --ckpt_base_dir geno_ckpts/

# d) extract per-pathway embeddings → geno_ckpts/exp1/pway_emb_data.pkl (= GENO_EMBEDDINGS_PATH)
uv run python -m pm1.modalities.geno.training.get_embeddings \
    --exp_id 1 --model_type ae \
    --pway_path pathways.tsv --gene_data_path geno_data/raw_gene_data.pkl --ckpt_base_dir geno_ckpts/
```

Notes:
- `--pheno_aux True` adds an auxiliary phenotype-prediction head during training. It reads `PHENO_DATA_PATH` (and `IMG_DATA_PATH`, for the sample index), so build those stores first.
- Set `GENO_DECODER_CKPT_DIR=geno_ckpts/exp1` to initialise PM1's genotype decoder from this autoencoder. The paper did this.

#### Phenotype: category autoencoder (`pm1/modalities/pheno/`)

Inputs:
- one CSV per split with an `ID` column and one column per phenotype (GBE ID as the header, NaN for missing values)
- a columns-info JSON listing continuous and binary features

Phenotypes are grouped into the 21 categories of [`data/gbe_category_mapping.csv`](data/gbe_category_mapping.csv) (`PHENO_CATEGORY_MAPPING_PATH`).

> **Not yet included:** the preprocessing that builds the residualized per-split CSVs and the phenotype store (`PHENO_DATA_PATH`). In the paper, each phenotype was residualized on age, sex and genetic PCs 1–10, fitted out-of-fold on the training split. The phenotype store is a pickled meta dict with these keys:
> - `pheno_ids`
> - `is_binary`
> - `isna`
> - `missing`
> - `control_case_ratio`
> - memmap paths and shapes for the raw, residualized and covariate values
>
> `pm1.pre_train`, `pm1.fine_tune`, `pm1.evaluate_pheno_pm1` and `train_pathways --pheno_aux` all read the phenotype store.
<!-- TODO: port residualize_pheno.py and save_raw_phenotypes.py, then replace this note with commands. -->

```bash
# a) train one autoencoder per category
uv run python -m pm1.modalities.pheno.fit_categories \
    --train_file pheno/train.csv --val_file pheno/val.csv \
    --columns_info_file pheno/columns_info.json --save_dir pheno_runs/ \
    --residualized --latent_dim 64 --config_name category_ac_64latent

# b) extract per-category embeddings for all splits
#    → pheno_latents_no_mask_<category>.pkl, plus target-masked variants for the benchmark targets
uv run python -m pm1.modalities.pheno.extract_category_embeddings \
    --model_path pheno_runs/<run>/best_model.pth \
    --data_file pheno/train.csv,pheno/val.csv,pheno/test.csv \
    --output_dir pheno_runs/<run>/embeddings --dataset_id ukb \
    --mask_all_target_phenotypes_and_related_one_by_one
```

Then set `PHENO_EMBEDDINGS_PATH=pheno_runs/<run>/embeddings/pheno_latents_no_mask_{}.pkl`, where `{}` is filled with the category.

The `--mask_all_target_phenotypes_and_related_one_by_one` flag also writes embeddings in which each target phenotype, and the fields that would leak it ([`benchmark/modalities/multimodal/target_avoid_inputs.py`](benchmark/modalities/multimodal/target_avoid_inputs.py)), are hidden. PM1 fine-tuning and evaluation use these masked embeddings automatically when predicting that target.

#### Retina: RETFound + LoRA (`pm1/modalities/img/`)

Input: a directory of fundus images named `<dataset>_<left|right>_<id>.png`, plus a `phenotypes.csv` with these columns:
- `image_id` (the image file name)
- `dataset`
- `dataset_ID` (= `<dataset>_<id>`)
- `right eye` (0/1)
- `split` (train/val/test)

`ukb_adapt_pretrain` currently selects rows with `dataset == "ukb"`.

RETFound weights (`YukunZhou/RETFound_mae_natureCFP`) are downloaded from the Hugging Face Hub using `HF_TOKEN`.

```bash
# a) adapt RETFound MAE to your images with LoRA (masked image modelling)
uv run --extra img python -m pm1.modalities.img.encoder.ukb_adapt_pretrain \
    --target_data_dir retinas/ --norm_pix_loss --lora_r 16 --output_dir img_runs/

# b) 4x4-grid patch-token embeddings, once per eye
#    → 16 pickles per eye next to retinas/, named ..._grid4_<left|right>_rXXcYY.pkl
for side in left right; do
  uv run --extra img python -m pm1.modalities.img.encoder.img_to_emb \
      --data-path retinas/ --lora-adapter-dir img_runs/lora_full_mae_adapters_final \
      --token-pool-grid 4 --side $side
done

# c) raw image store for the image decoder → IMG_DATA_PATH
uv run --extra img python -m pm1.modalities.img.preprocessing.save_raw_imgs \
    --img_data_dir retinas/ --out_dir img_store/
```

Then set `IMG_EMBEDDINGS_PATH=.../retinas_embeddings_maelora_adapted_lora_full_mae_adapters_final_grid4_{}.pkl`, where `{}` is filled with the tile ID from `img.seq_ids`.

For UK Biobank's image delivery, `pm1.modalities.img.preprocessing.ukb` renames the files to this layout.

### 3. Pre-train PM1

```bash
# single GPU
uv run python -m pm1.pre_train --exp_id 1

# multi-GPU (DDP)
OMP_NUM_THREADS=8 uv run torchrun --nproc_per_node=4 --master_port=29500 -m pm1.pre_train --exp_id 1
```

`--exp_id` names the run directory `${OUT_PATH}/exp_<exp_id>/`. That directory holds:
- `config.yaml`
- `checkpoints/best_model_pretraining.pt` (lowest validation loss)
- `standard_stats/`, only when `training.standardize_embeddings: true`

Other options:
- `--config_path` (default `pm1/config.yml`)
- `--seed` (default `42`)
- `--wandb_project`

Decoders are pre-initialised from `GENO_DECODER_CKPT_DIR`, `PHENO_DECODER_CKPT_DIR` and `IMG_DECODER_CKPT_DIR` when `training.preinit_decoder: true` and the variable is set. Each one is skipped otherwise.

### 4. Fine-tune on a target phenotype

```bash
uv run python -m pm1.fine_tune --exp_id 1 --mod pheno --pheno_id HC434
# multi-GPU:
OMP_NUM_THREADS=8 uv run torchrun --nproc_per_node=4 --master_port=29501 \
    -m pm1.fine_tune --exp_id 1 --mod pheno --pheno_id HC434
```

This loads `best_model_pretraining.pt` and trains the backbone plus a prediction head for `--pheno_id` (a GBE ID such as `HC434`, Macular Degeneration). Use `--mod pheno` for phenotype prediction; `pm1.evaluate_pheno_pm1` only finds checkpoints fine-tuned that way. The best checkpoint is saved as `checkpoints/best_model_ft_pheno_<pheno_id>_<ft_hash>.pt`. `<ft_hash>` is an 8-character hash of the resolved fine-tuning config; it is logged and also appears in `config_ft_pheno_<pheno_id>_<ft_hash>.yaml`.

Useful flags (defaults in `pm1/config.yml` → `fine_tune`):

| Flag | Meaning |
|---|---|
| `--source_mode_probs` | Mix of visible source modalities per batch, e.g. `"geno_only:1,img_only:1,pheno_only:1,full:1"`. Modes: `geno_only, img_only, pheno_only, img_geno, geno_pheno, img_pheno, full`. |
| `--source_mode_curriculum True` | Cosine curriculum unimodal → bimodal → trimodal instead of a fixed mix. |
| `--mask_pheno_categories` | JSON `{"<pheno_id>": ["<category>", ...]}` of phenotype categories to hide (label leakage). Defaults to [`pm1/pheno_mask_defaults.py`](pm1/pheno_mask_defaults.py). |
| `--pheno_loss_mode` | `bce` (binary target) or `mse` (continuous target). |
| `--epochs`, `--seed` | Override config / seed. |

### 5. Evaluate and extract embeddings

```bash
# metrics for every source-modality combination (P, G, I, P+G, P+I, G+I, P+G+I)
uv run python -m pm1.evaluate_pheno_pm1 \
    --exp_id 1 --mod pheno --pheno_id HC434 --ft_id <ft_hash> --split test
# → ${OUT_PATH}/exp_1/metrics_ft_HC434_<ft_hash>_test.json

# participant embeddings from a pre-trained (or fine-tuned) checkpoint
uv run python -m pm1.get_embeddings --exp_id 1 --split all [--ckpt_name best_model_pretraining.pt]
# → ${OUT_PATH}/exp_1/embeddings_all.pt
```

The embeddings file is a dict with these entries:
- `cls_token` (N × 256)
- `pool_embeddings` (N × 3 × 256): mean-pooled tokens per modality
- `sample_ids`
- per-modality availability masks

## Reproducing the paper benchmarks

<!-- TODO(paper): one sentence pointing at the benchmark table / figure number in the paper. -->

The benchmark compares PM1 with baselines on nine target phenotypes:

| `gbe_id` | Phenotype |
|---|---|
| `HC434` | Macular Degeneration |
| `BIN_FC1006148` | Diabetic Eye Disease |
| `BIN_FC2006148` | Glaucoma |
| `BIN_FC4006148` | Cataract |
| `HC299` | Heart Failure |
| `HC1578` | Ischaemic Stroke |
| `HC326` | Heart Attack |
| `HC710` | Dementia |
| `HC1584` | Alzheimer's Disease |

**PM1 rows.** Run `pm1.fine_tune` and then `pm1.evaluate_pheno_pm1` for each target (see above).

**Baselines on the same embeddings** (linear, L1-linear, MLP, XGBoost; CNN for images):

```bash
uv run python -m benchmark.modalities.multimodal.baselines \
    --model linear,linear_l1,mlp,xgb --modalities p+g+i --mode ensemble \
    --target_id <gbe_id> --target_name "<name>" --out_path results/baseline_eval/
```

- `--modalities p+g+i` sweeps every subset (`p`, `g`, `i`, `p+g`, `p+i`, `g+i`, `p+g+i`) and writes one AUC row per subset.
- `--mode ensemble` reports late-fusion rows (`avg`, `wavg`, `stacked`). `--mode concat` fits one model on the concatenated embeddings.
- `--ci True` adds 95% CIs.
- `--cfg_path` defaults to `pm1/config.yml`.

**snpnet** (genotype only, on the same pathway SNPs). Needs `plink2` and `Rscript` on `PATH` (or `PLINK2_PATH`), the raw pgen files and the master phenotype file:

```bash
uv run python -m benchmark.modalities.geno.snpnet.run_pway_snpnet --phenotype_id <gbe_id>
```

**MedGemma zero-shot** (`google/medgemma-1.5-4b-it`; P→P, I→P, P+I→P). Needs `HF_TOKEN` and `RETINA_IMAGES_DIR`. Phenotype fields that would leak the label are removed from the prompt ([`target_avoid_inputs.py`](benchmark/modalities/multimodal/target_avoid_inputs.py)).

```bash
uv run --extra medgemma python -m benchmark.modalities.multimodal.medgemma --target_id <gbe_id> --input_mod pi
```

**ContIG fine-tuning** (I+G→P). Uses the original ContIG downstream settings:
- 448 px ResNet-50, 5 epochs
- Adam, learning rate 1e-3, weight decay 1e-5
- gradient accumulation over 4 × 16 images
- seed 42

It writes `results/contig/test_predictions_<gbe_id>.csv`.

```bash
uv run python -m benchmark.modalities.multimodal.contig \
    --checkpoint <contig_pretraining_checkpoint> --images-dir <processed_retina_root> \
    --phenotypes <contig_phenotype_csv> --splits <sample_split_pickle>
```

### Shipped results

- `results/pm1_eval/exp_223/`: `evaluate_pheno_pm1` output for the 9 targets (`metrics_ft_<pheno_id>_test.json`), plus the paper model's `config.yaml`.
- `results/baseline_eval/`: `baselines.py` output (`results_<modalities>_<model>_<mode>.json`).
- `results/pheno_pred_competing.ipynb`: bootstrapped ROC-AUC for snpnet, MedGemma and ContIG. It is computed from sample-level predictions that can't be shipped, so the notebook keeps its outputs.
- `results/sheet/pm1_benchmarks.{csv,xlsx}`: the assembled benchmark table.

## Repository layout

```
pm1/
  config.yml                    fusion model + pre-training + fine-tuning hyperparameters
  pre_train.py                  stage 3: fusion pre-training
  fine_tune.py                  stage 4: per-phenotype fine-tuning
  evaluate_pheno_pm1.py         stage 5: evaluation across source-modality combinations
  get_embeddings.py             stage 5: participant embeddings
  pheno_mask_defaults.py        per-target phenotype categories hidden during fine-tuning
  utils.py                      losses, masking, metrics, DDP helpers
  fusion_model/                 PM1 model (fusion transformer, decoders), data loading, losses, samplers
  modalities/
    geno/                       pathway autoencoder: data/ (store building), model/, training/
    pheno/                      category autoencoder: fit_categories.py, extract_category_embeddings.py
    img/                        RETFound + LoRA: encoder/, preprocessing/
benchmark/modalities/           baselines (linear/MLP/XGBoost, CNN, snpnet, MedGemma, ContIG)
data/gbe_category_mapping.csv   phenotype → category mapping
results/                        raw outputs behind the benchmark table
```

## Phenotype category mapping

[`data/gbe_category_mapping.csv`](data/gbe_category_mapping.csv) maps about 3,400 UK Biobank phenotype fields, by Global Biobank Engine ID, to one of 21 categories. Its columns are `gbe_id, gbe_name, category`. These categories define PM1's phenotype tokens.

11 of the categories come from ICD-10 chapters; two of those chapters were split further because the data is more granular:

| ICD-10 chapter | `category` value(s) |
|---|---|
| Diseases of the circulatory system | Cardiovascular |
| Mental, Behavioral and Neurodevelopmental Disorders | Cognitive, Neurological / Psychiatric |
| Diseases of the skin and subcutaneous tissue | Dermatological |
| Endocrine, nutritional and metabolic diseases | Endocrine / Metabolic |
| Diseases of the digestive system, including oral and dental disorders | Gastrointestinal |
| Diseases of the blood and blood-forming organs and certain disorders involving the immune mechanism | Hematological, Immune |
| Certain infectious and parasitic diseases | Infectious |
| Diseases of the musculoskeletal system and connective tissue | Musculoskeletal |
| Neoplasms | Oncology |
| Diseases of the respiratory system | Respiratory |
| Diseases of the eye and adnexa | Sensory |

The other 10 categories don't come from ICD-10:
- Renal / Urological, Reproductive / Developmental and Anthropometry are clinical categories that no ICD-10 chapter covers well.
- Diet, Socioeconomic, Lifestyle / Behavior, Genetic / Family history and Physical environment cover non-diagnostic fields.

## Data availability

UK Biobank data can be obtained through a data access application at <https://www.ukbiobank.ac.uk>. EyePACS data is publicly available at <https://www.kaggle.com/competitions/diabetic-retinopathy-detection>, although restrictions may apply.

## What's not included

- **Model weights trained on UK Biobank data**, including the PM1, encoder and ContIG checkpoints. [UK Biobank's policy on AI models](https://community.ukbiobank.ac.uk/hc/en-gb/articles/21922841787293-Use-of-Artificial-Intelligence-AI-applications-and-models) prohibits releasing them publicly.
- **Raw and embedded UK Biobank data** (genotypes, phenotypes, retinal images), the train/val/test sample-ID split, and sample-level predictions.

## Third-party code

`pm1/modalities/img/encoder/` vendors model code from [RETFound](https://github.com/rmaphoh/RETFound_MAE) and [MAE](https://github.com/facebookresearch/mae) (`models_mae.py`, `retfound/models_vit.py`, `retfound/util/pos_embed.py`). That code keeps its original copyright headers and is distributed under its own license ([CC BY-NC 4.0](pm1/modalities/img/encoder/retfound/LICENSE)).

## License

The code is released under the [MIT License](LICENSE), except for the third-party code listed above.

## Citation

<!-- TODO(paper): fill in title/authors/pages once the camera-ready is final. -->

```bibtex
@inproceedings{pm1_2026,
  title     = {PM1: A Multimodal Foundation Model for Genomes, Phenotypes, and Images at Biobank Scale},
  author    = {TODO},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {39},
  year      = {2026}
}
```
