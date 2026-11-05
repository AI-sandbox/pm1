# PM1

Code for **PM1: A Multimodal Foundation Model for Genomes, Phenotypes, and Images at Biobank Scale** (NeurIPS 2026).

PM1 is a multimodal foundation model that learns a joint representation from genotype, phenotype and retinal fundus image data. It is trained on the UK Biobank.

<p align="center"><img src="assets/pm1_overview.png" alt="PM1 overview: frozen modality encoders (ViT for images, SHAE for genotypes, MAE for phenotypes) feed MLP projections into a transformer fusion model with a CLS token; modality decoders reconstruct each modality (L_MLM) and the CLS token is trained contrastively (L_CL). Downstream: conditional image generation, cross-modal genotype inference, patient representations, interpretability." width="900"></p>

PM1 works in three steps:
1. Frozen modality-specific encoders turn each modality into a sequence of interpretable token embeddings.
2. A transformer fusion model mixes the tokens across modalities.
3. Modality decoders reconstruct every modality from the fused representation.

Because it is trained with masked reconstruction and contrastive alignment, PM1 can predict from any subset of modalities and infer missing ones. Each modality is first encoded into a sequence of tokens:

| Modality | Encoder | Tokens | Token dim |
|---|---|---|---|
| Genotype | pathway autoencoder over SNPs → genes → pathways | 298 pathways (3,584 genes) | 128 |
| Phenotype | per-category autoencoder over ~3,400 UK Biobank fields | 21 phenotype categories | 64 |
| Retina | RETFound MAE, LoRA-adapted to the target images, patch tokens pooled on a 4×4 grid | 2 eyes × 16 tiles | 1024 |

A 32-layer fusion transformer (d_model 256, 8 heads, with a CLS token) is pre-trained on these tokens. It has two objectives:

- **Masked reconstruction.** Each modality has a decoder that predicts SNP genotypes, phenotype values and image pixels.
- **Contrastive alignment.** A contrastive loss aligns the CLS embeddings of different modality subsets of the same participant.

PM1 is then fine-tuned per target phenotype. Fine-tuning randomly varies which source modalities are visible, so the model learns to predict from any subset of G, P and I.

This repository contains the code to train PM1 on your own data:

- preprocessing (pathway selection with PascalX, phenotype residualization, genotype/phenotype/image stores),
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
uv sync --extra geno       # + genotype store from plink2 pgen files (pgenlib)
uv sync --extra medgemma   # + MedGemma baseline
uv sync --all-extras       # everything
```

Run every command from the repository root with `uv run ...`.

Not installed by uv:

- `cuml` ([RAPIDS](https://docs.rapids.ai/install)). The linear baselines use it for GPU Ridge/Lasso if it is present, and fall back to scikit-learn otherwise.
- `plink2` and [regenie](https://rgcgithub.github.io/regenie/), only needed for pathway selection (the GWAS step).
- [PascalX](https://github.com/BergmannLab/PascalX), only needed for pathway selection. It runs in a separate environment (see [Genotype: pathway selection](#genotype-pathway-selection-with-pascalx-pm1modalitiesgenogene_set)).
- `plink2` and R with `snpnet`, `pgenlibr`, `data.table` and `jsonlite`, only needed for the snpnet baseline.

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

The pipeline has five stages. Each stage reads the previous stage's outputs through the paths in `.env`. Every script's module docstring documents its full argument list and input/output formats.

```
1. Preprocess    pathway selection + genotype store (G) · residualization + phenotype store (P) · raw image store (I)
2. Encoders      pathway AE (G) · category AE (P) · RETFound+LoRA (I)  →  *_EMBEDDINGS_PATH
3. Pre-train     pm1.pre_train   →  exp_<id>/checkpoints/best_model_pretraining.pt
4. Fine-tune     pm1.fine_tune   →  exp_<id>/checkpoints/best_model_ft_pheno_<pheno_id>_<ft_hash>.pt
5. Use           pm1.evaluate_pheno_pm1 (metrics) · pm1.get_embeddings (participant embeddings)
```

All participant identifiers have the form `<dataset>_<id>` (e.g. `ukb_1234567`). The train/val/test split is a pickle with keys `train_sample_ids`, `val_sample_ids` and `test_sample_ids` (`SAMPLE_IDS_PATH`), and every stage uses it. The master phenotype file (`MASTER_PHENO_PATH`) is a tab-separated table with these columns:
- `IID`, `age`, `sex`, `population`
- `Global_PC1`…`Global_PC10`
- one column per phenotype (GBE ID). Binary phenotypes are coded 1 = control, 2 = case; missing values are `-9` or `NA`.

### 1. Preprocess inputs

#### Genotype: pathway selection with PascalX (`pm1/modalities/geno/gene_set/`)

This step selects the pathways that become PM1's genotype tokens. You can also skip this step and use [`data/pm1_pathways.tsv`](data/pm1_pathways.tsv) which contains the paper's results (see [Pathway set](#pathway-set)).

Steps:
1. Run a GWAS for each target phenotype with [regenie](https://rgcgithub.github.io/regenie/), on the training split with age, sex and PCs 1–10 as covariates.
2. Score genes and Reactome pathways on the GWAS summary statistics with [PascalX](https://github.com/BergmannLab/PascalX) (`chi2sum`, 50 kb window).
3. Keep each pathway with p ≤ 0.01 for at least one target.

Tools used in the paper:
- plink2 v2.0.0-a.6.9, regenie v4.1, PascalX 0.0.5
- the 1000 Genomes EUR GRCh37 reference panel
- Ensembl GRCh37 protein-coding genes
- `ReactomePathways.gmt` from <https://reactome.org/download/current/ReactomePathways.gmt.zip>

PascalX pins `numpy<1.25`, which conflicts with this project's environment, so the PascalX scoring step (`score_genes`) runs in its own Python 3.10 environment:

```bash
git clone https://github.com/BergmannLab/PascalX.git && cd PascalX && make all && pip install ./python && pip install fire pandas
export LD_LIBRARY_PATH=$PWD/build/lib:$LD_LIBRARY_PATH
```

Commands:

```bash
# a) GWAS inputs (train split, white British) and plink2 QC / LD pruning for regenie
uv run python -m pm1.modalities.geno.gene_set.prepare_gwas_inputs make_inputs --out_dir gwas/
uv run python -m pm1.modalities.geno.gene_set.prepare_gwas_inputs plink_steps --out_dir gwas/ --threads 24

# b) regenie step 1, then step 2 per chromosome (SLURM array, or loop over 1..22)
bash scripts/gene_set/regenie_step1.sh gwas/
sbatch --array=1-22 scripts/gene_set/regenie_step2.sh gwas/

# c) regenie output → PascalX input; Reactome GMT → PascalX modules (2–300 genes)
uv run python -m pm1.modalities.geno.gene_set.regenie_to_pascalx --regenie_dir gwas/step2 --out_dir pascalx/
uv run python -m pm1.modalities.geno.gene_set.reactome_modules \
    --gmt_path ReactomePathways.gmt --out_path pascalx/reactome_modules.tsv

# d) PascalX scoring, per target phenotype (in the PascalX environment)
python -m pm1.modalities.geno.gene_set.score_genes download_annotation --out_path pascalx/biomart_GRCh37.tsv
python -m pm1.modalities.geno.gene_set.score_genes build_ref_db --ref_panel ref_panel/EUR.1KG.GRCh37   # once; takes hours
python -m pm1.modalities.geno.gene_set.score_genes score --pheno_id HC434 \
    --gwas_dir pascalx/ --out_dir pascalx/ --ref_panel ref_panel/EUR.1KG.GRCh37 \
    --annotation_path pascalx/biomart_GRCh37.tsv --modules_path pascalx/reactome_modules.tsv

# e) select pathways → pathway TSV; gene windows → annotation TSV
uv run python -m pm1.modalities.geno.gene_set.select_pathways \
    --pathways_dir pascalx/ --modules_path pascalx/reactome_modules.tsv --out_path pathways.tsv
uv run python -m pm1.modalities.geno.gene_set.gene_annotation \
    --pathway_path pathways.tsv --biomart_path pascalx/biomart_GRCh37.tsv --out_dir pascalx/
```

Step (e) writes `gene_windows_50kb.tsv`, the gene annotation (`symbol, chr, start, end`) used below. Its pathway file has the same format as `data/pm1_pathways.tsv`.

#### Genotype: Genotype store (`pm1/modalities/geno/data/`)

The genotype store holds the genotypes of every pathway gene's SNPs (the gene ±50 kb) in one memory-mapped array, with 128 SNPs per gene (longer genes are center-cropped, shorter ones padded). The pathway autoencoder reads it as input, and PM1's genotype decoder uses it as its reconstruction target.

Inputs:
- per-chromosome plink2 `.pgen` files
- the gene annotation TSV from step (e)
- a pathway TSV (`data/pm1_pathways.tsv` or your own). Its row order defines the pathway token order, so use the same file in every genotype step.

```bash
# a) per-gene SNP windows from pgen files → raw_gene_data.pkl
uv run --extra geno python -m pm1.modalities.geno.data.gene_to_snps \
    --unique_pway_path data/pm1_pathways.tsv --annotation_path pascalx/gene_windows_50kb.tsv \
    --out_dir geno_data/ --raw_geno_path "/path/to/pgen/chr{}"   # or set RAW_GENO_PATH_TEMPLATE

# b) pack the genotype store → gene_meta_data.pkl (= GENO_DATA_PATH)
uv run python -m pm1.modalities.geno.data.save_raw_pways \
    --out_dir geno_data/pway_128 --pway_path data/pm1_pathways.tsv \
    --gene_data_path geno_data/raw_gene_data.pkl --skip_gwas True
```

#### Phenotype: residualization and phenotype store (`pm1/modalities/pheno/preprocessing/`)

The phenotype store holds every participant's raw and residualized phenotype values in memory-mapped arrays; residualization regresses out age, sex and PCs 1–10, out-of-fold on the training split. The phenotype encoder trains on the residualized values, and PM1's phenotype decoder uses the store as its reconstruction and prediction target.

```bash
# a) master phenotype file → {train,val,test}_pheno.csv (binary 1/2 → 0/1, continuous z-scored)
uv run python -m pm1.modalities.pheno.preprocessing.prepare_splits --out_dir pheno/

# b) residualize → {split}_pheno_residualized.csv, covariate predictions, residualized_columns_info.json
uv run python -m pm1.modalities.pheno.preprocessing.residualize \
    --input_template "pheno/{split}_pheno.csv" --out_dir pheno/residualized/ \
    --sample_ids_path $SAMPLE_IDS_PATH

# c) phenotype store → raw_pheno_data.meta (= PHENO_DATA_PATH) + memmaps (raw, residualized, covariate predictions)
uv run python -m pm1.modalities.pheno.preprocessing.save_raw_phenotypes \
    --raw_template "pheno/{split}_pheno.csv" \
    --resid_template "pheno/residualized/{split}_pheno_residualized.csv" \
    --covar_template "pheno/residualized/{split}_pheno_covariate_preds.csv" \
    --columns_info_path pheno/residualized/residualized_columns_info.json \
    --out_dir pheno_store/
```

The paper made two residualization runs:
- The phenotype store was built on the white-British samples in `SAMPLE_IDS_PATH`, as above.
- The phenotype encoder was trained on a second run over all samples (step b without `--sample_ids_path`).

With a single cohort, one run serves both.

#### Retina: raw image store (`pm1/modalities/img/preprocessing/`)

Input: a directory of fundus images named `<dataset>_<left|right>_<id>.png`, plus a `phenotypes.csv` with these columns:
- `image_id` (the image file name)
- `dataset`
- `dataset_ID` (= `<dataset>_<id>`)
- `right eye` (0/1)
- `split` (train/val/test)

For UK Biobank's image delivery, `pm1.modalities.img.preprocessing.ukb` renames the files to this layout.

```bash
# raw image store for the image decoder → IMG_DATA_PATH
uv run --extra img python -m pm1.modalities.img.preprocessing.save_raw_imgs \
    --img_data_dir retinas/ --out_dir img_store/
```

### 2. Train the modality encoders and extract embeddings

The encoders are trained separately and frozen inside PM1. Each one ends by writing the token embeddings that PM1 reads.

#### Genotype: pathway autoencoder (`pm1/modalities/geno/training/`)

```bash
# a) train the pathway autoencoder → geno_ckpts/exp1/best_ckpt.pt
OMP_NUM_THREADS=8 uv run torchrun --nproc_per_node=2 \
    -m pm1.modalities.geno.training.train_pathways \
    --exp_id 1 --model_type ae --pheno_aux True \
    --pway_path data/pm1_pathways.tsv --gene_data_path geno_data/raw_gene_data.pkl --ckpt_base_dir geno_ckpts/

# b) extract per-pathway embeddings → geno_ckpts/exp1/pway_emb_data.pkl (= GENO_EMBEDDINGS_PATH)
uv run python -m pm1.modalities.geno.training.get_embeddings \
    --exp_id 1 --model_type ae \
    --pway_path data/pm1_pathways.tsv --gene_data_path geno_data/raw_gene_data.pkl --ckpt_base_dir geno_ckpts/
```

- `--pheno_aux True` adds an auxiliary phenotype-prediction head. Training reads `PHENO_DATA_PATH` (and `IMG_DATA_PATH` for the sample index), so build those stores first.
- Set `GENO_DECODER_CKPT_DIR=geno_ckpts/exp1` to initialise PM1's genotype decoder from this autoencoder. The paper did this.

#### Phenotype: category autoencoder (`pm1/modalities/pheno/`)

The category autoencoder trains one autoencoder per phenotype category. The 21 categories come from [`data/gbe_category_mapping.csv`](data/gbe_category_mapping.csv) (`PHENO_CATEGORY_MAPPING_PATH`). It runs on the residualized CSVs from stage 1.

```bash
# a) train one autoencoder per category
uv run python -m pm1.modalities.pheno.fit_categories \
    --train_file pheno/residualized/train_pheno_residualized.csv \
    --val_file pheno/residualized/val_pheno_residualized.csv \
    --columns_info_file pheno/residualized/residualized_columns_info.json --save_dir pheno_runs/ \
    --residualized --latent_dim 64 --config_name category_ac_64latent

# b) extract per-category embeddings for all splits
#    → pheno_latents_no_mask_<category>.pkl, plus target-masked variants for the benchmark targets
uv run python -m pm1.modalities.pheno.extract_category_embeddings \
    --model_path pheno_runs/<run>/best_model.pth \
    --data_file pheno/residualized/train_pheno_residualized.csv,pheno/residualized/val_pheno_residualized.csv,pheno/residualized/test_pheno_residualized.csv \
    --output_dir pheno_runs/<run>/embeddings --dataset_id ukb \
    --mask_all_target_phenotypes_and_related_one_by_one
```

Then set `PHENO_EMBEDDINGS_PATH=pheno_runs/<run>/embeddings/pheno_latents_no_mask_{}.pkl`, where `{}` is filled with the category.

The `--mask_all_target_phenotypes_and_related_one_by_one` flag also writes embeddings in which each target phenotype is hidden, together with the fields that would leak it ([`benchmark/modalities/multimodal/target_avoid_inputs.py`](benchmark/modalities/multimodal/target_avoid_inputs.py)). PM1 fine-tuning and evaluation use these masked embeddings automatically when predicting that target.

#### Retina: RETFound + LoRA (`pm1/modalities/img/encoder/`)

RETFound weights (`YukunZhou/RETFound_mae_natureCFP`) are downloaded from the Hugging Face Hub using `HF_TOKEN`. Note that `ukb_adapt_pretrain` currently selects rows with `dataset == "ukb"`.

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
```

Then set `IMG_EMBEDDINGS_PATH=.../retinas_embeddings_maelora_adapted_lora_full_mae_adapters_final_grid4_{}.pkl`, where `{}` is filled with the tile ID from `img.seq_ids`.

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
    geno/                       gene_set/ (PascalX pathway selection), data/ (genotype store), model/, training/
    pheno/                      preprocessing/ (splits, residualization, phenotype store), category autoencoder
    img/                        RETFound + LoRA: encoder/, preprocessing/
scripts/gene_set/               regenie step 1 / step 2 shell scripts
benchmark/modalities/           baselines (linear/MLP/XGBoost, CNN, snpnet, MedGemma, ContIG)
data/gbe_category_mapping.csv   phenotype → category mapping
data/pm1_pathways.tsv           the 298 Reactome pathways used as genotype tokens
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

## Pathway set

[`data/pm1_pathways.tsv`](data/pm1_pathways.tsv) lists the 298 [Reactome](https://reactome.org) pathways that make up PM1's genotype tokens. It covers 3,585 genes. Genes with no annotation or no SNPs are dropped when the genotype store is built; in the paper this was one gene (`RASA4`), leaving 3,584. Row order is the token order. The file has these columns:

| Column | Content |
|---|---|
| `pathway` | Reactome stable ID (e.g. `R-HSA-8964043`) |
| `name` | Reactome pathway name |
| `phenos` | target phenotypes (GBE IDs) for which the pathway was selected |
| `p_list` | PascalX pathway p-value for each phenotype in `phenos` |
| `genes` | member genes (HGNC symbols) |
| `n_phenos` | number of phenotypes in `phenos` |

**How the pathways were selected:**
1. Start from human Reactome pathways (`R-HSA-*`) with 2–300 genes.
2. Score them with [PascalX](https://github.com/BergmannLab/PascalX) on UK Biobank GWAS summary statistics for each of the nine target phenotypes.
3. Keep a pathway if p ≤ 0.01 for at least one target.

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

<!-- TODO(paper): add pages/URL once the proceedings are online. -->

```bibtex
@inproceedings{pm1_2026,
  title     = {PM1: A Multimodal Foundation Model for Genomes, Phenotypes, and Images at Biobank Scale},
  author    = {Thomassin, Christophe and Comajoan Cara, Mar{\c{c}}al and Geleta, Margarita and Bonet, David and Oriol Sabat, Benet and Mas Montserrat, Daniel and Ioannidis, Alexander G.},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {39},
  year      = {2026}
}
```
