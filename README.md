# PM1

Code for **[PM1: A Multimodal Foundation Model for Genomes, Phenotypes, and Images at Biobank Scale](https://arxiv.org/abs/2612.12226)** (arXiv:2612.12226, DOI: [10.48550/arXiv.2612.12226](https://doi.org/10.48550/arXiv.2612.12226)).

PM1 learns patient-level representations from genotypes (G), clinical phenotypes (P) and retinal fundus images (I). Frozen modality encoders embed each modality into interpretable tokens (genotype: 298 pathway tokens, phenotype: 21 ICD10-inspired clinical phenotype tokens, and image: 2 × 16 retinal tile tokens). A transformer backbone fuses these tokens into a patient-level embedding space. PM1 is pre-trained with masked reconstruction through modality decoders and a missingness-invariant contrastive loss on the CLS token, then fine-tuned on cross-modal prediction. The model works with any subset of modalities.

<p align="center"><img src="assets/pm1_overview.png" alt="PM1 overview: frozen modality encoders feed a transformer fusion model with a CLS token; modality decoders reconstruct each modality (L_MLM) and the CLS token is trained contrastively (L_CL)." width="900"></p>

## Installation

```bash
uv sync                  # PM1 (fusion model, preprocessing, phenotype encoder)
uv sync --extra geno     # + genotype store from plink2 pgen files
uv sync --extra img      # + RETFound / LoRA image encoder
```

Run all commands from the repository root. Pathway selection additionally needs `plink2`, [regenie](https://rgcgithub.github.io/regenie/) and [PascalX](https://github.com/BergmannLab/PascalX). PascalX must run in its own environment because it pins `numpy<1.25`:

```bash
git clone https://github.com/BergmannLab/PascalX.git && cd PascalX && make all && pip install ./python fire pandas
export LD_LIBRARY_PATH=$PWD/build/lib:$LD_LIBRARY_PATH
```

## Configuration

- **Paths** come from `.env` (`cp .env.template .env`). The template documents every variable and its expected format.
- **Hyperparameters** are in [`pm1/config.yml`](pm1/config.yml) (fusion model, pre-training, fine-tuning) and [`pm1/modalities/geno/training/config.yml`](pm1/modalities/geno/training/config.yml) (genotype encoder). Both hold the paper's values.

All stages share one train/val/test split (`SAMPLE_IDS_PATH`). It is a pickle with `train_sample_ids`, `val_sample_ids` and `test_sample_ids`, and IDs of the form `ukb_<IID>`. 

## Pipeline

```
1. Preprocess   pathway selection, genotype / phenotype / image stores
2. Encoders     pathway AE (G), category AE (P), RETFound + LoRA (I)  ->  *_EMBEDDINGS_PATH
3. Pre-train    pm1.pre_train
4. Fine-tune    pm1.fine_tune
5. Use          pm1.evaluate_pheno_pm1, pm1.get_embeddings
```

Each script's docstring lists its arguments and its input/output formats.

### 1. Preprocessing

**Pathway selection (optional).** [`data/pathways_to_traits.tsv`](data/pathways_to_traits.tsv) contains the paper's 298 Reactome pathways. Run these steps only to select pathways for other traits or cohorts. They run a GWAS on the training split, score pathways with PascalX, and keep pathways with p ≤ 0.01 for any target.

```bash
# run gwas
uv run python -m pm1.modalities.geno.gene_set.prepare_gwas_inputs make_inputs --out_dir <gwas_dir>
uv run python -m pm1.modalities.geno.gene_set.prepare_gwas_inputs plink_steps --out_dir <gwas_dir>
bash scripts/gene_set/regenie_step1.sh <gwas_dir> && sbatch --array=1-22 scripts/gene_set/regenie_step2.sh <gwas_dir>
# run pascalx
uv run python -m pm1.modalities.geno.gene_set.regenie_to_pascalx --regenie_dir <gwas_dir>/step2 --out_dir <pascalx_dir>
uv run python -m pm1.modalities.geno.gene_set.reactome_modules --gmt_path <ReactomePathways.gmt> --out_path <pascalx_dir>/reactome_modules.tsv
python -m pm1.modalities.geno.gene_set.score_genes download_annotation --out_path <pascalx_dir>/biomart_GRCh37.tsv
python -m pm1.modalities.geno.gene_set.score_genes build_ref_db --ref_panel <ref_panel>
python -m pm1.modalities.geno.gene_set.score_genes score --pheno_id <gbe_id> --gwas_dir <pascalx_dir> --out_dir <pascalx_dir> --ref_panel <ref_panel> --annotation_path <pascalx_dir>/biomart_GRCh37.tsv --modules_path <pascalx_dir>/reactome_modules.tsv
# subset pathways
uv run python -m pm1.modalities.geno.gene_set.select_pathways --pathways_dir <pascalx_dir> --modules_path <pascalx_dir>/reactome_modules.tsv --out_path <pathways.tsv>
uv run python -m pm1.modalities.geno.gene_set.gene_annotation --pathway_path <pathways.tsv> --biomart_path <pascalx_dir>/biomart_GRCh37.tsv --out_dir <pascalx_dir>
```

**Genotype store** (`GENO_DATA_PATH`): the SNPs of every pathway gene (±50 kb window), 128 per gene.

```bash
# subset variant data to genes
uv run --extra geno python -m pm1.modalities.geno.data.gene_to_snps --unique_pway_path data/pathways_to_traits.tsv --annotation_path <pascalx_dir>/gene_windows_50kb.tsv --out_dir <geno_dir>
# save to pkl
uv run python -m pm1.modalities.geno.data.save_raw_pways --out_dir <geno_dir> --pway_path data/pathways_to_traits.tsv --gene_data_path <geno_dir>/raw_gene_data.pkl
```

**Phenotype store** (`PHENO_DATA_PATH`): raw and residualized phenotypes. Residualization regresses out age, sex and PCs 1–10, using out-of-fold models on the training split. It needs the master phenotype file (`MASTER_PHENO_PATH`).

```bash
uv run python -m pm1.modalities.pheno.preprocessing.prepare_splits --out_dir <pheno_dir>
# residualize pheno
uv run python -m pm1.modalities.pheno.preprocessing.residualize --input_template "<pheno_dir>/{split}_pheno.csv" --out_dir <resid_dir>
# save to pkl
uv run python -m pm1.modalities.pheno.preprocessing.save_raw_phenotypes --raw_template "<pheno_dir>/{split}_pheno.csv" --resid_template "<resid_dir>/{split}_pheno_residualized.csv" --covar_template "<resid_dir>/{split}_pheno_covariate_preds.csv" --columns_info_path <resid_dir>/residualized_columns_info.json --out_dir <pheno_store_dir>
```

**Image store** (`IMG_DATA_PATH`). It reads images named `<dataset>_<left|right>_<id>.png` and a `phenotypes.csv` with columns `image_id`, `dataset`, `dataset_ID`, `right eye` and `split`. `pm1.modalities.img.preprocessing.ukb` renames UK Biobank images to this layout.

```bash
uv run --extra img python -m pm1.modalities.img.preprocessing.save_raw_imgs --img_data_dir <img_dir> --out_dir <img_store_dir>
```

### 2. Modality encoders

```bash
# genotype: pathway autoencoder -> <geno_ckpt_dir>/exp1/pway_emb_data.pkl (GENO_EMBEDDINGS_PATH)
OMP_NUM_THREADS=8 uv run torchrun --nproc_per_node=2 -m pm1.modalities.geno.training.train_pathways --exp_id 1 --pheno_aux True --pway_path data/pathways_to_traits.tsv --gene_data_path <geno_dir>/raw_gene_data.pkl --ckpt_base_dir <geno_ckpt_dir>
uv run python -m pm1.modalities.geno.training.get_embeddings --exp_id 1 --pway_path data/pathways_to_traits.tsv --gene_data_path <geno_dir>/raw_gene_data.pkl --ckpt_base_dir <geno_ckpt_dir>

# phenotype: one autoencoder per category -> <pheno_emb_dir>/pheno_latents_no_mask_{category}.pkl (PHENO_EMBEDDINGS_PATH, "{}" = category)
uv run python -m pm1.modalities.pheno.fit_categories --residualized --train_file <resid_dir>/train_pheno_residualized.csv --val_file <resid_dir>/val_pheno_residualized.csv --columns_info_file <resid_dir>/residualized_columns_info.json --save_dir <pheno_run_dir>
uv run python -m pm1.modalities.pheno.extract_category_embeddings --model_path <pheno_run_dir>/<run>/best_model.pth --data_file <resid_dir>/train_pheno_residualized.csv,<resid_dir>/val_pheno_residualized.csv,<resid_dir>/test_pheno_residualized.csv --output_dir <pheno_emb_dir> --dataset_id ukb --mask_all_target_phenotypes_and_related_one_by_one

# retina: LoRA-adapted RETFound, 4x4 grid of tile embeddings per eye (IMG_EMBEDDINGS_PATH, "{}" = tile id)
uv run --extra img python -m pm1.modalities.img.encoder.ukb_adapt_pretrain --target_data_dir <img_dir> --norm_pix_loss
for side in left right; do
  uv run --extra img python -m pm1.modalities.img.encoder.img_to_emb --data-path <img_dir> --lora-adapter-dir ukb_adapt_output/lora_full_mae_adapters_final --token-pool-grid 4 --side $side
done
```

The phenotype extraction also writes embeddings in which each target trait and its leakage fields ([`target_avoid_inputs.py`](pm1/modalities/pheno/target_avoid_inputs.py)) are hidden. Fine-tuning uses these automatically. The 21 phenotype categories are listed in [`data/gbe_category_mapping.csv`](data/gbe_category_mapping.csv). To initialise PM1's genotype decoder from the pathway autoencoder, set `GENO_DECODER_CKPT_DIR=<geno_ckpt_dir>/exp1`.

### 3. Pre-training

```bash
OMP_NUM_THREADS=8 uv run torchrun --nproc_per_node=2 -m pm1.pre_train --exp_id 1
```

The run writes `${OUT_PATH}/exp_1/`, which holds `config.yaml`, `standard_stats/` and `checkpoints/best_model_pretraining.pt`.

### 4. Fine-tuning

```bash
uv run python -m pm1.fine_tune --exp_id 1 --mod pheno --pheno_id HC434
```

This trains a prediction head on the target's phenotype-category token. Each input modality is hidden per individual with probability `--modality_mask_prob` (default 0.5). Training uses class-weighted BCE, offset by the covariate-only logit. Early stopping uses the validation ROC-AUC with all modalities visible.

Other flags are `--lr`, `--batch_size`, `--patience` and `--epochs`; their defaults are in `pm1/config.yml`. The best checkpoint is `checkpoints/best_model_ft_pheno_HC434_<ft_hash>.pt`.

### 5. Evaluation and embeddings

```bash
# test ROC-AUC for every input combination (P, G, I, P+G, P+I, G+I, P+G+I)
uv run python -m pm1.evaluate_pheno_pm1 --exp_id 1 --mod pheno --pheno_id HC434 --ft_id <ft_hash>
# patient embeddings (CLS token and per-modality pooled tokens)
uv run python -m pm1.get_embeddings --exp_id 1
```

## Data and model weights

UK Biobank data is available through an access application at <https://www.ukbiobank.ac.uk>. UK Biobank data and models trained on it, including the PM1 and encoder checkpoints and the sample split, cannot be redistributed ([UK Biobank AI policy](https://community.ukbiobank.ac.uk/hc/en-gb/articles/21922841787293-Use-of-Artificial-Intelligence-AI-applications-and-models)).

## License

The code is released under the [MIT License](LICENSE). The RETFound / MAE model code in `pm1/modalities/img/encoder/` is licensed under [CC BY-NC 4.0](pm1/modalities/img/encoder/retfound/LICENSE).

## Citation

```bibtex
@article{pm1_2026,
  title         = {PM1: A Multimodal Foundation Model for Genomes, Phenotypes, and Images at Biobank Scale},
  author        = {Thomassin, Christophe and Comajoan Cara, Marçal and Geleta, Margarita and Bonet, David and Oriol Sabat, Benet and Mas Montserrat, Daniel and Ioannidis, Alexander G.},
  journal       = {arXiv preprint arXiv:2612.12226},
  year          = {2026},
  eprint        = {2612.12226},
  archivePrefix = {arXiv},
  doi           = {10.48550/arXiv.2612.12226},
  url           = {https://arxiv.org/abs/2612.12226}
}
```
