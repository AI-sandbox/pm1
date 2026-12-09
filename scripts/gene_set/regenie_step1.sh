#!/bin/bash
# regenie step 1 (whole-genome ridge regression) for the PM1 gene-set GWAS.
#
# Usage:
#   bash scripts/gene_set/regenie_step1.sh /path/to/gwas
#   sbatch scripts/gene_set/regenie_step1.sh /path/to/gwas
#
# /path/to/gwas is the --out_dir of pm1.modalities.geno.gene_set.prepare_gwas_inputs
# (needs step1_merged.{pgen,pvar,psam}, pheno.tsv, covar.tsv).
# Writes /path/to/gwas/step1_results_pred.list (+ .loco files) for regenie_step2.sh.
#
# Optional env vars:
#   REGENIE     regenie binary (default: regenie on PATH; the paper used regenie v4.1)
#   THREADS     --threads (default: 32)
#   PHENO_COLS  comma-separated phenotype columns (default: the 9 PM1 targets)
#   COVAR_COLS  comma-separated covariate columns (default: age,sex,Global_PC1..Global_PC10)
#
# Example SLURM header (paper resources; adapt or remove):
#SBATCH --job-name=regenie_step1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=256gb
#SBATCH --time=1-00:00:00
set -euo pipefail

if [ $# -lt 1 ]; then
  echo "Usage: $0 GWAS_DIR" >&2
  exit 1
fi
GWAS_DIR="$1"
REGENIE="${REGENIE:-regenie}"
THREADS="${THREADS:-32}"
PHENO_COLS="${PHENO_COLS:-HC434,BIN_FC1006148,BIN_FC2006148,BIN_FC4006148,HC299,HC1578,HC326,HC710,HC1584}"
COVAR_COLS="${COVAR_COLS:-age,sex,Global_PC1,Global_PC2,Global_PC3,Global_PC4,Global_PC5,Global_PC6,Global_PC7,Global_PC8,Global_PC9,Global_PC10}"

date
"$REGENIE" \
  --step 1 \
  --bt \
  --pgen "$GWAS_DIR/step1_merged" \
  --phenoFile "$GWAS_DIR/pheno.tsv" \
  --covarFile "$GWAS_DIR/covar.tsv" \
  --phenoColList "$PHENO_COLS" \
  --covarColList "$COVAR_COLS" \
  --bsize 1000 \
  --threads "$THREADS" \
  --out "$GWAS_DIR/step1_results"
date
