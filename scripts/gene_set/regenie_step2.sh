#!/bin/bash
# regenie step 2 (single-variant association tests, binary traits) for one chromosome.
#
# Usage:
#   bash scripts/gene_set/regenie_step2.sh /path/to/gwas 22                # one chromosome
#   for c in $(seq 1 22); do bash scripts/gene_set/regenie_step2.sh /path/to/gwas $c; done
#   sbatch --array=1-22 scripts/gene_set/regenie_step2.sh /path/to/gwas  # chromosome = array index
#
# /path/to/gwas is the --out_dir of pm1.modalities.geno.gene_set.prepare_gwas_inputs
# (needs pgen/chr{c}.{pgen,pvar,psam}, pheno.tsv, covar.tsv) after regenie_step1.sh.
# Writes /path/to/gwas/step2/chr{c}_{pheno}.regenie for every phenotype, the input of
# pm1.modalities.geno.gene_set.regenie_to_pascalx (and of save_raw_pways --gwas_dir).
#
# Optional env vars:
#   REGENIE     regenie binary (default: regenie on PATH; the paper used regenie v4.1)
#   THREADS     --threads (default: 14)
#   PHENO_COLS  comma-separated phenotype columns (default: the 9 PM1 targets)
#   COVAR_COLS  comma-separated covariate columns (default: age,sex,Global_PC1..Global_PC10)
#
# Example SLURM header (paper resources; adapt or remove):
#SBATCH --job-name=regenie_step2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128gb
#SBATCH --time=0-01:00:00
#SBATCH --array=1-22
set -euo pipefail

if [ $# -lt 1 ]; then
  echo "Usage: $0 GWAS_DIR [CHR]  (CHR defaults to \$SLURM_ARRAY_TASK_ID)" >&2
  exit 1
fi
GWAS_DIR="$1"
CHR="${2:-${SLURM_ARRAY_TASK_ID:-}}"
if [ -z "$CHR" ]; then
  echo "No chromosome given: pass CHR or run as a SLURM array job" >&2
  exit 1
fi
REGENIE="${REGENIE:-regenie}"
THREADS="${THREADS:-14}"
PHENO_COLS="${PHENO_COLS:-HC434,BIN_FC1006148,BIN_FC2006148,BIN_FC4006148,HC299,HC1578,HC326,HC710,HC1584}"
COVAR_COLS="${COVAR_COLS:-age,sex,Global_PC1,Global_PC2,Global_PC3,Global_PC4,Global_PC5,Global_PC6,Global_PC7,Global_PC8,Global_PC9,Global_PC10}"

mkdir -p "$GWAS_DIR/step2"
date
"$REGENIE" \
  --step 2 \
  --bt \
  --pgen "$GWAS_DIR/pgen/chr$CHR" \
  --phenoFile "$GWAS_DIR/pheno.tsv" \
  --covarFile "$GWAS_DIR/covar.tsv" \
  --phenoColList "$PHENO_COLS" \
  --covarColList "$COVAR_COLS" \
  --pred "$GWAS_DIR/step1_results_pred.list" \
  --bsize 400 \
  --threads "$THREADS" \
  --out "$GWAS_DIR/step2/chr$CHR"
date
