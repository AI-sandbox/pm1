"""PascalX gene-set analysis that selects PM1's genotype pathway tokens.

Pipeline (run from the repo root; shell steps live in ``scripts/gene_set/``):

1. ``prepare_gwas_inputs make_inputs``  master phenotype file -> pheno/covar/keep TSVs (train split).
2. ``prepare_gwas_inputs plink_steps``  plink2 subsetting, QC + LD pruning, merge for regenie step 1.
3. ``scripts/gene_set/regenie_step1.sh`` and ``regenie_step2.sh``  GWAS per phenotype and chromosome.
4. ``regenie_to_pascalx``               per-chromosome ``.regenie`` -> cleaned PascalX GWAS input.
5. ``reactome_modules``                 Reactome GMT -> PascalX modules TSV (2-300 genes, R-HSA-*).
6. ``score_genes``                      PascalX gene + pathway scoring per phenotype (separate env).
7. ``select_pathways``                  keep pathways with p <= 0.01 for >= 1 phenotype -> pathway TSV.
8. ``gene_annotation``                  biomart GRCh37 annotation -> gene annotation / window TSVs.

The pathway TSV feeds ``pm1.modalities.geno.data.gene_to_snps`` (``--unique_pway_path``) and the
gene windows TSV is its ``--annotation_path``.
"""

PM1_PHENO_IDS = [
    "HC434",          # macular degeneration
    "BIN_FC1006148",  # diabetic eye disease
    "BIN_FC2006148",  # glaucoma
    "BIN_FC4006148",  # cataract
    "HC299",          # heart failure
    "HC1578",         # ischaemic stroke
    "HC326",          # heart attack
    "HC710",          # dementia
    "HC1584",         # Alzheimer's disease
]


def as_list(ids: str | list[str] | tuple[str, ...] | None) -> list[str]:
    """Normalize a fire CLI value (``"A,B"``, ``[A,B]`` or a list) to a list of strings."""
    if ids is None:
        return list(PM1_PHENO_IDS)
    if isinstance(ids, str):
        return [s.strip() for s in ids.split(",") if s.strip()]
    return [str(s) for s in ids]
