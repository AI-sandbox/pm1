"""Build PM1's phenotype inputs from a UK Biobank-style master phenotype file.

Pipeline (run from the repo root):

1. ``prepare_splits``       master file -> cleaned per-split CSVs (``ID``, covariates, one column per GBE id)
2. ``residualize``          per-split CSVs -> covariate-residualized per-split CSVs + columns-info JSON
                            (inputs of ``pm1.modalities.pheno.fit_categories --residualized``)
3. ``save_raw_phenotypes``  raw + residualized + covariate-prediction CSVs -> phenotype store
                            (``PHENO_DATA_PATH``: pickled meta + ``.dat`` memmaps)
"""
