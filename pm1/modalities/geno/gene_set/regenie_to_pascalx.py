"""Convert per-chromosome regenie step-2 results into cleaned PascalX GWAS inputs.

For every phenotype, ``chr{1..22}_{pheno}.regenie`` are concatenated (chromosome order) and
converted to the headerless 5-column file PascalX reads (``rsid, a1, a2, beta, p``):
``a1 = ALLELE1`` (tested allele), ``a2 = ALLELE0``, ``p = 10^-LOG10P``. Rows with missing values,
non-SNV alleles (anything but A/C/G/T) or p outside (0, 1] are dropped.

Example:
    uv run python -m pm1.modalities.geno.gene_set.regenie_to_pascalx \
        --regenie_dir /path/to/gwas/step2 --out_dir /path/to/pascalx

Input:
    ``<regenie_dir>/chr{c}_{pheno}.regenie`` (whitespace-separated, regenie columns ``ID``,
    ``ALLELE0``, ``ALLELE1``, ``BETA``, ``LOG10P``, ...) as written by
    ``scripts/gene_set/regenie_step2.sh``.

Output:
    ``<out_dir>/{pheno}.pascalx.clean.tsv`` (tab-separated, no header), input of ``score_genes``.
"""
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from fire import Fire

from . import as_list

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

ALLOWED_ALLELES = {"A", "C", "G", "T"}


def merge_chromosomes(regenie_dir: Path, pheno_id: str, chroms: list[int]) -> pd.DataFrame:
    """Concatenate the per-chromosome regenie results of one phenotype."""
    dfs = []
    for c in chroms:
        path = regenie_dir / f"chr{c}_{pheno_id}.regenie"
        if not path.exists():
            log.warning("Missing %s, skipping", path)
            continue
        dfs.append(pd.read_csv(path, sep=r"\s+"))
    if not dfs:
        raise FileNotFoundError(f"No chr*_{pheno_id}.regenie files in {regenie_dir}")
    return pd.concat(dfs, ignore_index=True)


def regenie_to_pascalx(df: pd.DataFrame) -> pd.DataFrame:
    """Map regenie columns to PascalX ``rsid, a1, a2, beta, p`` and drop unusable rows."""
    out = pd.DataFrame({
        "rsid": df["ID"].astype(str).str.strip(),
        "a1": df["ALLELE1"].astype(str).str.strip(),
        "a2": df["ALLELE0"].astype(str).str.strip(),
        "beta": df["BETA"].astype(float),
        "p": np.power(10.0, -df["LOG10P"].astype(float)),
    })
    # missing IDs/alleles become the strings "nan"/"NA"/"" after astype(str)
    out = out.replace({"": np.nan, "NA": np.nan, "nan": np.nan})
    out = out.replace([np.inf, -np.inf], np.nan).dropna()
    out = out[out["a1"].isin(ALLOWED_ALLELES) & out["a2"].isin(ALLOWED_ALLELES)]
    out = out[(out["p"] > 0) & (out["p"] <= 1)]
    return out


def main(
    regenie_dir: str,
    out_dir: str,
    pheno_ids: str | list[str] | None = None,
    chroms: str = "1-22",
) -> None:
    """Write ``{pheno}.pascalx.clean.tsv`` for every phenotype.

    Args:
        regenie_dir: directory with ``chr{c}_{pheno}.regenie`` files.
        out_dir: output directory.
        pheno_ids: phenotypes, comma-separated (default: the 9 PM1 targets).
        chroms: chromosome range ``"start-end"``.
    """
    lo, hi = (int(x) for x in str(chroms).split("-"))
    regenie_dir_p, out_dir_p = Path(regenie_dir), Path(out_dir)
    out_dir_p.mkdir(parents=True, exist_ok=True)
    for pheno_id in as_list(pheno_ids):
        merged = merge_chromosomes(regenie_dir_p, pheno_id, list(range(lo, hi + 1)))
        out = regenie_to_pascalx(merged)
        out_path = out_dir_p / f"{pheno_id}.pascalx.clean.tsv"
        out.to_csv(out_path, sep="\t", index=False, header=False)
        log.info("%s: %d variants in, %d written -> %s", pheno_id, len(merged), len(out), out_path)


if __name__ == "__main__":
    Fire(main)
