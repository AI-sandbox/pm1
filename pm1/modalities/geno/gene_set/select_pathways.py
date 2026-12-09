"""Select pathways significant for at least one target phenotype -> PM1 pathway TSV.

A pathway is kept if its PascalX pathway p-value is ``<= sig_level`` (0.01 in the paper) for at
least one phenotype. Per pathway, the phenotypes it was selected for, their p-values and the union of
member genes (PascalX metagenes ``METAGENE:<A>_<B>`` are split into their genes) are aggregated.
Rows are sorted by the number of phenotypes (descending); this row order is the genotype token order.

Example:
    uv run python -m pm1.modalities.geno.gene_set.select_pathways \
        --pathways_dir /path/to/pascalx --modules_path /path/to/pascalx/reactome_modules.tsv \
        --out_path /path/to/pathways.tsv

Inputs:
    ``<pathways_dir>/{pheno}.pathways.csv`` from ``score_genes score`` (tab-separated; ``pathway``,
    ``p``, ``genes`` (``;``-joined)); modules TSV from ``reactome_modules`` (for pathway names).

Output (same format as ``data/pathways_to_traits.tsv``):
    tab-separated, columns ``pathway, name, phenos, p_list, genes, n_phenos``; list columns are
    Python-literal strings (read back with ``ast.literal_eval``). Input of
    ``pm1.modalities.geno.data.gene_to_snps --unique_pway_path``.
"""
import logging
from pathlib import Path

import pandas as pd
from fire import Fire

from . import as_list

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def expand_gene_token(token: str) -> list[str]:
    """Return the gene symbols of a PascalX gene token (metagenes are split into their genes)."""
    if not isinstance(token, str):
        return []
    token = token.strip()
    if not token:
        return []
    if token.startswith("METAGENE"):
        # METAGENE:<geneA>_<geneB>_...
        if ":" in token:
            meta = token.split(":", 1)[1]
        elif "|" in token:
            meta = token.split("|", 1)[1]
        else:
            return []
        return [g.strip() for g in meta.split("_") if g.strip()]
    return [token]


def merge_genes(series: pd.Series) -> list[str]:
    """Union of the ``;``-joined gene lists of one pathway across phenotypes, first-seen order."""
    seen: set[str] = set()
    out: list[str] = []
    for cell in series.dropna():
        if not isinstance(cell, str):
            continue
        for token in cell.split(";"):
            for g in expand_gene_token(token):
                if g not in seen:
                    seen.add(g)
                    out.append(g)
    return out


def load_pathway_names(modules_path: str | Path) -> dict[str, str]:
    """Map stable ID -> pathway name from the modules TSV (``stable_id, name, genes...``)."""
    names = {}
    with open(modules_path) as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                names[parts[0]] = parts[1]
    return names


def select_pathways(
    pathways_dir: str | Path, pheno_ids: list[str], sig_level: float = 0.01
) -> pd.DataFrame:
    """Collect significant pathways over phenotypes and aggregate them per pathway."""
    all_sig = []
    for i, pheno_id in enumerate(pheno_ids):
        df = pd.read_csv(Path(pathways_dir) / f"{pheno_id}.pathways.csv", sep="\t")
        df = df.dropna(subset=["p"])
        sig_df = df[df["p"] <= sig_level].copy()
        sig_df["pheno"] = pheno_id
        sig_df["pheno_idx"] = i
        log.info("%s: %d of %d pathways with p <= %g", pheno_id, len(sig_df), len(df), sig_level)
        all_sig.append(sig_df)
    pway_df = pd.concat(all_sig, ignore_index=True)

    return (
        pway_df
        .sort_values(["pathway", "pheno"])
        .groupby("pathway", as_index=False)
        .agg(
            phenos=("pheno", lambda x: list(x)),
            p_list=("p", lambda x: list(x)),
            genes=("genes", merge_genes),
            n_phenos=("pheno", "nunique"),
        )
        .sort_values("n_phenos", ascending=False)
        .reset_index(drop=True)
    )


def main(
    pathways_dir: str,
    modules_path: str,
    out_path: str,
    pheno_ids: str | list[str] | None = None,
    sig_level: float = 0.01,
) -> None:
    """Write the pathway TSV.

    Args:
        pathways_dir: directory with ``{pheno}.pathways.csv`` from ``score_genes score``.
        modules_path: modules TSV from ``reactome_modules`` (pathway names).
        out_path: output pathway TSV.
        pheno_ids: phenotypes, comma-separated (default: the 9 PM1 targets).
        sig_level: keep pathways with p <= sig_level for at least one phenotype.
    """
    unique_df = select_pathways(pathways_dir, as_list(pheno_ids), sig_level)
    names = load_pathway_names(modules_path)
    unique_df.insert(1, "name", unique_df["pathway"].map(names))
    if unique_df["name"].isna().any():
        log.warning("%d pathways without a name in %s", unique_df["name"].isna().sum(), modules_path)

    n_genes = [len(g) for g in unique_df["genes"]]
    log.info(
        "%d pathways, %d unique genes (max %d, mean %.1f genes per pathway)",
        len(unique_df), len({g for gl in unique_df["genes"] for g in gl}),
        max(n_genes), sum(n_genes) / len(n_genes),
    )
    out_path_p = Path(out_path)
    out_path_p.parent.mkdir(parents=True, exist_ok=True)
    unique_df.to_csv(out_path_p, sep="\t", index=False)
    log.info("Wrote %s", out_path_p)


if __name__ == "__main__":
    Fire(main)
