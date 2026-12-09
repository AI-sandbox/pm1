"""Build the gene annotation TSV (gene coordinates + 50 kb windows) for the selected pathways.

For every gene in the pathway TSV, the biomart rows (one per transcript) are collapsed to the gene's
span (min start, max end) and padded by ``window`` bp on each side (start clipped at 1). Genes
without an annotation are dropped.

Example:
    uv run python -m pm1.modalities.geno.gene_set.gene_annotation \
        --pathway_path /path/to/pathways.tsv \
        --biomart_path /path/to/pascalx/biomart_GRCh37.tsv --out_dir /path/to/pascalx

Inputs:
    pathway_path: pathway TSV from ``select_pathways`` (``genes`` column, Python-literal lists).
    biomart_path: annotation from ``score_genes download_annotation`` (tab-separated, columns
        ensembl_id, chr, start, end, strand, symbol[, band]; headerless unless ``--has_header``).

Outputs in ``out_dir`` (``50kb`` = ``window // 1000``):
    ``gene_windows_50kb.tsv``  header ``symbol, chr, start, end, start_w, end_w``; pass it as
        ``--annotation_path`` to ``pm1.modalities.geno.data.gene_to_snps``.
    ``gene_ranges.tsv``        headerless ``chr, start_w, end_w, symbol`` (e.g. for plink2 ``--extract range``).
"""
import ast
import logging
from pathlib import Path

import pandas as pd
from fire import Fire

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def main(
    pathway_path: str,
    biomart_path: str,
    out_dir: str,
    window: int = 50_000,
    has_header: bool = False,
) -> None:
    """Write the gene window and range TSVs.

    Args:
        pathway_path: pathway TSV with a ``genes`` column.
        biomart_path: biomart gene annotation.
        out_dir: output directory.
        window: bp added on each side of the gene.
        has_header: whether ``biomart_path`` has a header line.
    """
    pway_df = pd.read_csv(pathway_path, sep="\t")
    all_genes = sorted({g for gl in pway_df["genes"].apply(ast.literal_eval) for g in gl})
    log.info("%d unique genes in %s", len(all_genes), pathway_path)

    anno_df = pd.read_csv(biomart_path, sep="\t", header=0 if has_header else None).iloc[:, :6]
    anno_df.columns = ["gene_id", "chr", "start", "end", "strand", "symbol"]
    anno_df["symbol"] = anno_df["symbol"].astype(str)

    gene_df = (
        pd.DataFrame({"symbol": all_genes})
        .merge(anno_df[["symbol", "chr", "start", "end"]], on="symbol", how="left")
        .dropna(subset=["chr", "start", "end"])
        .groupby("symbol", as_index=False)
        .agg(chr=("chr", "first"), start=("start", "min"), end=("end", "max"))
    )
    # the left merge turns columns into floats when genes are missing; keep integer coordinates
    gene_df[["chr", "start", "end"]] = gene_df[["chr", "start", "end"]].astype(int)
    missing = sorted(set(all_genes) - set(gene_df["symbol"]))
    if missing:
        log.warning("%d genes without annotation dropped: %s", len(missing), missing[:20])
    gene_df["start_w"] = (gene_df["start"] - window).clip(lower=1)
    gene_df["end_w"] = gene_df["end"] + window

    out_dir_p = Path(out_dir)
    out_dir_p.mkdir(parents=True, exist_ok=True)
    windows_path = out_dir_p / f"gene_windows_{window // 1000}kb.tsv"
    gene_df.to_csv(windows_path, sep="\t", index=False)
    range_path = out_dir_p / "gene_ranges.tsv"
    gene_df[["chr", "start_w", "end_w", "symbol"]].to_csv(
        range_path, sep="\t", header=False, index=False
    )
    log.info("Wrote %d genes -> %s, %s", len(gene_df), windows_path, range_path)


if __name__ == "__main__":
    Fire(main)
