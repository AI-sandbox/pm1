"""PascalX gene and pathway scoring of one phenotype's GWAS summary statistics.

Runs in a separate PascalX environment, not the pm1 uv env: PascalX 0.0.5 needs a compiled C++
library and pins ``numpy<1.25`` / ``scipy<1.11``. Install (Python 3.10, g++, make, Boost):

    git clone https://github.com/BergmannLab/PascalX.git   # paper: commit 79ecec6
    cd PascalX && make all && pip install ./python && pip install fire pandas
    export LD_LIBRARY_PATH="$PWD/build/lib:$LD_LIBRARY_PATH"

Reference panel: 1000 Genomes phase 3 EUR, GRCh37, built with PascalX's helper script
(``bash misc/get1KGGRCh37.sh /path/to/ref_panel EUR <n_jobs> tped`` from the PascalX clone),
giving the prefix ``/path/to/ref_panel/EUR.1KG.GRCh37``.

Commands (run from the repo root with the PascalX env's python):

``download_annotation``  biomart GRCh37 protein-coding gene annotation (``biomart_GRCh37.tsv``,
    headerless: ensembl_id, chr, tx_start, tx_end, strand, symbol, band; one row per transcript).
``build_ref_db``         index the reference panel once (writes ``.db``/``.idx.gz``; takes hours).
``score``                gene scores (chi2sum, 50 kb window, 99% variance cutoff) and pathway
    scores (chi2rank) for one phenotype.

Example:
    python -m pm1.modalities.geno.gene_set.score_genes download_annotation \
        --out_path /path/to/pascalx/biomart_GRCh37.tsv
    python -m pm1.modalities.geno.gene_set.score_genes build_ref_db \
        --ref_panel /path/to/ref_panel/EUR.1KG.GRCh37 --threads 24
    python -m pm1.modalities.geno.gene_set.score_genes score \
        --pheno_id HC434 --gwas_dir /path/to/pascalx --out_dir /path/to/pascalx \
        --ref_panel /path/to/ref_panel/EUR.1KG.GRCh37 \
        --annotation_path /path/to/pascalx/biomart_GRCh37.tsv \
        --modules_path /path/to/pascalx/reactome_modules.tsv --threads 28

Inputs of ``score``:
    ``<gwas_dir>/{pheno_id}.pascalx.clean.tsv`` from ``regenie_to_pascalx`` (rsid, a1, a2, beta, p).

Outputs of ``score`` in ``out_dir``:
    ``gene_scores_{pheno_id}.tsv``  PascalX gene scores.
    ``{pheno_id}.pathways.csv``     tab-separated, columns ``pathway, p, n_genes, genes, gene_p``
        (``;``-joined), sorted by p; input of ``select_pathways``.
"""
import logging
from pathlib import Path

import pandas as pd
from fire import Fire

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

WINDOW = 50_000
VARCUTOFF = 0.99


def download_annotation(
    out_path: str, version: str = "GRCh37", genetype: str = "protein_coding"
) -> None:
    """Download the Ensembl biomart gene annotation via PascalX.

    Args:
        out_path: output TSV.
        version: genome build, ``GRCh37`` (paper) or ``GRCh38``.
        genetype: comma-separated biomart biotypes.
    """
    from PascalX.genome import genome

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    genome().get_ensembl_annotation(out_path, genetype=genetype, version=version)
    log.info("Wrote %s", out_path)


def build_ref_db(ref_panel: str, threads: int = 24) -> None:
    """Index the PascalX reference panel (first ``load_refpanel`` call builds the SNP DB).

    Args:
        ref_panel: reference panel prefix, e.g. ``/path/to/ref_panel/EUR.1KG.GRCh37``.
        threads: parallel chromosomes.
    """
    from PascalX import genescorer

    gscorer = genescorer.chi2sum(window=WINDOW, varcutoff=VARCUTOFF)
    log.info("Loading reference panel %s (builds the DB on first use)", ref_panel)
    gscorer.load_refpanel(ref_panel, parallel=threads)
    log.info("Reference panel DB ready")


def score(
    pheno_id: str,
    gwas_dir: str,
    out_dir: str,
    ref_panel: str,
    annotation_path: str,
    modules_path: str,
    threads: int = 28,
) -> None:
    """Score genes and pathways for one phenotype.

    Args:
        pheno_id: phenotype ID; reads ``<gwas_dir>/{pheno_id}.pascalx.clean.tsv``.
        gwas_dir: directory with the cleaned PascalX GWAS files.
        out_dir: output directory.
        ref_panel: reference panel prefix (1KG EUR GRCh37 in the paper).
        annotation_path: biomart annotation from ``download_annotation``.
        modules_path: modules TSV from ``reactome_modules``.
        threads: PascalX ``parallel``.
    """
    from PascalX import genescorer, pathway

    out_dir_p = Path(out_dir)
    out_dir_p.mkdir(parents=True, exist_ok=True)

    gscorer = genescorer.chi2sum(window=WINDOW, varcutoff=VARCUTOFF)
    log.info("Loading reference panel %s", ref_panel)
    gscorer.load_refpanel(ref_panel, parallel=threads)
    log.info("Loading annotation %s", annotation_path)
    gscorer.load_genome(annotation_path)
    gwas_path = Path(gwas_dir) / f"{pheno_id}.pascalx.clean.tsv"
    log.info("Loading GWAS %s", gwas_path)
    gscorer.load_GWAS(str(gwas_path), rscol=0, a1col=None, a2col=None, bcol=3, pcol=4, header=False)

    log.info("Scoring genes for %s", pheno_id)
    gscorer.score_all(parallel=threads)
    gene_out = out_dir_p / f"gene_scores_{pheno_id}.tsv"
    gscorer.save_scores(str(gene_out))
    log.info("Wrote %s", gene_out)

    log.info("Scoring pathways for %s", pheno_id)
    pscorer = pathway.chi2rank(gscorer)
    modules = pscorer.load_modules(modules_path, ncol=0, fcol=2, symbol=True)
    result = pscorer.score(modules, parallel=threads)
    rows = [
        {
            "pathway": pid,
            "p": pval,
            "n_genes": len(genes),
            "genes": ";".join(map(str, genes)),
            "gene_p": ";".join(map(str, gene_p)),
        }
        for pid, genes, gene_p, pval in result[0]
    ]
    df = pd.DataFrame(rows).sort_values("p", ascending=True)
    path_out = out_dir_p / f"{pheno_id}.pathways.csv"
    df.to_csv(path_out, sep="\t", index=False)
    log.info("Wrote %s (%d pathways)", path_out, len(df))


if __name__ == "__main__":
    Fire({"download_annotation": download_annotation, "build_ref_db": build_ref_db, "score": score})
