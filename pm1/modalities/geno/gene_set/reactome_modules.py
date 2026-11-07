"""Convert the Reactome GMT file into the PascalX modules TSV.

Keeps human pathways (stable ID ``R-HSA-*``) with ``min_genes``-``max_genes`` member genes
(2-300 in the paper) and writes one line per pathway: ``stable_id, name, gene1, gene2, ...``
(tab-separated, no header; PascalX reads it with ``ncol=0, fcol=2``).

Get the GMT from https://reactome.org/download/current/ReactomePathways.gmt.zip (the paper used the
file downloaded on 2025-11-27).

Example:
    uv run python -m pm1.modalities.geno.gene_set.reactome_modules \
        --gmt_path /path/to/ReactomePathways.gmt --out_path /path/to/pascalx/reactome_modules.tsv
"""
import logging
from pathlib import Path

from fire import Fire

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def main(
    gmt_path: str,
    out_path: str,
    min_genes: int = 2,
    max_genes: int = 300,
    id_prefix: str = "R-HSA-",
) -> None:
    """Filter the GMT and write the modules TSV.

    Args:
        gmt_path: Reactome GMT (``name <tab> stable_id <tab> genes...``).
        out_path: output modules TSV.
        min_genes: minimum number of genes per pathway (inclusive).
        max_genes: maximum number of genes per pathway (inclusive).
        id_prefix: stable-ID prefix to keep (``R-HSA-`` = Homo sapiens).
    """
    out_path_p = Path(out_path)
    out_path_p.parent.mkdir(parents=True, exist_ok=True)
    n_total = n_kept = 0
    with open(gmt_path) as f_in, out_path_p.open("w") as f_out:
        for line in f_in:
            n_total += 1
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            name, stable_id, genes = parts[0], parts[1] or "NA", parts[2:]
            if not stable_id.startswith(id_prefix):
                continue
            if not (min_genes <= len(genes) <= max_genes):
                continue
            f_out.write("\t".join([stable_id, name] + genes) + "\n")
            n_kept += 1
    log.info("Kept %d of %d pathways -> %s", n_kept, n_total, out_path_p)


if __name__ == "__main__":
    Fire(main)
