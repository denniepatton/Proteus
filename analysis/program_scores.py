"""ssGSEA scores of gene programs (signatures, pathways) in measured and predicted expression.

A program's score in a sample is its single-sample GSEA enrichment score
(ES) over that sample's expression values; for predictions, over the
predictive means. It is the raw ES, a property of one sample, not gseapy's
NES, which divides by the range of the scores of one call.

Measured RNA and predictions of one analysis are ranked over one gene
universe (``ranking_universe``), and a program's members are its genes in
that universe, the same for every matrix compared.

Tables and statistical models use the ES. Figures show its z-score
(``zscore_rows``): across the displayed samples for a matched comparison of
measured and predicted scores, each on its own, and against one shared
reference population where groups or visits are compared.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

__all__ = [
    "SHORTLIST_MIN_SIZE", "HALLMARK_MIN_SIZE", "SSGSEA_WEIGHT", "ranking_universe", "program_members", "ssgsea_enrichment",
    "score_expression", "zscore_rows", "write_score_tables",
]

# Fewest members of a program inside the ranking universe for it to be scored.
SHORTLIST_MIN_SIZE = 3
HALLMARK_MIN_SIZE = 10
# The exponent of gseapy.ssgsea's default call (sample_norm_method="rank", correl_norm_type="rank").
SSGSEA_WEIGHT = 0.25


def ranking_universe(*tables: pd.DataFrame) -> pd.Index:
    """Genes with a finite value in every sample of every table, in the order of the first table.

    One universe is shared by the measured RNA and the predictions of an
    analysis, so that every sample is ranked over the same genes.
    """
    if not tables:
        raise ValueError("A ranking universe needs at least one expression table.")
    genes = pd.Index([str(gene) for gene in tables[0].index])
    for table in tables:
        values = table.to_numpy(dtype=np.float64)
        complete = pd.Index([str(gene) for gene in table.index])[np.isfinite(values).all(axis=1)]
        genes = genes[genes.isin(complete)]
    if genes.has_duplicates:
        raise ValueError("Gene names repeat in an expression table.")
    return genes


def program_members(gene_sets: Mapping[str, Sequence[str]], universe: pd.Index, min_size: int) -> Dict[str, List[str]]:
    """Each program's genes within ``universe``, for the programs keeping at least ``min_size`` of them."""
    present = set(universe)
    members = {name: [gene for gene in dict.fromkeys(str(gene) for gene in genes) if gene in present] for name, genes in gene_sets.items()}
    return {name: genes for name, genes in members.items() if len(genes) >= min_size}


def _membership(members: Mapping[str, Sequence[str]], universe: pd.Index) -> np.ndarray:
    matrix = np.zeros((len(members), len(universe)), dtype=np.float64)
    for row, genes in enumerate(members.values()):
        matrix[row, universe.get_indexer(list(genes))] = 1.0
    return matrix


def _enrichment(values: np.ndarray, membership: np.ndarray) -> np.ndarray:
    """(programs, samples) ssGSEA enrichment scores of a complete (genes, samples) matrix.

    The ES of gseapy.ssgsea's default call is the sum over the ranked gene
    list of the weighted hit distribution minus the miss distribution. A
    gene at ascending rank r is counted in r of those partial sums, so the
    sum has the closed form used here:

        ES = sum_G(w r) / sum_G(w) - (N (N + 1) / 2 - sum_G(r)) / (N - |G|),   w = r ** SSGSEA_WEIGHT.

    Tied genes share their mean rank, so the score does not depend on the
    order in which genes are listed; gseapy places ties in input order and
    agrees exactly where a sample has no ties.
    """
    n_genes = values.shape[0]
    ranks = pd.DataFrame(values).rank(axis=0, method="average").to_numpy(dtype=np.float64)
    weights = ranks ** SSGSEA_WEIGHT
    set_size = membership.sum(axis=1)[:, None]
    hits = (membership @ (weights * ranks)) / (membership @ weights)
    misses = (n_genes * (n_genes + 1) / 2.0 - membership @ ranks) / (n_genes - set_size)
    return hits - misses


def ssgsea_enrichment(expression: pd.DataFrame, members: Mapping[str, Sequence[str]], universe: pd.Index) -> pd.DataFrame:
    """ssGSEA enrichment score (programs x samples) of ``expression`` ranked over ``universe``."""
    values = expression.reindex(universe).to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Expression is not finite over the ranking universe.")
    return pd.DataFrame(_enrichment(values, _membership(members, universe)), index=pd.Index(list(members), name="Term"), columns=expression.columns)


def score_expression(expression: pd.DataFrame, gene_sets: Mapping[str, Sequence[str]], universe: pd.Index, min_size: int) -> pd.DataFrame:
    """ssGSEA enrichment score (programs x samples) of measured expression or predictive means over ``universe``."""
    return ssgsea_enrichment(expression, program_members(gene_sets, universe, min_size), universe)


def zscore_rows(scores: pd.DataFrame, reference: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Each program's scores as z-scores of ``reference`` (its mean and sample s.d. per program), for display.

    Without ``reference`` the scores are standardised on themselves, the
    samples being displayed. Compared groups or visits are given one shared
    ``reference`` holding all of them, so that their difference is kept.
    A program without spread in the reference has no z-score.
    """
    reference = scores if reference is None else reference.reindex(scores.index)
    centre = reference.mean(axis=1)
    scale = reference.std(axis=1, ddof=1)
    return scores.sub(centre, axis=0).div(scale.where(scale > 0), axis=0)


def write_score_tables(out_dir: Path, predicted: pd.DataFrame, truth: Optional[pd.DataFrame] = None) -> None:
    """Write the enrichment scores and their display z-scores: ``ssgsea_ES_{predicted,truth}.tsv`` and ``ssgsea_ES_zscore_*.tsv``.

    The z-scores are those of a matched comparison: each table standardised
    across its own samples.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for source, scores in (("predicted", predicted), ("truth", truth)):
        if scores is None:
            continue
        scores.to_csv(out_dir / f"ssgsea_ES_{source}.tsv", sep="\t")
        zscore_rows(scores).to_csv(out_dir / f"ssgsea_ES_zscore_{source}.tsv", sep="\t")
