"""Shared enrichment and ssGSEA helpers for analysis workflows."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from analysis.analysis_utils import _augment_missing_gene_aliases


def require_existing_path(path: Path, *, description: str) -> Path:
    """Return *path* when it exists, otherwise raise a precise file error."""
    if not path.exists():
        raise FileNotFoundError(f"Missing required {description}: {path}")
    return path


def load_gmt(path: Path, *, description: str) -> Dict[str, List[str]]:
    """Parse a GMT file into a mapping from set name to gene symbols."""
    require_existing_path(path, description=description)

    genesets: Dict[str, List[str]] = {}
    with open(path) as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            genesets[parts[0]] = [gene_name for gene_name in parts[2:] if gene_name]
    return genesets


def prepare_expression_matrix_for_scores(
    expr_df: pd.DataFrame,
    *,
    context: str,
) -> pd.DataFrame:
    """Apply targeted aliasing and drop NaN-bearing rows before pathway scoring."""
    del context

    prepared = _augment_missing_gene_aliases(expr_df)
    if prepared.empty:
        return prepared

    invalid_rows = prepared.isna().any(axis=1)
    if bool(invalid_rows.any()):
        prepared = prepared.loc[~invalid_rows]
    return prepared


def build_entrez_to_symbol(
    mane_reference_path: Path,
    *,
    overrides: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """Build an Entrez ID to gene symbol map from the MANE reference table."""
    require_existing_path(mane_reference_path, description="MANE universal reference table")

    mapping: Dict[str, str] = {}
    with open(mane_reference_path) as fh:
        fh.readline()
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4:
                continue
            gene_id_raw = parts[0]
            symbol = parts[3] or (parts[14] if len(parts) > 14 else "")
            entrez = gene_id_raw.replace("GeneID:", "")
            if entrez and symbol:
                mapping[entrez] = symbol
    if overrides:
        mapping.update(overrides)
    return mapping


def convert_entrez_gmt(
    genesets: Dict[str, List[str]],
    *,
    mane_reference_path: Path,
    overrides: Optional[Dict[str, str]] = None,
) -> Dict[str, List[str]]:
    """Convert Entrez-ID gene sets to gene-symbol gene sets via MANE."""
    entrez_to_symbol = build_entrez_to_symbol(
        mane_reference_path,
        overrides=overrides,
    )
    converted: Dict[str, List[str]] = {}
    for name, entrez_ids in genesets.items():
        symbols: List[str] = []
        unmapped: List[str] = []
        for entrez_id in entrez_ids:
            symbol = entrez_to_symbol.get(entrez_id)
            if symbol:
                symbols.append(symbol)
            else:
                unmapped.append(entrez_id)
        if unmapped:
            suffix = "..." if len(unmapped) > 5 else ""
            print(
                f"    GSEA: {name}: {len(unmapped)} unmapped Entrez IDs: "
                f"{unmapped[:5]}{suffix}"
            )
        converted[name] = symbols
    return converted


def _score_only_ssgsea():
    """gseapy's ssGSEA class with result assembly reduced to the scores.

    gseapy builds leading-edge genes, matched-gene strings and running sums
    for every sample and term. Monte Carlo scoring calls it once per draw and
    reads only the normalised scores, so that assembly dominated its run
    time. The ranking, the enrichment kernel and its arguments are gseapy's.
    """
    from gseapy.ssgsea import SingleSampleGSEA

    class ScoreOnlySSGSEA(SingleSampleGSEA):
        def to_df(self, gsea_summary, gmt, rank_metric, indices=None):
            samples = list(rank_metric.columns)
            self.res2d = pd.DataFrame({
                "Name": [samples[int(summary.index)] for summary in gsea_summary],
                "Term": [summary.term for summary in gsea_summary],
                "ES": [summary.es for summary in gsea_summary],
                "NES": [summary.nes for summary in gsea_summary],
            })

    return ScoreOnlySSGSEA


def compute_ssgsea_score_matrix(
    expr_df: pd.DataFrame,
    gene_sets: Dict[str, List[str]],
    *,
    min_size: int,
    max_size: int = 500,
) -> pd.DataFrame:
    """Compute a per-sample ssGSEA score matrix for the supplied gene sets."""
    if expr_df.empty or not gene_sets:
        return pd.DataFrame()

    prepared_expr = prepare_expression_matrix_for_scores(
        expr_df,
        context="ssGSEA score matrix",
    )
    if prepared_expr.empty:
        return pd.DataFrame()

    scores = _run_ssgsea(prepared_expr, gene_sets, min_size, max_size)
    if scores.empty:
        return pd.DataFrame()
    return scores.pivot(index="Term", columns="Name", values="NES").apply(
        pd.to_numeric,
        errors="coerce",
    )


def _run_ssgsea(prepared_expr: pd.DataFrame, gene_sets: Dict[str, List[str]], min_size: int, max_size: int) -> pd.DataFrame:
    """One row per sample and gene set with the enrichment score (ES) and gseapy's normalised score (NES)."""
    # The arguments below are the defaults of gseapy.ssgsea, stated so that the scores do not move with them.
    result = _score_only_ssgsea()(
        data=prepared_expr,
        gene_sets=gene_sets,
        outdir=None,
        sample_norm_method="rank",
        correl_norm_type="rank",
        min_size=min_size,
        max_size=max_size,
        permutation_num=None,
        weight=0.25,
        threads=4,
        seed=123,
        no_plot=True,
        verbose=False,
    )
    result.run()
    if getattr(result, "res2d", None) is None:
        return pd.DataFrame()
    return result.res2d


def compute_retained_ssgsea_score_matrix(
    expr_df: pd.DataFrame,
    retained: pd.DataFrame,
    gene_sets: Dict[str, List[str]],
    *,
    min_size: int,
    max_size: int = 500,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """ssGSEA scores with every sample ranked and scored on its own retained genes, and the retained members per set.

    ``retained`` is a boolean genes x samples table; a measurement that is
    not retained is removed from that sample before its genes are ranked.
    gseapy divides every enrichment score of a call by the range of the
    scores over its samples and gene sets, so the samples are scored one at
    a time and then normalised together in the same way: with everything
    retained the result equals ``compute_ssgsea_score_matrix``. A gene set
    with fewer than ``min_size`` retained members in a sample has no score
    there.
    """
    retained = retained.reindex(index=expr_df.index, columns=expr_df.columns).fillna(False).astype(bool)
    enrichment = pd.DataFrame(np.nan, index=list(gene_sets), columns=expr_df.columns, dtype=float)
    counts = pd.DataFrame(0, index=list(gene_sets), columns=expr_df.columns, dtype=int)
    for sample in expr_df.columns:
        column = expr_df.loc[retained[sample], [sample]]
        prepared = prepare_expression_matrix_for_scores(column, context="ssGSEA score matrix")
        present = set(prepared.index)
        members = {name: [gene for gene in dict.fromkeys(genes) if gene in present] for name, genes in gene_sets.items()}
        counts[sample] = pd.Series({name: len(genes) for name, genes in members.items()})
        scorable = {name: genes for name, genes in members.items() if min_size <= len(genes) <= max_size}
        if not scorable:
            continue
        scores = _run_ssgsea(prepared, scorable, min_size, max_size)
        if not scores.empty:
            enrichment.loc[scores["Term"].to_numpy(), sample] = pd.to_numeric(scores["ES"], errors="coerce").to_numpy()
    values = enrichment.to_numpy()
    if not np.isfinite(values).any():
        return pd.DataFrame(), counts
    spread = float(np.nanmax(values) - np.nanmin(values))
    return (enrichment / spread).dropna(how="all").rename_axis(index="Term", columns="Name"), counts


def aggregate_ssgsea_score_matrices(
    draws: List[pd.DataFrame],
    gene_sets: Dict[str, List[str]],
    *,
    min_size: int,
    max_size: int = 500,
) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame], Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    """Aggregate ssGSEA score matrices across Monte Carlo draws.

    Returns ``(mean, median, ci_lo, ci_hi)`` where ``median`` is the per
    (gene-set, sample) q50 across draws — the quantile-consistent
    full-distribution-aware point estimate paired with the q5/q95 interval.
    """
    all_scores: List[pd.DataFrame] = []
    for draw in draws:
        draw_scores = compute_ssgsea_score_matrix(
            draw,
            gene_sets,
            min_size=min_size,
            max_size=max_size,
        )
        if not draw_scores.empty:
            all_scores.append(draw_scores)

    if not all_scores:
        return None, None, None, None

    template = all_scores[0]
    stacked = np.stack(
        [
            score.reindex(index=template.index, columns=template.columns).values
            for score in all_scores
        ],
        axis=0,
    )
    mean_scores = pd.DataFrame(
        np.mean(stacked, axis=0),
        index=template.index,
        columns=template.columns,
    )
    median_scores = pd.DataFrame(
        np.percentile(stacked, 50.0, axis=0),
        index=template.index,
        columns=template.columns,
    )
    ci_lo = pd.DataFrame(
        np.percentile(stacked, 5.0, axis=0),
        index=template.index,
        columns=template.columns,
    )
    ci_hi = pd.DataFrame(
        np.percentile(stacked, 95.0, axis=0),
        index=template.index,
        columns=template.columns,
    )
    return mean_scores, median_scores, ci_lo, ci_hi


__all__ = [
    "aggregate_ssgsea_score_matrices",
    "build_entrez_to_symbol",
    "compute_retained_ssgsea_score_matrix",
    "compute_ssgsea_score_matrix",
    "convert_entrez_gmt",
    "load_gmt",
    "prepare_expression_matrix_for_scores",
    "require_existing_path",
]