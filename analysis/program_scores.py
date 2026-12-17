"""Gene-program scores of measured and predicted expression on one fixed scale.

Every analysis that scores a gene set (a signature, a Hallmark pathway)
reports the same three scores, each a function of one sample alone, so that
a sample's score does not move with the other samples scored beside it:

* ``ssgsea``: the single-sample GSEA enrichment score (ES) of the expression
  values (for predictions, the predictive means). It is the raw ES, not
  gseapy's NES, which divides by the range of the scores of one call.
* ``ssgsea_mc_median`` with ``ssgsea_mc_q5`` / ``ssgsea_mc_q95``: the median
  and 90% interval of that ES over draws from the predictive distributions.
* ``standardized``: the mean over the set's genes of expression standardised
  with the mean and s.d. of each gene in the tumor RNA of the TDS patients,
  ``(x - mean) / max(sd, VARIANCE_FLOOR)``. The same parameters serve
  measured and predicted expression, and a single new sample can be scored.
  The parameters are the released table ``REFERENCE_PATH``.

Measured RNA, predicted means and every draw of one analysis are ranked on
one gene universe (``ranking_universe``), and a set's members are its genes
in that universe, the same for all of them.

    python -m analysis.program_scores      # writes reference/TDS_patient_expression_reference.tsv
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterator, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from analysis.analysis_utils import load_truth
from analysis.cohorts import PATIENT_TRAINING_COHORTS, PROJECT_ROOT, training_units
from proteus.model.mdn import K_GAMMA, Y_MAX

__all__ = [
    "VARIANCE_FLOOR", "FLOOR_SENSITIVITY", "SHORTLIST_MIN_SIZE", "HALLMARK_MIN_SIZE", "REFERENCE_PATH", "SSGSEA_WEIGHT", "PROGRAM_SCORE_LABELS", "MDN_TABLE_KEYS", "ProgramScores",
    "patient_reference", "build_patient_reference", "ranking_universe", "program_members", "membership_table", "ssgsea_enrichment", "standardized_scores",
    "iter_mdn_draws", "score_expression", "score_predictions", "floor_sensitivity", "concat_scores", "write_score_tables",
]

# log2(CPM+1) units. A gene that barely varies among the reference patients would otherwise turn a small
# absolute error into an enormous standardised one; the floor is a regularisation choice, not an
# established cutoff, so every analysis also reports its scores at FLOOR_SENSITIVITY.
VARIANCE_FLOOR = 0.5
FLOOR_SENSITIVITY = (0.25, 1.0)
# Fewest members of a program inside the ranking universe for it to be scored.
SHORTLIST_MIN_SIZE = 3
HALLMARK_MIN_SIZE = 10
REFERENCE_PATH = PROJECT_ROOT / "reference" / "TDS_patient_expression_reference.tsv"
# The exponent of gseapy.ssgsea's default call (sample_norm_method="rank", correl_norm_type="rank").
SSGSEA_WEIGHT = 0.25
# The scores that an analysis repeats itself on, with their axis labels.
PROGRAM_SCORE_LABELS = {
    "ssgsea": "ssGSEA enrichment score",
    "ssgsea_mc_median": "ssGSEA enrichment score (median of draws)",
    "standardized": "standardized expression score",
}
MDN_TABLE_KEYS = ("p0_wide", "pi_gamma_wide", "pi_normal_wide", "gamma_beta_wide", "normal_mean_wide", "normal_stdev_wide")


@dataclass
class ProgramScores:
    """Scores of one expression source (programs x samples); the Monte Carlo tables exist for predictions with mixture parameters."""
    ssgsea: pd.DataFrame
    standardized: pd.DataFrame
    # Genes listed, mapped, reference-eligible and scored per program (``membership_table``).
    membership: pd.DataFrame
    ssgsea_mc_median: Optional[pd.DataFrame] = None
    ssgsea_mc_q5: Optional[pd.DataFrame] = None
    ssgsea_mc_q95: Optional[pd.DataFrame] = None

    def tables(self) -> Dict[str, pd.DataFrame]:
        """The scores that exist, by name."""
        named = {
            "ssgsea": self.ssgsea, "ssgsea_mc_median": self.ssgsea_mc_median, "ssgsea_mc_q5": self.ssgsea_mc_q5,
            "ssgsea_mc_q95": self.ssgsea_mc_q95, "standardized": self.standardized,
        }
        return {name: table for name, table in named.items() if table is not None}


@lru_cache(maxsize=None)
def patient_reference() -> pd.DataFrame:
    """The released reference: mean, s.d. and patient count of every gene, indexed by gene.

    Read from ``REFERENCE_PATH``, the one table every score uses, so that a
    score computed here, in the manuscript analyses or by a user is on the
    same scale. The table is read once per run and must not be modified.
    """
    reference = pd.read_csv(REFERENCE_PATH, sep="\t", index_col="gene")
    missing = {"mean", "sd", "n"}.difference(reference.columns)
    if missing or reference.index.has_duplicates:
        raise ValueError(f"{REFERENCE_PATH} must list each gene once with columns mean, sd and n (missing: {sorted(missing)}).")
    reference.index = reference.index.astype(str)
    return reference


def build_patient_reference() -> pd.DataFrame:
    """Mean, s.d. and count of every gene in the tumor RNA of the TDS patients (CRPC-RA and SCLC).

    Patients only: xenograft tumors add expression variability that comes
    from the model system (no human stroma, specimen handling), not from
    patient tumors. This derives the released table from the split and the
    RNA labels; scoring reads the released table (``patient_reference``).
    """
    units = training_units()
    profiles = []
    for cohort in PATIENT_TRAINING_COHORTS:
        truth = load_truth(cohort)
        samples = units.loc[units["Cohort"].eq(cohort), "Sample"].tolist()
        absent = [sample for sample in samples if sample not in truth.columns]
        if absent:
            raise ValueError(f"TDS patients of {cohort} without an RNA label: {absent}")
        profiles.append(truth.loc[:, samples])
    pooled = pd.concat(profiles, axis=1, join="inner")
    return pd.DataFrame(
        {"mean": pooled.mean(axis=1), "sd": pooled.std(axis=1, ddof=1), "n": pooled.notna().sum(axis=1)},
    ).rename_axis(index="gene")


def ranking_universe(*tables: pd.DataFrame) -> pd.Index:
    """Genes with a finite value in every sample of every table, in the order of the first table.

    One universe is shared by the measured RNA, the predicted means and the
    draws of an analysis, so that every sample is ranked over the same genes.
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


def _reference_genes() -> set:
    reference = patient_reference()
    return set(reference.index[np.isfinite(reference["mean"]) & np.isfinite(reference["sd"])])


def program_members(gene_sets: Mapping[str, Sequence[str]], universe: pd.Index, min_size: int) -> Dict[str, List[str]]:
    """The scored genes of each program, for the programs keeping at least ``min_size`` of them.

    A gene is scored when it is in ``universe`` and has reference
    parameters. Both conditions are applied before the size requirement,
    and the one membership serves every score, so a program's ssGSEA and
    standardized scores are of the same genes and never of fewer than
    ``min_size``.
    """
    eligible = set(universe) & _reference_genes()
    members = {name: [gene for gene in dict.fromkeys(str(gene) for gene in genes) if gene in eligible] for name, genes in gene_sets.items()}
    return {name: genes for name, genes in members.items() if len(genes) >= min_size}


def membership_table(gene_sets: Mapping[str, Sequence[str]], universe: pd.Index, min_size: int) -> pd.DataFrame:
    """Per program: genes listed, mapped to the ranking universe, with reference parameters, and scored."""
    in_universe, with_reference = set(universe), _reference_genes()
    rows = []
    for name, genes in gene_sets.items():
        listed = list(dict.fromkeys(str(gene) for gene in genes))
        mapped = [gene for gene in listed if gene in in_universe]
        eligible = [gene for gene in mapped if gene in with_reference]
        scored = len(eligible) >= min_size
        rows.append({
            "program": name, "n_listed": len(listed), "n_in_universe": len(mapped), "n_reference_eligible": len(eligible),
            "n_scored": len(eligible) if scored else 0, "min_size": min_size, "scored": scored,
            "not_in_universe": ",".join(gene for gene in listed if gene not in in_universe),
            "without_reference": ",".join(gene for gene in mapped if gene not in with_reference),
        })
    return pd.DataFrame(rows)


def _membership(members: Mapping[str, Sequence[str]], universe: pd.Index) -> np.ndarray:
    matrix = np.zeros((len(members), len(universe)), dtype=np.float64)
    for row, genes in enumerate(members.values()):
        matrix[row, universe.get_indexer(list(genes))] = 1.0
    return matrix


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Ascending ranks of each column (1 = lowest), tied values sharing their mean rank."""
    return pd.DataFrame(values).rank(axis=0, method="average").to_numpy(dtype=np.float64)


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
    ranks = _average_ranks(values)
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


def standardized_scores(
    expression: pd.DataFrame, members: Mapping[str, Sequence[str]], floor: float = VARIANCE_FLOOR,
) -> pd.DataFrame:
    """Mean reference-standardised expression (programs x samples) of each program's genes.

    ``members`` come from ``program_members``, so every gene has reference
    parameters; a gene without them is an error, not a silent omission.
    """
    reference = patient_reference()
    rows = {}
    for name, genes in members.items():
        absent = [gene for gene in genes if gene not in reference.index or not np.isfinite(reference.at[gene, "sd"])]
        if absent:
            raise ValueError(f"{name}: members without reference parameters: {absent}")
        centre = reference.loc[genes, "mean"].to_numpy(dtype=np.float64)[:, None]
        scale = np.maximum(reference.loc[genes, "sd"].to_numpy(dtype=np.float64), floor)[:, None]
        rows[name] = pd.Series(((expression.loc[genes].to_numpy(dtype=np.float64) - centre) / scale).mean(axis=0), index=expression.columns)
    return pd.DataFrame(rows).T.rename_axis(index="Term")


def iter_mdn_draws(tables: Mapping[str, pd.DataFrame], genes: pd.Index, samples: Sequence[str], n_draws: int, seed: int) -> Iterator[np.ndarray]:
    """Yield ``n_draws`` (genes, samples) expression matrices drawn from the predictive mixtures.

    Each value is an independent draw from its own gene-sample mixture (a
    point mass at zero, Gamma(K_GAMMA, beta) and Normal(mu, sigma)), limited
    to [0, Y_MAX]. Draws are generated one at a time: a thousand
    transcriptome-wide matrices do not fit in memory together.
    """
    p0, pi_gamma, _, gamma_beta, normal_mean, normal_stdev = (
        tables[key].reindex(index=genes, columns=list(samples)).to_numpy(dtype=np.float64) for key in MDN_TABLE_KEYS
    )
    gamma_scale = np.where(gamma_beta > 0, 1.0 / gamma_beta, 1.0)
    normal_scale = np.maximum(normal_stdev, 1e-8)
    rng = np.random.default_rng(seed)
    for _ in range(n_draws):
        uniform = rng.random(p0.shape)
        gamma_draw = rng.gamma(shape=K_GAMMA, scale=gamma_scale, size=p0.shape)
        normal_draw = rng.normal(loc=normal_mean, scale=normal_scale, size=p0.shape)
        draw = np.where(uniform < p0, 0.0, np.where(uniform < p0 + pi_gamma, gamma_draw, normal_draw))
        yield np.clip(draw, 0.0, Y_MAX)


def score_expression(expression: pd.DataFrame, gene_sets: Mapping[str, Sequence[str]], universe: pd.Index, min_size: int) -> ProgramScores:
    """The scores of measured expression, or of predicted means without mixture parameters."""
    members = program_members(gene_sets, universe, min_size)
    expression = expression.reindex(universe)
    return ProgramScores(
        ssgsea=ssgsea_enrichment(expression, members, universe), standardized=standardized_scores(expression, members),
        membership=membership_table(gene_sets, universe, min_size),
    )


def score_predictions(
    prediction: pd.DataFrame,
    gene_sets: Mapping[str, Sequence[str]],
    universe: pd.Index,
    min_size: int,
    *,
    mdn_tables: Optional[Mapping[str, Optional[pd.DataFrame]]],
    n_draws: int,
    seed: int,
) -> ProgramScores:
    """The three scores of predicted expression; the Monte Carlo score needs every mixture table."""
    scores = score_expression(prediction, gene_sets, universe, min_size)
    if mdn_tables is None or any(mdn_tables.get(key) is None for key in MDN_TABLE_KEYS):
        return scores
    members = program_members(gene_sets, universe, min_size)
    membership = _membership(members, universe)
    samples = list(prediction.columns)
    drawn = np.stack([_enrichment(draw, membership) for draw in iter_mdn_draws(mdn_tables, universe, samples, n_draws, seed)])  # type: ignore[arg-type]
    q5, median, q95 = np.percentile(drawn, [5.0, 50.0, 95.0], axis=0)
    scores.ssgsea_mc_q5, scores.ssgsea_mc_median, scores.ssgsea_mc_q95 = (
        pd.DataFrame(values, index=scores.ssgsea.index, columns=samples) for values in (q5, median, q95)
    )
    return scores


def floor_sensitivity(
    prediction: pd.DataFrame, gene_sets: Mapping[str, Sequence[str]], universe: pd.Index, min_size: int, truth: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """How the standardised score depends on the variance floor: one row per program and floor.

    ``pearson_with_primary`` is the correlation across samples between the
    score at that floor and at ``VARIANCE_FLOOR``; with measured RNA,
    ``pearson_with_truth`` is the agreement of predicted and measured scores
    at that floor.
    """
    members = program_members(gene_sets, universe, min_size)
    prediction = prediction.reindex(universe)
    primary = standardized_scores(prediction, members)
    reference = patient_reference()
    rows = []
    for floor in sorted({VARIANCE_FLOOR, *FLOOR_SENSITIVITY}):
        predicted = standardized_scores(prediction, members, floor)
        measured = standardized_scores(truth.reindex(universe), members, floor) if truth is not None else None
        for name, genes in members.items():
            row = {
                "program": name, "variance_floor": floor,
                "n_genes_floored": int((reference["sd"].reindex(genes) < floor).sum()), "n_genes": len(genes),
                "pearson_with_primary": float(predicted.loc[name].corr(primary.loc[name])),
            }
            if measured is not None:
                shared = predicted.columns.intersection(measured.columns)
                row["pearson_with_truth"] = float(predicted.loc[name, shared].corr(measured.loc[name, shared]))
            rows.append(row)
    return pd.DataFrame(rows)


def concat_scores(parts: Sequence[ProgramScores]) -> ProgramScores:
    """Scores of several cohorts side by side; a Monte Carlo table covers the cohorts that have one."""
    def joined(name: str) -> Optional[pd.DataFrame]:
        tables = [getattr(part, name) for part in parts if getattr(part, name) is not None]
        return pd.concat(tables, axis=1) if tables else None

    # Cohorts scored together share their universe and gene sets, hence their membership.
    return ProgramScores(
        membership=parts[0].membership,
        **{name: joined(name) for name in ("ssgsea", "standardized", "ssgsea_mc_median", "ssgsea_mc_q5", "ssgsea_mc_q95")},
    )


def write_score_tables(
    out_dir: Path, predicted: ProgramScores, truth: Optional[ProgramScores] = None, sensitivity: Optional[pd.DataFrame] = None,
) -> None:
    """Write ``scores_{predicted,truth}_<score>.tsv``, the program membership and the variance-floor sensitivity table into ``out_dir``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    predicted.membership.to_csv(out_dir / "program_membership.tsv", sep="\t", index=False)
    for source, scores in (("predicted", predicted), ("truth", truth)):
        if scores is None:
            continue
        for name, table in scores.tables().items():
            table.to_csv(out_dir / f"scores_{source}_{name}.tsv", sep="\t")
    if sensitivity is not None:
        sensitivity.to_csv(out_dir / "standardized_floor_sensitivity.tsv", sep="\t", index=False)


def main() -> None:
    reference = build_patient_reference()
    REFERENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    reference.to_csv(REFERENCE_PATH, sep="\t", float_format="%.6g")
    print(f"Wrote {REFERENCE_PATH}: {len(reference):,} genes from {int(reference['n'].max())} TDS patients")


if __name__ == "__main__":
    main()
