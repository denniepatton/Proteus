"""Estimands of the manuscript benchmarks and their paired patient-cluster uncertainty.

Arrays are genes x samples unless stated. Missing observations are NaN and
are never counted as abstentions or as observations: every count returned
here is the number of finite pairs actually used.
"""

from __future__ import annotations

import multiprocessing
import os
from dataclasses import dataclass
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import rankdata

__all__ = [
    "MIN_CORRELATION_N", "ACTIVITY_THRESHOLD", "DEFAULT_AOR_BOUND", "DE_PADJ", "DE_ABS_LFC", "GSEA_FDR", "aor_bound", "set_aor_bound", "BOOTSTRAP_DRAWS", "BOOTSTRAP_SEED",
    "GeneCorrelation", "gene_spearman", "truth_variance", "weighted_gene_mean", "gvw_spearman", "gvw_spearman_shared",
    "sample_spearman", "sample_errors", "interval_coverage", "auroc", "roc_points", "youden_cut",
    "aor_calls", "threshold_calls", "call_metrics",
    "ClusterDesign", "cluster_design", "draw_clusters", "draw_columns", "draws_frame",
    "paired_cluster_bootstrap", "unit_means", "bootstrap_unit_means", "bootstrap_unit_ratios", "available_workers",
]

# Fewest finite pairs for a correlation; matches analysis_utils.MIN_CORRELATION_N.
MIN_CORRELATION_N = 5
# A gene is active in tissue when RNA log2(CPM+1) >= 2 (inclusive, as analysed in the submission).
ACTIVITY_THRESHOLD = 2.0
# Active above +bound, inactive below -bound; an activity odds ratio of exactly +/-bound abstains.
DEFAULT_AOR_BOUND = 2.0
# Significance of differential expression (BH-adjusted P and absolute log2 fold change, both strict) and of
# preranked GSEA (the FDR q-value GSEA reports, with no further correction), wherever they are counted or drawn.
DE_PADJ = 0.05
DE_ABS_LFC = 1.0
GSEA_FDR = 0.05
_AOR_BOUND = DEFAULT_AOR_BOUND
BOOTSTRAP_DRAWS = 1000
BOOTSTRAP_SEED = 42


@dataclass(frozen=True)
class GeneCorrelation:
    """Within-gene Spearman correlation across samples.

    ``rho`` is NaN for genes excluded from every method (fewer than the
    minimum finite pairs, or constant truth) and 0 for ``zero_credit`` genes:
    a constant prediction of a varying gene has no defined correlation, and
    the manuscript scores it as no recovered variation so that aggregates
    compare all methods on the same genes.
    """
    rho: np.ndarray
    n_pairs: np.ndarray
    zero_credit: np.ndarray


def _ranks(values: np.ndarray, axis: int) -> np.ndarray:
    """Average ranks along ``axis``; non-finite entries stay NaN and take no rank."""
    finite = np.isfinite(values)
    ranks = rankdata(np.where(finite, values, np.inf), axis=axis, method="average")
    return np.where(finite, ranks, np.nan)


def _paired(truth: np.ndarray, prediction: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    truth = np.asarray(truth, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    if truth.shape != prediction.shape:
        raise ValueError(f"truth {truth.shape} and prediction {prediction.shape} must share one shape.")
    paired = np.isfinite(truth) & np.isfinite(prediction)
    return np.where(paired, truth, np.nan), np.where(paired, prediction, np.nan), paired


def _rank_correlation(truth: np.ndarray, prediction: np.ndarray, paired: np.ndarray, axis: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Spearman correlation along ``axis`` with the constant-truth and constant-prediction masks."""
    truth_ranks = np.where(paired, _ranks(truth, axis), 0.0)
    prediction_ranks = np.where(paired, _ranks(prediction, axis), 0.0)
    n = paired.sum(axis=axis).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        truth_sum = truth_ranks.sum(axis=axis)
        prediction_sum = prediction_ranks.sum(axis=axis)
        covariance = (truth_ranks * prediction_ranks).sum(axis=axis) - truth_sum * prediction_sum / n
        truth_ss = (truth_ranks ** 2).sum(axis=axis) - truth_sum ** 2 / n
        prediction_ss = (prediction_ranks ** 2).sum(axis=axis) - prediction_sum ** 2 / n
        rho = covariance / np.sqrt(truth_ss * prediction_ss)
    # Constancy is judged on the values, not on rank sums that can differ from zero by rounding.
    constant_truth = np.where(paired, truth, -np.inf).max(axis=axis) == np.where(paired, truth, np.inf).min(axis=axis)
    constant_prediction = np.where(paired, prediction, -np.inf).max(axis=axis) == np.where(paired, prediction, np.inf).min(axis=axis)
    return np.clip(rho, -1.0, 1.0), constant_truth, constant_prediction


def gene_spearman(truth: np.ndarray, prediction: np.ndarray, min_pairs: int = MIN_CORRELATION_N) -> GeneCorrelation:
    """Spearman correlation of each gene across samples, on its finite truth-prediction pairs."""
    truth, prediction, paired = _paired(truth, prediction)
    rho, constant_truth, constant_prediction = _rank_correlation(truth, prediction, paired, axis=1)
    n_pairs = paired.sum(axis=1)
    excluded = (n_pairs < min_pairs) | constant_truth
    zero_credit = ~excluded & constant_prediction
    rho = np.where(excluded, np.nan, np.where(zero_credit, 0.0, rho))
    return GeneCorrelation(rho=rho, n_pairs=n_pairs, zero_credit=zero_credit)


def truth_variance(truth: np.ndarray) -> np.ndarray:
    """Sample variance (n - 1) of each gene over its finite truth values; NaN below two values."""
    truth = np.asarray(truth, dtype=np.float64)
    finite = np.isfinite(truth)
    n = finite.sum(axis=1).astype(np.float64)
    values = np.where(finite, truth, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = values.sum(axis=1) / n
        squares = (np.where(finite, truth - mean[:, None], 0.0) ** 2).sum(axis=1)
        variance = squares / (n - 1.0)
    return np.where(n >= 2, variance, np.nan)


def weighted_gene_mean(values: np.ndarray, weights: np.ndarray) -> float:
    """Weighted mean of per-gene values over genes with a finite value and a positive weight."""
    usable = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not usable.any():
        return float("nan")
    return float(np.dot(weights[usable], values[usable]) / weights[usable].sum())


def gvw_spearman(
    truth: np.ndarray, prediction: np.ndarray, weights: Optional[np.ndarray] = None, min_pairs: int = MIN_CORRELATION_N,
) -> float:
    """Truth-variance-weighted mean of within-gene Spearman correlations (rho_GVW).

    Without ``weights`` the variance of ``truth`` across the samples passed in
    is used, so a bootstrap draw re-estimates the weights from its own
    patients. Pass ``weights`` to hold them fixed. Either way the weights
    depend only on the truth, hence are identical for every method scored on
    the same observations.
    """
    weights = truth_variance(truth) if weights is None else np.asarray(weights, dtype=np.float64)
    return weighted_gene_mean(gene_spearman(truth, prediction, min_pairs).rho, weights)


def gvw_spearman_shared(
    truth: np.ndarray, predictions: Mapping[str, np.ndarray], weights: Optional[np.ndarray] = None, min_pairs: int = MIN_CORRELATION_N,
) -> Dict[str, float]:
    """rho_GVW of several methods on the observations finite for the truth and all of them.

    Equivalent to calling ``gvw_spearman`` per method after masking to the
    shared observations; the truth is ranked once, which is what makes the
    per-draw cost of a paired bootstrap scale with the number of methods
    rather than twice that.
    """
    truth = np.asarray(truth, dtype=np.float64)
    arrays = {name: np.asarray(prediction, dtype=np.float64) for name, prediction in predictions.items()}
    paired = np.isfinite(truth)
    for prediction in arrays.values():
        paired &= np.isfinite(prediction)
    truth = np.where(paired, truth, np.nan)
    weights = truth_variance(truth) if weights is None else np.asarray(weights, dtype=np.float64)
    n = paired.sum(axis=1).astype(np.float64)
    truth_ranks = np.where(paired, _ranks(truth, 1), 0.0)
    constant_truth = np.where(paired, truth, -np.inf).max(axis=1) == np.where(paired, truth, np.inf).min(axis=1)
    excluded = (n < min_pairs) | constant_truth
    results: Dict[str, float] = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        truth_sum = truth_ranks.sum(axis=1)
        truth_ss = (truth_ranks ** 2).sum(axis=1) - truth_sum ** 2 / n
        for name, prediction in arrays.items():
            prediction = np.where(paired, prediction, np.nan)
            ranks = np.where(paired, _ranks(prediction, 1), 0.0)
            rank_sum = ranks.sum(axis=1)
            covariance = (truth_ranks * ranks).sum(axis=1) - truth_sum * rank_sum / n
            rank_ss = (ranks ** 2).sum(axis=1) - rank_sum ** 2 / n
            rho = np.clip(covariance / np.sqrt(truth_ss * rank_ss), -1.0, 1.0)
            constant = np.where(paired, prediction, -np.inf).max(axis=1) == np.where(paired, prediction, np.inf).min(axis=1)
            rho = np.where(excluded, np.nan, np.where(constant, 0.0, rho))
            results[name] = weighted_gene_mean(rho, weights)
    return results


def sample_spearman(truth: np.ndarray, prediction: np.ndarray, min_pairs: int = MIN_CORRELATION_N) -> Tuple[np.ndarray, np.ndarray]:
    """Spearman correlation of each sample across genes, and its number of finite pairs."""
    truth, prediction, paired = _paired(truth, prediction)
    rho, constant_truth, constant_prediction = _rank_correlation(truth, prediction, paired, axis=0)
    n_pairs = paired.sum(axis=0)
    undefined = (n_pairs < min_pairs) | constant_truth | constant_prediction
    return np.where(undefined, np.nan, rho), n_pairs


def sample_errors(truth: np.ndarray, prediction: np.ndarray) -> Dict[str, np.ndarray]:
    """Mean absolute error, root mean squared error and finite-pair count of each sample.

    Meaningful only when ``prediction`` is on the RNA scale of ``truth``.
    """
    truth, prediction, paired = _paired(truth, prediction)
    n = paired.sum(axis=0).astype(np.float64)
    error = np.where(paired, prediction - truth, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mae = np.abs(error).sum(axis=0) / n
        rmse = np.sqrt((error ** 2).sum(axis=0) / n)
    return {"mae": mae, "rmse": rmse, "n_pairs": n.astype(np.int64)}


def interval_coverage(truth: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> Dict[str, np.ndarray]:
    """Per-sample empirical coverage and width of a predictive interval.

    Coverage is the inclusive fraction with lower <= truth <= upper, so a true
    zero inside an interval that starts at zero, or a degenerate interval
    equal to the truth, counts as covered.
    """
    truth = np.asarray(truth, dtype=np.float64)
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    evaluable = np.isfinite(truth) & np.isfinite(lower) & np.isfinite(upper)
    covered = evaluable & (truth >= lower) & (truth <= upper)
    n = evaluable.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        coverage = covered.sum(axis=0) / n
    width = np.where(evaluable, upper - lower, np.nan)
    median_width = np.array([np.median(column[np.isfinite(column)]) if np.isfinite(column).any() else np.nan for column in width.T])
    return {"coverage": np.where(n > 0, coverage, np.nan), "median_width": median_width, "n_pairs": n, "n_covered": covered.sum(axis=0)}


def auroc(labels: np.ndarray, scores: np.ndarray) -> Tuple[float, int, int]:
    """Area under the ROC curve with tied scores sharing rank, and the class counts.

    Undefined (NaN) when either class is absent: a single-class sample carries
    no discrimination information and must not be reported as 0.5.
    """
    labels = np.asarray(labels, dtype=bool).ravel()
    scores = np.asarray(scores, dtype=np.float64).ravel()
    finite = np.isfinite(scores)
    labels, scores = labels[finite], scores[finite]
    n_positive = int(labels.sum())
    n_negative = int(labels.size - n_positive)
    if n_positive == 0 or n_negative == 0:
        return float("nan"), n_positive, n_negative
    ranks = rankdata(scores, method="average")
    area = (ranks[labels].sum() - n_positive * (n_positive + 1) / 2.0) / (n_positive * n_negative)
    return float(area), n_positive, n_negative


def roc_points(labels: np.ndarray, scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """False- and true-positive rates at every distinct score threshold (empty when a class is absent)."""
    labels = np.asarray(labels, dtype=bool).ravel()
    scores = np.asarray(scores, dtype=np.float64).ravel()
    finite = np.isfinite(scores)
    labels, scores = labels[finite], scores[finite]
    n_positive = int(labels.sum())
    n_negative = int(labels.size - n_positive)
    if n_positive == 0 or n_negative == 0:
        return np.array([]), np.array([])
    order = np.argsort(-scores, kind="stable")
    sorted_scores, sorted_labels = scores[order], labels[order]
    last_of_tie = np.r_[np.flatnonzero(np.diff(sorted_scores) != 0), sorted_scores.size - 1]
    true_positive = np.cumsum(sorted_labels)[last_of_tie]
    false_positive = (last_of_tie + 1) - true_positive
    return np.r_[0.0, false_positive / n_negative], np.r_[0.0, true_positive / n_positive]


def youden_cut(labels: np.ndarray, scores: np.ndarray) -> Tuple[float, float]:
    """Score cut maximising Youden's J (sensitivity + specificity - 1) for calls ``score >= cut``, and that J.

    Tied scores are called together. Both values are NaN when one class is absent.
    """
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores, dtype=np.float64)
    finite = np.isfinite(scores)
    labels, scores = labels[finite], scores[finite]
    n_positive = int(labels.sum())
    n_negative = int(labels.size - n_positive)
    if n_positive == 0 or n_negative == 0:
        return float("nan"), float("nan")
    order = np.argsort(-scores, kind="stable")
    ordered_scores, ordered_labels = scores[order], labels[order]
    last_of_tie = np.r_[ordered_scores[1:] != ordered_scores[:-1], True]
    youden = np.cumsum(ordered_labels)[last_of_tie] / n_positive - np.cumsum(~ordered_labels)[last_of_tie] / n_negative
    best = int(np.argmax(youden))
    return float(ordered_scores[last_of_tie][best]), float(youden[best])


def set_aor_bound(bound: float) -> None:
    """Set the absolute activity-odds-ratio bound used by every gated call of this run (``--aor_threshold``)."""
    global _AOR_BOUND
    if not np.isfinite(bound):
        raise ValueError(f"The activity-odds-ratio bound must be finite, not {bound!r}.")
    _AOR_BOUND = abs(float(bound))


def aor_bound() -> float:
    """Absolute activity-odds-ratio bound of this run: calls abstain where |AOR| <= bound."""
    return _AOR_BOUND


def aor_calls(aor: np.ndarray, bound: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
    """(active, inactive) calls from the activity odds ratio; values within [-bound, bound] abstain."""
    aor = np.asarray(aor, dtype=np.float64)
    bound = aor_bound() if bound is None else bound
    with np.errstate(invalid="ignore"):
        return aor > bound, aor < -bound


def threshold_calls(prediction: np.ndarray, threshold: float = ACTIVITY_THRESHOLD) -> Tuple[np.ndarray, np.ndarray]:
    """(active, inactive) calls from a point prediction on the RNA scale; no abstention."""
    prediction = np.asarray(prediction, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        return prediction >= threshold, prediction < threshold


def _rate(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator > 0 else float("nan")


def call_metrics(truth_active: np.ndarray, call_active: np.ndarray, call_inactive: np.ndarray, evaluable: np.ndarray) -> Dict[str, float]:
    """Confusion counts and rates of active / inactive / abstained calls.

    ``evaluable`` marks observations with finite truth and score; the rest are
    missing data, not abstentions. Rates with an empty denominator are NaN.
    ``retained_fraction`` is the share of evaluable observations that received
    a call and is the denominator behind every rate.
    """
    truth_active = np.asarray(truth_active, dtype=bool)
    evaluable = np.asarray(evaluable, dtype=bool)
    call_active = np.asarray(call_active, dtype=bool) & evaluable
    call_inactive = np.asarray(call_inactive, dtype=bool) & evaluable
    if (call_active & call_inactive).any():
        raise ValueError("An observation cannot be called both active and inactive.")
    tp = int((call_active & truth_active).sum())
    fp = int((call_active & ~truth_active).sum())
    tn = int((call_inactive & ~truth_active).sum())
    fn = int((call_inactive & truth_active).sum())
    n_evaluable = int(evaluable.sum())
    n_retained = tp + fp + tn + fn
    return {
        "n_evaluable": n_evaluable, "n_retained": n_retained, "n_abstained": n_evaluable - n_retained,
        "n_truth_active": int((truth_active & evaluable).sum()), "n_truth_inactive": int((~truth_active & evaluable).sum()),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "ppv": _rate(tp, tp + fp), "npv": _rate(tn, tn + fn),
        "sensitivity": _rate(tp, tp + fn), "specificity": _rate(tn, tn + fp),
        "retained_fraction": _rate(n_retained, n_evaluable),
    }


@dataclass(frozen=True)
class ClusterDesign:
    """Samples grouped into the biological units that a bootstrap resamples."""
    clusters: np.ndarray
    strata: np.ndarray
    members: Tuple[np.ndarray, ...]

    @property
    def sparse_strata(self) -> List[str]:
        """Strata with a single unit, whose resampling cannot vary."""
        names, counts = np.unique(self.strata, return_counts=True)
        return [str(name) for name, count in zip(names, counts) if count < 2]


def cluster_design(sample_clusters: Sequence[str], sample_strata: Sequence[str]) -> ClusterDesign:
    """Group sample positions by cluster; every cluster must sit in exactly one stratum."""
    sample_clusters = np.asarray(sample_clusters, dtype=object)
    sample_strata = np.asarray(sample_strata, dtype=object)
    if sample_clusters.shape != sample_strata.shape:
        raise ValueError("One cluster and one stratum are required per sample.")
    clusters = np.array(sorted(set(sample_clusters)), dtype=object)
    members, strata = [], []
    for cluster in clusters:
        positions = np.flatnonzero(sample_clusters == cluster)
        cluster_strata = set(sample_strata[positions])
        if len(cluster_strata) != 1:
            raise ValueError(f"Cluster {cluster!r} spans strata {sorted(cluster_strata)}.")
        members.append(positions)
        strata.append(cluster_strata.pop())
    return ClusterDesign(clusters=clusters, strata=np.array(strata, dtype=object), members=tuple(members))


def draw_clusters(design: ClusterDesign, n_draws: int = BOOTSTRAP_DRAWS, seed: int = BOOTSTRAP_SEED) -> np.ndarray:
    """(n_draws, n_clusters) cluster positions resampled with replacement within each stratum."""
    rng = np.random.default_rng(seed)
    draws = np.empty((n_draws, len(design.clusters)), dtype=np.int64)
    for stratum in sorted(set(design.strata)):
        positions = np.flatnonzero(design.strata == stratum)
        draws[:, positions] = rng.choice(positions, size=(n_draws, len(positions)), replace=True)
    return draws


def draw_columns(design: ClusterDesign, cluster_draw: np.ndarray) -> np.ndarray:
    """Sample positions of one draw.

    A unit drawn k times contributes all of its samples k times, addressed by
    position so that the copies stay separate observations and never collapse
    onto one label.
    """
    return np.concatenate([design.members[cluster] for cluster in cluster_draw])


def draws_frame(design: ClusterDesign, draws: np.ndarray) -> pd.DataFrame:
    """Resampled unit names per draw (rows are unique draw indices; repeats are kept)."""
    frame = pd.DataFrame(design.clusters[draws], columns=[f"slot_{slot}" for slot in range(draws.shape[1])])
    frame.index.name = "draw"
    return frame


def available_workers() -> int:
    """CPUs granted to this process by the scheduler, not the number installed on the node."""
    if hasattr(os, "sched_getaffinity"):
        return max(1, len(os.sched_getaffinity(0)))
    return max(1, os.cpu_count() or 1)


# Statistic and draws of the running bootstrap, read by forked workers so that
# the large matrices captured by the statistic are shared rather than copied.
_BOOTSTRAP_STATE: Dict[str, object] = {}


def _bootstrap_chunk(bounds: Tuple[int, int]) -> List[Dict[str, float]]:
    statistic = _BOOTSTRAP_STATE["statistic"]
    draws = _BOOTSTRAP_STATE["draws"]
    return [statistic(draws[index]) for index in range(*bounds)]  # type: ignore[operator, index]


def paired_cluster_bootstrap(
    statistic: Callable[[np.ndarray], Mapping[str, float]],
    design: ClusterDesign,
    n_draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
    n_workers: int = 1,
) -> pd.DataFrame:
    """Percentile 95% intervals from resampling biological units within strata.

    The interval is the 2.5th to 97.5th percentile of the valid draws. With
    few units the resampled statistic can be shifted relative to the observed
    one, so the interval is reported with the bootstrap median and need not
    contain the estimate.

    ``statistic`` receives one draw of cluster positions (see
    ``draw_columns``) and returns named values. Every method, condition and
    difference computed inside one call shares that draw, which is what makes
    the intervals of differences paired. Values named ``n_*`` are counts and
    are reported from the observed data only. A draw whose value is not
    finite (for example a resample with one class) is counted as attempted
    but not valid and is left out of the percentiles.
    """
    draws = draw_clusters(design, n_draws, seed)
    observed = dict(statistic(np.arange(len(design.clusters))))
    if n_workers > 1:
        if "fork" not in multiprocessing.get_all_start_methods():
            raise ValueError("Parallel bootstrap needs the fork start method; rerun with n_workers=1.")
        _BOOTSTRAP_STATE.update(statistic=statistic, draws=draws)
        edges = np.linspace(0, n_draws, min(n_draws, n_workers * 4) + 1).astype(int)
        try:
            with multiprocessing.get_context("fork").Pool(n_workers) as pool:
                chunks = pool.map(_bootstrap_chunk, list(zip(edges[:-1], edges[1:])))
        finally:
            _BOOTSTRAP_STATE.clear()
        results = [result for chunk in chunks for result in chunk]
    else:
        results = [statistic(draws[index]) for index in range(n_draws)]

    values = {
        name: np.array([result.get(name, np.nan) for result in results], dtype=np.float64)
        for name in observed if not name.startswith("n_")
    }
    return _summarise(observed, values, design, n_draws, seed)


def _summarise(
    observed: Mapping[str, float], draw_values: Mapping[str, np.ndarray], design: ClusterDesign, n_draws: int, seed: int,
) -> pd.DataFrame:
    rows = []
    for name, estimate in observed.items():
        row = {
            "statistic": name, "estimate": estimate, "ci_low": np.nan, "ci_high": np.nan, "bootstrap_median": np.nan,
            "bootstrap_se": np.nan, "n_draws_attempted": 0, "n_draws_valid": 0,
        }
        if name in draw_values:
            values = np.asarray(draw_values[name], dtype=np.float64)
            valid = values[np.isfinite(values)]
            row.update(n_draws_attempted=n_draws, n_draws_valid=int(valid.size))
            if valid.size:
                row.update(
                    ci_low=float(np.percentile(valid, 2.5)), ci_high=float(np.percentile(valid, 97.5)),
                    bootstrap_median=float(np.median(valid)), bootstrap_se=float(valid.std(ddof=1)) if valid.size > 1 else np.nan,
                )
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary["seed"] = seed
    summary["n_units"] = len(design.clusters)
    summary["units_per_stratum"] = ";".join(
        f"{stratum}={int((design.strata == stratum).sum())}" for stratum in sorted(set(design.strata))
    )
    summary["sparse_strata"] = ";".join(design.sparse_strata)
    return summary


def unit_means(sample_values: np.ndarray, design: ClusterDesign) -> np.ndarray:
    """Mean of a per-sample quantity within each unit (finite values only), so every unit weighs the same."""
    sample_values = np.asarray(sample_values, dtype=np.float64)
    means = np.full(len(design.clusters), np.nan)
    for index, positions in enumerate(design.members):
        finite = sample_values[positions][np.isfinite(sample_values[positions])]
        if finite.size:
            means[index] = finite.mean()
    return means


def _nan_mean(values: np.ndarray, axis: Optional[int] = None) -> np.ndarray:
    finite = np.isfinite(values)
    count = finite.sum(axis=axis)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(finite, values, 0.0).sum(axis=axis) / count


def bootstrap_unit_means(
    unit_values: Mapping[str, np.ndarray], design: ClusterDesign, n_draws: int = BOOTSTRAP_DRAWS, seed: int = BOOTSTRAP_SEED,
) -> pd.DataFrame:
    """Equal-unit means of per-unit quantities, with the same draws as ``paired_cluster_bootstrap``.

    A difference between two methods is passed as the per-unit difference, so
    its interval is paired by construction.
    """
    draws = draw_clusters(design, n_draws, seed)
    observed = {name: float(_nan_mean(np.asarray(values, dtype=np.float64))) for name, values in unit_values.items()}
    draw_values = {name: _nan_mean(np.asarray(values, dtype=np.float64)[draws], axis=1) for name, values in unit_values.items()}
    return _summarise(observed, draw_values, design, n_draws, seed)


def bootstrap_unit_ratios(
    numerators: Mapping[str, np.ndarray], denominators: Mapping[str, np.ndarray], design: ClusterDesign,
    n_draws: int = BOOTSTRAP_DRAWS, seed: int = BOOTSTRAP_SEED,
) -> pd.DataFrame:
    """Pooled rates (sum of per-unit numerators over sum of per-unit denominators) under unit resampling.

    Used for count-based rates such as PPV or interval coverage over
    gene-sample pairs; a draw with an empty denominator is undefined.
    """
    draws = draw_clusters(design, n_draws, seed)
    observed, draw_values = {}, {}
    for name, numerator in numerators.items():
        numerator = np.asarray(numerator, dtype=np.float64)
        denominator = np.asarray(denominators[name], dtype=np.float64)
        total = denominator.sum()
        observed[name] = float(numerator.sum() / total) if total > 0 else float("nan")
        draw_total = denominator[draws].sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            draw_values[name] = np.where(draw_total > 0, numerator[draws].sum(axis=1) / draw_total, np.nan)
    return _summarise(observed, draw_values, design, n_draws, seed)
