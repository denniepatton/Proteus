"""Estimands and paired patient-cluster bootstrap of the manuscript analysis (synthetic inputs only)."""

import numpy as np
import pytest
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from analysis import estimands as est


def _random_case(seed: int = 0, n_genes: int = 40, n_samples: int = 12):
    rng = np.random.default_rng(seed)
    truth = rng.normal(5, 2, size=(n_genes, n_samples))
    prediction = truth + rng.normal(0, 2, size=truth.shape)
    truth[rng.random(truth.shape) < 0.1] = np.nan
    prediction[rng.random(truth.shape) < 0.1] = np.nan
    truth[0] = 3.0                     # constant truth: excluded
    prediction[1] = 4.0                # constant prediction of a varying gene: zero credit
    truth[2, 4:] = np.nan              # too few pairs: excluded
    prediction[3, :] = np.round(prediction[3, :])  # ties
    return truth, prediction


def test_gene_spearman_matches_scipy_and_manuscript_conventions():
    truth, prediction = _random_case()
    result = est.gene_spearman(truth, prediction)
    assert np.isnan(result.rho[0]) and np.isnan(result.rho[2])
    assert result.rho[1] == 0.0 and result.zero_credit[1]
    for gene in range(3, truth.shape[0]):
        paired = np.isfinite(truth[gene]) & np.isfinite(prediction[gene])
        assert result.n_pairs[gene] == paired.sum()
        expected = spearmanr(truth[gene, paired], prediction[gene, paired]).statistic
        assert result.rho[gene] == pytest.approx(expected, abs=1e-12)


def test_gvw_matches_the_submitted_helper():
    from analysis.analysis_utils import MIN_CORRELATION_N, _gvw_rho_from_wide
    assert est.MIN_CORRELATION_N == MIN_CORRELATION_N
    truth, prediction = _random_case(seed=3)
    weights = np.nan_to_num(est.truth_variance(truth), nan=0.0)
    assert est.gvw_spearman(truth, prediction, weights) == pytest.approx(_gvw_rho_from_wide(truth, prediction, weights), abs=1e-12)


def test_shared_gvw_equals_masked_per_method_gvw():
    truth, first = _random_case(seed=5)
    second = first + np.random.default_rng(1).normal(0, 1, size=first.shape)
    second[5, 2] = np.nan
    shared = np.isfinite(truth) & np.isfinite(first) & np.isfinite(second)
    masked_truth = np.where(shared, truth, np.nan)
    result = est.gvw_spearman_shared(truth, {"a": first, "b": second})
    assert result["a"] == pytest.approx(est.gvw_spearman(masked_truth, np.where(shared, first, np.nan)), abs=1e-12)
    assert result["b"] == pytest.approx(est.gvw_spearman(masked_truth, np.where(shared, second, np.nan)), abs=1e-12)


def test_sample_spearman_counts_finite_pairs():
    truth, prediction = _random_case(seed=7)
    rho, n_pairs = est.sample_spearman(truth, prediction)
    paired = np.isfinite(truth[:, 0]) & np.isfinite(prediction[:, 0])
    assert n_pairs[0] == paired.sum() < truth.shape[0]
    assert rho[0] == pytest.approx(spearmanr(truth[paired, 0], prediction[paired, 0]).statistic, abs=1e-12)


def test_auroc_is_undefined_for_one_class_and_handles_ties():
    assert np.isnan(est.auroc(np.ones(5, dtype=bool), np.arange(5.0))[0])
    assert np.isnan(est.auroc(np.zeros(5, dtype=bool), np.arange(5.0))[0])
    rng = np.random.default_rng(0)
    labels = rng.random(300) < 0.4
    scores = np.round(rng.normal(labels.astype(float), 1.0), 1)
    area, n_positive, n_negative = est.auroc(labels, scores)
    assert (n_positive, n_negative) == (int(labels.sum()), int((~labels).sum()))
    assert area == pytest.approx(roc_auc_score(labels, scores), abs=1e-12)
    false_positive_rate, true_positive_rate = est.roc_points(labels, scores)
    assert np.trapezoid(true_positive_rate, false_positive_rate) == pytest.approx(area, abs=1e-12)
    assert est.roc_points(np.ones(4, dtype=bool), np.arange(4.0))[0].size == 0


def test_activity_and_aor_boundaries():
    assert (np.array([1.999, 2.0, 2.001]) >= est.ACTIVITY_THRESHOLD).tolist() == [False, True, True]
    active, inactive = est.aor_calls(np.array([-5.01, -5.0, 0.0, 5.0, 5.01, np.nan]), bound=5.0)
    assert active.tolist() == [False, False, False, False, True, False]
    assert inactive.tolist() == [True, False, False, False, False, False]


def test_run_wide_aor_bound_is_absolute(monkeypatch):
    monkeypatch.setattr(est, "_AOR_BOUND", est.DEFAULT_AOR_BOUND)
    est.set_aor_bound(-4)
    assert est.aor_bound() == 4.0
    active, inactive = est.aor_calls(np.array([-5.0, -4.0, 4.0, 5.0]))
    assert active.tolist() == [False, False, False, True] and inactive.tolist() == [True, False, False, False]
    with pytest.raises(ValueError):
        est.set_aor_bound(float("nan"))


def test_call_metrics_separate_missing_from_abstained_and_leave_empty_rates_undefined():
    truth_active = np.array([True, True, False, False, True, False])
    aor = np.array([8.0, 0.0, -9.0, 9.0, np.nan, 5.0])
    active, inactive = est.aor_calls(aor, bound=5.0)
    metrics = est.call_metrics(truth_active, active, inactive, evaluable=np.isfinite(aor))
    assert (metrics["n_evaluable"], metrics["n_retained"], metrics["n_abstained"]) == (5, 3, 2)
    assert (metrics["tp"], metrics["fp"], metrics["tn"], metrics["fn"]) == (1, 1, 1, 0)
    assert metrics["retained_fraction"] == pytest.approx(0.6)
    assert metrics["npv"] == 1.0 and metrics["ppv"] == 0.5
    empty = est.call_metrics(truth_active, np.zeros(6, bool), np.zeros(6, bool), evaluable=np.ones(6, bool))
    assert np.isnan(empty["ppv"]) and np.isnan(empty["sensitivity"]) and empty["retained_fraction"] == 0.0


def test_interval_coverage_is_inclusive():
    truth = np.array([[0.0, 1.0], [2.0, 5.0], [np.nan, 3.0]])
    lower = np.array([[0.0, 1.5], [2.0, 4.0], [0.0, 3.0]])
    upper = np.array([[1.0, 2.0], [2.0, 4.5], [1.0, 3.0]])
    coverage = est.interval_coverage(truth, lower, upper)
    assert coverage["n_pairs"].tolist() == [2, 3]
    assert coverage["coverage"].tolist() == pytest.approx([1.0, 1 / 3])


def _design():
    clusters = ["p1", "p1", "p2", "p3", "p3", "p3", "q1", "q2"]
    strata = ["A", "A", "A", "A", "A", "A", "B", "B"]
    return est.cluster_design(clusters, strata)


def test_draws_stay_within_strata_and_keep_repeated_units():
    design = _design()
    draws = est.draw_clusters(design, n_draws=200, seed=1)
    assert np.array_equal(draws, est.draw_clusters(design, n_draws=200, seed=1))
    stratum_of_slot = design.strata
    assert (design.strata[draws] == stratum_of_slot[None, :]).all()
    repeated = np.array([0, 0, 0, 3, 3])
    columns = est.draw_columns(design, repeated)
    assert columns.tolist() == [0, 1, 0, 1, 0, 1, 6, 6]
    frame = est.draws_frame(design, draws)
    assert frame.index.is_unique and frame.shape == draws.shape


def test_cluster_must_not_span_strata():
    with pytest.raises(ValueError):
        est.cluster_design(["p1", "p1"], ["A", "B"])


def test_bootstraps_share_draws_so_differences_are_paired():
    design = _design()
    rng = np.random.default_rng(0)
    first = rng.normal(size=8)
    second = first + rng.normal(0.5, 0.1, size=8)

    def statistic(draw):
        columns = est.draw_columns(design, draw)
        unit_first = est.unit_means(first, design)[draw].mean()
        unit_second = est.unit_means(second, design)[draw].mean()
        return {"first": unit_first, "second": unit_second, "second-first": unit_second - unit_first, "n_samples": float(columns.size)}

    looped = est.paired_cluster_bootstrap(statistic, design, n_draws=300, seed=4).set_index("statistic")
    vectorised = est.bootstrap_unit_means(
        {"first": est.unit_means(first, design), "second": est.unit_means(second, design),
         "second-first": est.unit_means(second, design) - est.unit_means(first, design)},
        design, n_draws=300, seed=4,
    ).set_index("statistic")
    for name in ("first", "second", "second-first"):
        assert looped.loc[name, ["estimate", "ci_low", "ci_high"]].tolist() == pytest.approx(
            vectorised.loc[name, ["estimate", "ci_low", "ci_high"]].tolist(), abs=1e-12)
    # The paired interval of the difference is far narrower than either marginal interval.
    assert (looped.loc["second-first", "ci_high"] - looped.loc["second-first", "ci_low"]) < 0.5 * (
        looped.loc["first", "ci_high"] - looped.loc["first", "ci_low"])
    assert looped.loc["n_samples", "n_draws_attempted"] == 0 and looped.loc["first", "n_draws_valid"] == 300
    assert looped.loc["first", "n_units"] == 5 and looped.loc["first", "units_per_stratum"] == "A=3;B=2"


def test_parallel_bootstrap_matches_serial():
    design = _design()
    values = np.arange(8.0)

    def statistic(draw):
        return {"mean": float(values[est.draw_columns(design, draw)].mean())}

    serial = est.paired_cluster_bootstrap(statistic, design, n_draws=64, seed=2)
    parallel = est.paired_cluster_bootstrap(statistic, design, n_draws=64, seed=2, n_workers=2)
    assert serial[["estimate", "ci_low", "ci_high"]].equals(parallel[["estimate", "ci_low", "ci_high"]])


def test_ratio_bootstrap_marks_empty_denominators_invalid():
    design = est.cluster_design(["a", "b", "c"], ["S", "S", "S"])
    summary = est.bootstrap_unit_ratios({"ppv": np.array([3.0, 0.0, 0.0])}, {"ppv": np.array([4.0, 0.0, 0.0])}, design, n_draws=500, seed=0)
    row = summary.iloc[0]
    assert row["estimate"] == 0.75 and 0 < row["n_draws_valid"] < row["n_draws_attempted"] == 500


def test_youden_cut_separates_the_classes_where_they_part_and_keeps_ties_together():
    labels = np.array([False, False, False, True, True, True, True])
    scores = np.array([0.1, 0.2, 0.4, 0.4, 0.7, 0.8, np.nan])
    cut, youden = est.youden_cut(labels, scores)
    assert cut == 0.4 and youden == pytest.approx(1.0 - 1 / 3)
    assert est.youden_cut(labels + 1 > 0, scores) != est.youden_cut(labels + 1 > 0, scores)  # both NaN with one class
