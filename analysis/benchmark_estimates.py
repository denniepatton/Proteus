"""Benchmark estimates with paired patient-cluster intervals, and the dilution, panel-size and ablation analyses.

    Benchmarking_Patient/COMPLETE      paired differences of Proteus to every comparator at original depth, AUROC intervals, cuts
    Benchmarking_Synthetic/COMPLETE    the same paired estimates on PHS by depth and tumor fraction
    Benchmarking_Patient/DepthTFx      patient-healthy admixtures at a set depth and tumor fraction
    Benchmarking_Patient/PanelSize     Hallmark program scores against panel size
    Benchmarking_Patient/Ablations     input and output-head ablations against the full model

Every estimate is computed on the observations finite for the truth and all
methods of its contrast, with paired patient-cluster 95% intervals: patients
(or xenograft lines) are resampled within cohort, each with all of its
samples, and every method and difference is recomputed inside the same draw.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from analysis import estimands as est
from analysis import plot_utils as plots
from analysis.analysis_utils import _mdn_activity_odds_ratio
from analysis.cohorts import ELIGIBILITY, PATIENT_BENCHMARK_COHORTS, PHA_METRICS_PATH, TDS_SPLIT_PATH, eligible_by_tfx
from analysis.common import RunSettings, call_gene_sets, split_statistic, warn_missing_input, write_table
from analysis.differential_expression import GSEA_HALLMARK_GMT
from analysis.enrichment_utils import load_gmt
from analysis.comparators import (
    BASELINES, METHODS, Benchmark, activity_cuts, common_finite, coverage_table, load_benchmark, method_paths, method_registry_table,
    training_expression_baseline,
)
from analysis.pipeline_config import BENCHMARK_COMPLETE_MODELS, BENCHMARK_SUBSET_MODELS, benchmark_model_views

__all__ = [
    "REFERENCE", "TARGET_GENES", "PANEL_SIZES", "N_GENE_ORDERS", "score_cell", "add_baselines", "nested_gene_orders",
    "panel_scores", "panel_size_cell", "run_patient_estimates", "run_synthetic_estimates", "run_depth_tfx", "run_panel_size",
    "run_ablations", "benchmark_inputs",
]

REFERENCE = "Proteus"
_PROTEUS_ABLATIONS = ("Proteus_NoSeq", "Proteus_OnlySeq", "Proteus_ScalarsOnly", "Proteus_SignalsOnly", "Proteus_SignalsTSS", "Proteus_Point")
ABLATION_METHODS = tuple(model for model in BENCHMARK_COMPLETE_MODELS if model == REFERENCE or model in _PROTEUS_ABLATIONS)
# Every registered comparator; the ablations of Proteus are compared in their own section.
COMPARED_METHODS = tuple(model for model in BENCHMARK_COMPLETE_MODELS if model not in BASELINES and model not in _PROTEUS_ABLATIONS)
# The shortlist of the SUBSET panels, followed in each cohort across the admixture conditions.
SHORTLIST_METHODS = tuple(model for model in BENCHMARK_SUBSET_MODELS if model not in BASELINES)
# Every registered method, scored on the pooled patients of each admixture condition.
ALL_METHODS = tuple(model for model in BENCHMARK_COMPLETE_MODELS if model not in BASELINES)
# CRPC-WCDT and BLCA-RA patients scored as one cohort; the comparators have no CUP predictions.
POOLED_PATIENTS = " + ".join(PATIENT_BENCHMARK_COHORTS)
# Therapeutic targets fixed before the depth and dilution analysis was run.
TARGET_GENES = ("STEAP1", "DLL3", "NECTIN4", "SEZ6")
# Panel-size analysis: Hallmark sets of one size, reduced panels below the full set, and the depth it is run at.
HALLMARK_SET_SIZE = 200
PANEL_SIZES = (100, 50, 25, 10, 5, 1)
N_GENE_ORDERS = 100
PANEL_DEPTH = 30.0
PANEL_SERIES = ("Tissue RNA, random panel", "Proteus, random panel", "Proteus, most confident genes")
# The gene sets Proteus recovers best at original depth, shown apart from all sets.
N_TOP_GENE_SETS = 10
# Proteus calls gated by the activity odds ratio, named as in the benchmark confusion panels.
_GATED = "Proteus (uncertainty-informed)"
# Rows that summarise a condition, as opposed to the per-donor rows listed beside them.
_SUMMARY_REPLICATES = ("single", "mean over donor replicates")


def _rna_scale(method: str) -> bool:
    return METHODS[method].rna_scale if method in METHODS else method in BASELINES


def _has_predictions(cell: Benchmark, method: str) -> bool:
    """Whether ``method`` predicted at least one gene of one sample of this cell."""
    return method in cell.scores and bool(np.isfinite(cell.scores[method]).any())


def add_baselines(cell: Benchmark) -> None:
    """Add the training-mean predictor to a cell.

    The training mean is one value per gene, the same for every sample, so its
    within-gene correlation is undefined and scored zero by the manuscript
    convention; it is informative for sample-level correlation, error and
    activity calls.
    """
    baseline = training_expression_baseline()["mean"].reindex(cell.genes).to_numpy(dtype=np.float64)
    cell.scores["TrainingMean"] = np.repeat(baseline[:, None], cell.truth.shape[1], axis=1)


def _finite_mean(values: np.ndarray, axis: int) -> np.ndarray:
    """Mean over the finite entries along ``axis``; NaN where there is none."""
    finite = np.isfinite(values)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(finite, values, 0.0).sum(axis=axis) / finite.sum(axis=axis)


def _unit_sums(sample_values: np.ndarray, design: est.ClusterDesign) -> np.ndarray:
    return np.array([np.asarray(sample_values)[positions].sum() for positions in design.members], dtype=np.float64)


def _replicate_positions(samples: pd.DataFrame, design: est.ClusterDesign) -> Dict[str, np.ndarray]:
    """Column of each unit within every replicate set (-1 where the unit has no sample there).

    Admixtures of one patient with different healthy donors are replicates of
    that patient, not extra patients: each donor's set is scored across
    patients and the sets are averaged. Other protocols hold one sample per unit.
    """
    donors = samples["donor"].fillna("").astype(str).to_numpy()
    keys = np.where(samples["protocol"].eq("PHA").to_numpy(), donors, "")
    unit_position = {unit: index for index, unit in enumerate(design.clusters)}
    positions = {key: np.full(len(design.clusters), -1, dtype=np.int64) for key in sorted(set(keys))}
    for column, (unit, key) in enumerate(zip(samples["unit"], keys)):
        if positions[key][unit_position[unit]] != -1:
            raise ValueError(f"Unit {unit} has more than one sample in replicate set {key!r}.")
        positions[key][unit_position[unit]] = column
    return positions


def score_cell(
    cell: Benchmark,
    methods: Sequence[str],
    settings: RunSettings,
    context: Mapping[str, object],
    gene_sets: Optional[Mapping[str, Sequence[str]]] = None,
    reference: str = REFERENCE,
    cuts: Optional[Mapping[str, float]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Estimates with paired intervals, and activity-call counts, for the samples of one condition.

    Returns (estimates, calls). ``estimates`` has one row per metric, gene
    set, method and, for paired differences, comparator (reference minus
    comparator). ``universe`` is ``shared`` for rows on the observations
    common to all methods and ``own`` for the unpaired point estimate of a
    method on all of its own finite observations. ``cuts`` gives the score at
    or above which a method calls a gene active (``comparators.activity_cuts``);
    without it only outputs on the RNA scale are called, at the RNA threshold.
    """
    # A method without a single prediction for this condition is absent from it; requiring its
    # (empty) observations of the other methods would leave nothing to score.
    present = [method for method in methods if _has_predictions(cell, method)]
    gene_sets = dict(gene_sets or {})
    shared = common_finite(cell.truth, [cell.scores[method] for method in present])
    truth = np.where(shared, cell.truth, np.nan)
    scores = {method: np.where(shared, cell.scores[method], np.nan) for method in present}
    design = est.cluster_design(cell.samples["unit"].to_numpy(), cell.samples["stratum"].to_numpy())
    replicates = _replicate_positions(cell.samples, design)
    comparators = [method for method in present if method != reference] if reference in present else []

    # Per-sample quantities: every unit weighs the same, whatever its number of samples.
    unit_values: Dict[str, np.ndarray] = {}
    for method in present:
        unit_values[f"sample_rho|{method}"] = est.unit_means(est.sample_spearman(truth, scores[method])[0], design)
        if _rna_scale(method):
            errors = est.sample_errors(truth, scores[method])
            unit_values[f"mae|{method}"] = est.unit_means(errors["mae"], design)
            unit_values[f"rmse|{method}"] = est.unit_means(errors["rmse"], design)
    for method in comparators:
        for metric in ("sample_rho", "mae", "rmse"):
            if f"{metric}|{reference}" in unit_values and f"{metric}|{method}" in unit_values:
                unit_values[f"{metric}|{reference}|{method}"] = unit_values[f"{metric}|{reference}"] - unit_values[f"{metric}|{method}"]

    numerators: Dict[str, np.ndarray] = {}
    denominators: Dict[str, np.ndarray] = {}
    if {"ci_q5", "ci_q95"} <= set(cell.proteus) and reference in present:
        # Interval coverage is a property of Proteus alone, so it uses every pair Proteus and the truth share.
        coverage = est.interval_coverage(cell.truth, cell.proteus["ci_q5"], cell.proteus["ci_q95"])
        unit_values["pi90_coverage_equal_patient|Proteus"] = est.unit_means(coverage["coverage"], design)
        unit_values["pi90_median_width|Proteus"] = est.unit_means(coverage["median_width"], design)
        numerators["pi90_coverage_pooled|Proteus"] = _unit_sums(coverage["n_covered"], design)
        denominators["pi90_coverage_pooled|Proteus"] = _unit_sums(coverage["n_pairs"], design)

    # Activity calls, each method at its own cut.
    if cuts is None:
        cuts = {method: est.ACTIVITY_THRESHOLD for method in present if _rna_scale(method)}
    call_sources: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for method in present:
        if method in cuts:
            call_sources[method] = (*est.threshold_calls(scores[method], cuts[method]), shared)
    if "pi_normal" in cell.proteus and reference in present:
        aor = _mdn_activity_odds_ratio(None, None, cell.proteus["pi_normal"])
        gated_active, gated_inactive = est.aor_calls(aor)
        call_sources[_GATED] = (gated_active, gated_inactive, shared & np.isfinite(aor))
        # Abstention over all genes is, like interval coverage, a property of Proteus on every pair it predicts.
        scored = np.isfinite(aor)
        numerators[f"abstention_rate|{_GATED}"] = _unit_sums((scored & ~gated_active & ~gated_inactive).sum(axis=0), design)
        denominators[f"abstention_rate|{_GATED}"] = _unit_sums(scored.sum(axis=0), design)
    call_rows: List[Dict[str, object]] = []
    blocks: Dict[str, Dict[str, object]] = {}
    with np.errstate(invalid="ignore"):
        truth_active = truth >= est.ACTIVITY_THRESHOLD
    for set_name, genes in gene_sets.items():
        rows = cell.gene_rows(genes)
        blocks[set_name] = {
            "finite": shared[rows], "labels": truth_active[rows], "scores": {method: scores[method][rows] for method in present},
        }
        for label, (active, inactive, evaluable) in call_sources.items():
            active, inactive, evaluable, labels = active[rows], inactive[rows], evaluable[rows], truth_active[rows]
            call_rows.append({**context, "gene_set": set_name, "method": label, **est.call_metrics(labels, active, inactive, evaluable)})
            counts = {
                "tp": active & labels & evaluable, "fp": active & ~labels & evaluable,
                "tn": inactive & ~labels & evaluable, "fn": inactive & labels & evaluable, "evaluable": evaluable,
            }
            unit = {name: _unit_sums(matrix.sum(axis=0), design) for name, matrix in counts.items()}
            retained = unit["tp"] + unit["fp"] + unit["tn"] + unit["fn"]
            for rate, numerator, denominator in (
                ("ppv", unit["tp"], unit["tp"] + unit["fp"]), ("npv", unit["tn"], unit["tn"] + unit["fn"]),
                ("sensitivity", unit["tp"], unit["tp"] + unit["fn"]), ("specificity", unit["tn"], unit["tn"] + unit["fp"]),
                ("retained_fraction", retained, unit["evaluable"]), ("abstention_rate", unit["evaluable"] - retained, unit["evaluable"]),
            ):
                numerators[f"{rate}:{set_name}|{label}"] = numerator
                denominators[f"{rate}:{set_name}|{label}"] = denominator

    # Genes that cannot reach the minimum number of pairs are dropped once, before the draws.
    gvw_rows = np.flatnonzero(shared.sum(axis=1) >= est.MIN_CORRELATION_N)
    truth_gvw = truth[gvw_rows]
    scores_gvw = {method: scores[method][gvw_rows] for method in present}
    # rho-GVW over all genes and within each gene set; "" is the all-gene scope of the statistic names.
    gvw_scopes: Dict[str, np.ndarray] = {"": np.arange(len(gvw_rows))}
    for set_name, genes in gene_sets.items():
        gvw_scopes[f":{set_name}"] = np.flatnonzero(np.isin(gvw_rows, cell.gene_rows(genes)))

    def joint_statistics(draw: np.ndarray) -> Dict[str, float]:
        values: Dict[str, float] = {}
        by_method: Dict[str, List[float]] = {f"{scope}|{method}": [] for scope in gvw_scopes for method in present}
        for positions in replicates.values():
            columns = positions[draw]
            columns = columns[columns >= 0]
            if columns.size < est.MIN_CORRELATION_N:
                continue
            for scope, rows in gvw_scopes.items():
                replicate = est.gvw_spearman_shared(
                    truth_gvw[rows][:, columns], {method: matrix[rows][:, columns] for method, matrix in scores_gvw.items()},
                )
                for method, value in replicate.items():
                    if np.isfinite(value):
                        by_method[f"{scope}|{method}"].append(value)
        for key, replicate_values in by_method.items():
            values[f"gvw_rho{key}"] = float(np.mean(replicate_values)) if replicate_values else float("nan")
        columns = est.draw_columns(design, draw)
        for set_name, block in blocks.items():
            finite = block["finite"][:, columns]  # type: ignore[index]
            labels = block["labels"][:, columns][finite]  # type: ignore[index]
            for method in present:
                values[f"auroc:{set_name}|{method}"] = est.auroc(labels, block["scores"][method][:, columns][finite])[0]  # type: ignore[index]
        for method in comparators:
            values[f"gvw_rho|{reference}|{method}"] = values[f"gvw_rho|{reference}"] - values[f"gvw_rho|{method}"]
            for set_name in blocks:
                values[f"auroc:{set_name}|{reference}|{method}"] = values[f"auroc:{set_name}|{reference}"] - values[f"auroc:{set_name}|{method}"]
        return values

    summaries = [
        est.bootstrap_unit_means(unit_values, design, settings.n_draws, settings.seed),
        est.paired_cluster_bootstrap(joint_statistics, design, settings.n_draws, settings.seed, settings.n_workers),
    ]
    if numerators:
        summaries.append(est.bootstrap_unit_ratios(numerators, denominators, design, settings.n_draws, settings.seed))
    estimates = split_statistic(pd.concat(summaries, ignore_index=True))
    estimates["universe"] = "shared"
    estimates["replicate"] = "mean over donor replicates" if len(replicates) > 1 else "single"
    estimates["n_samples"] = cell.truth.shape[1]
    estimates["n_pairs"] = int(shared.sum())
    class_counts = {
        set_name: (int((block["labels"] & block["finite"]).sum()), int((~block["labels"] & block["finite"]).sum()))  # type: ignore[operator]
        for set_name, block in blocks.items()
    }
    is_auroc = estimates["metric"].eq("auroc")
    estimates["n_positive"] = estimates["gene_set"].map(lambda name: class_counts.get(name, (np.nan, np.nan))[0]).where(is_auroc)
    estimates["n_negative"] = estimates["gene_set"].map(lambda name: class_counts.get(name, (np.nan, np.nan))[1]).where(is_auroc)

    extra: List[Dict[str, object]] = []
    for method in present:
        own_truth = np.where(np.isfinite(cell.scores[method]), cell.truth, np.nan)
        own_values = [
            est.gvw_spearman(own_truth[:, positions[positions >= 0]], cell.scores[method][:, positions[positions >= 0]])
            for positions in replicates.values() if (positions >= 0).sum() >= est.MIN_CORRELATION_N
        ]
        finite_values = [value for value in own_values if np.isfinite(value)]
        extra.append({
            "metric": "gvw_rho", "gene_set": "all genes", "method": method, "comparator": "", "universe": "own",
            "estimate": float(np.mean(finite_values)) if finite_values else np.nan,
            "n_samples": cell.truth.shape[1], "n_pairs": int((np.isfinite(cell.truth) & np.isfinite(cell.scores[method])).sum()),
            "replicate": "mean over donor replicates" if len(replicates) > 1 else "single",
        })
        if len(replicates) > 1:
            for donor, positions in replicates.items():
                columns = positions[positions >= 0]
                if columns.size >= est.MIN_CORRELATION_N:
                    extra.append({
                        "metric": "gvw_rho", "gene_set": "all genes", "method": method, "comparator": "", "universe": "shared",
                        "estimate": est.gvw_spearman(truth[:, columns], scores[method][:, columns]), "replicate": donor,
                        "n_samples": int(columns.size), "n_pairs": int(shared[:, columns].sum()),
                    })
    estimates = pd.concat([estimates, pd.DataFrame(extra)], ignore_index=True)
    for name, value in reversed(list(context.items())):
        estimates.insert(0, name, value)
    return estimates, pd.DataFrame(call_rows)


def _eligible(benchmark: Benchmark, protocol: str) -> Tuple[Benchmark, pd.DataFrame]:
    """Apply the protocol's tumor-fraction rule to the parental measurement and list what it removes."""
    rule = ELIGIBILITY[protocol]
    keep = eligible_by_tfx(benchmark.samples["parental_tfx"], rule).to_numpy()
    excluded = benchmark.samples.loc[~keep, ["cohort", "protocol", "unit", "parental_tfx"]].assign(reason=f"fails: {rule.basis}")
    return benchmark.subset(keep), excluded.reset_index()


def _method_paths(methods: Iterable[str], datasets: Iterable[str]) -> List[Path]:
    paths = [TDS_SPLIT_PATH, PHA_METRICS_PATH]
    for dataset in datasets:
        for method in methods:
            paths.extend(method_paths(method, dataset))
    return paths


def benchmark_inputs(group: str) -> List[Path]:
    """Prediction files a benchmark group reads, present or pending."""
    return {
        "Patient_Estimates": _method_paths(COMPARED_METHODS, PATIENT_BENCHMARK_COHORTS),
        "Synthetic_Estimates": _method_paths(COMPARED_METHODS, ["PHS"]),
        "Patient_DepthTFx": _method_paths(ALL_METHODS, ["PHA"]),
        "Patient_PanelSize": [GSEA_HALLMARK_GMT, *_method_paths([REFERENCE], [*PATIENT_BENCHMARK_COHORTS, "PHA"])],
        "Patient_Ablations": _method_paths(ABLATION_METHODS, PATIENT_BENCHMARK_COHORTS),
    }[group]


def _plot_paired_differences(
    estimates: pd.DataFrame, metric: str, name: Path, ylabel: str, methods: Sequence[str], cohorts: Sequence[str],
) -> None:
    """Paired difference of the reference model to each other model, per cohort, with its interval."""
    rows = estimates.loc[
        estimates["metric"].eq(metric) & estimates["gene_set"].eq("all genes") & estimates["universe"].eq("shared")
        & estimates["replicate"].isin(_SUMMARY_REPLICATES) & estimates["comparator"].ne("") & estimates["cohort"].isin(list(cohorts))
    ]
    order = [method for method in methods if method in set(rows["comparator"])]
    if rows.empty or not order:
        return
    plots.interval_points(
        rows, str(name), x="comparator", series="cohort", x_order=order,
        series_order=[cohort for cohort in cohorts if cohort in set(rows["cohort"])],
        ylabel=ylabel, connect=False, reference=0.0, tick_rotation=45,
    )


def _panel_table(estimates: pd.DataFrame, metrics: Mapping[str, str], keys: Sequence[str]) -> pd.DataFrame:
    """Estimates in the layout of the benchmark panels: one row per model and condition, metric and interval columns."""
    rows = estimates.loc[
        estimates["metric"].isin(list(metrics)) & estimates["gene_set"].eq("all genes") & estimates["universe"].eq("shared")
        & estimates["comparator"].eq("") & estimates["replicate"].isin(_SUMMARY_REPLICATES)
    ]
    wide = rows.pivot_table(index=[*keys, "method"], columns="metric", values=["estimate", "ci_low", "ci_high"], aggfunc="first")
    table = pd.DataFrame(index=wide.index)
    for metric, column in metrics.items():
        if ("estimate", metric) in wide.columns:
            table[column] = wide[("estimate", metric)]
            table[f"{column}_ci_low"] = wide[("ci_low", metric)]
            table[f"{column}_ci_high"] = wide[("ci_high", metric)]
    return table.reset_index().rename(columns={"method": "model"})


_PANEL_LABELS = {"gvw_rho": "GVW-ρ", "mae": "Mean absolute error, log2(CPM+1)"}


def _plot_cohort_estimates(
    estimates: pd.DataFrame, out_dir: Path, methods: Sequence[str], title: str, cohorts: Sequence[str],
) -> None:
    """Cohort panels of ρGVW and error, with the patient-cluster interval through each marker."""
    panel = _panel_table(estimates.loc[estimates["cohort"].isin(list(cohorts))], {metric: metric for metric in _PANEL_LABELS}, ["cohort"])
    model_order = [method for method in methods if method in set(panel["model"])]
    for column, label in _PANEL_LABELS.items():
        if column in panel.columns:
            plots.benchmark_cohort_boxplots(
                panel, str(out_dir / f"benchmark_cohort_{column}"), metric_col=column,
                ylabel=f"{label} (95% CI, patients resampled)", title=f"{title} — {label}",
                cohort_order=list(cohorts), model_order=model_order,
                interval_cols=(f"{column}_ci_low", f"{column}_ci_high"),
            )


def _original_depth_cohorts(
    cohorts: Sequence[str], methods: Sequence[str], settings: RunSettings, with_proteus_fields: bool = False,
) -> Tuple[Dict[str, Benchmark], List[str]]:
    """Original-depth benchmark of each cohort after its own tumor-fraction rule, and notes on what is pending."""
    loaded: Dict[str, Benchmark] = {}
    notes: List[str] = []
    for cohort in cohorts:
        try:
            benchmark = load_benchmark(cohort, methods, settings.cache_dir, with_proteus_fields=with_proteus_fields)
        except FileNotFoundError as error:
            notes.append(f"{cohort}: pending ({error})")
            continue
        loaded[cohort] = _eligible(benchmark, cohort if cohort in ELIGIBILITY else "original")[0]
        notes += [f"{cohort}: {method} {reason}" for method, reason in benchmark.unavailable.items()]
    return loaded, notes


def run_patient_estimates(settings: RunSettings) -> List[str]:
    """Original-depth CRPC-WCDT and BLCA-RA: Proteus against every comparator with paired intervals.

    What the COMPLETE panels do not hold: the paired difference of Proteus
    to each comparator (every method rescored on the same draw of patients),
    AUROC of activity calls with intervals and class counts, and the cut at
    which each method is called.
    """
    out_dir = settings.section_dir("Benchmarking_Patient/COMPLETE")
    gene_sets = call_gene_sets()
    methods = [*COMPARED_METHODS, *BASELINES]
    cut_table = activity_cuts(methods, settings.cache_dir)
    write_table(cut_table, out_dir / "activity_cuts.tsv")
    cuts = dict(zip(cut_table["method"], cut_table["cut"]))
    cohorts, notes = _original_depth_cohorts(PATIENT_BENCHMARK_COHORTS, COMPARED_METHODS, settings, with_proteus_fields=True)
    estimates = []
    for cohort, cell in cohorts.items():
        add_baselines(cell)
        context = {"dataset": cohort, "cohort": cohort, "protocol": "original", "target_depth": "original", "target_tfx": "native"}
        estimates.append(score_cell(cell, methods, settings, context, gene_sets, cuts=cuts)[0])
    if not estimates:
        return notes
    table = pd.concat(estimates, ignore_index=True)
    write_table(table, out_dir / "estimates.tsv")
    shown = list(PATIENT_BENCHMARK_COHORTS)
    _plot_paired_differences(table, "gvw_rho", out_dir / "gvw_rho_paired_difference", "ΔρGVW, Proteus − comparator", methods, shown)
    _plot_paired_differences(table, "mae", out_dir / "MAE_paired_difference", "ΔMAE, Proteus − comparator", methods, shown)
    return notes


def _condition_labels(table: pd.DataFrame) -> pd.DataFrame:
    table = table.copy()
    table["depth_label"] = [value if isinstance(value, str) else f"{value:g}\u00d7" for value in table["target_depth"]]
    table["tfx_label"] = [value if isinstance(value, str) else f"{100 * value:g}%" for value in table["target_tfx"]]
    return table


def run_synthetic_estimates(settings: RunSettings) -> List[str]:
    """PHS by depth and tumor fraction: every method and its paired difference to Proteus, xenograft lines resampled."""
    out_dir = settings.section_dir("Benchmarking_Synthetic/COMPLETE")
    benchmark = load_benchmark("PHS", COMPARED_METHODS, settings.cache_dir, with_proteus_fields=True)
    methods = [*COMPARED_METHODS, *BASELINES]
    estimates = []
    for (depth, tfx), positions in benchmark.samples.groupby(["target_depth", "target_tfx"]).indices.items():
        mask = np.zeros(len(benchmark.samples), dtype=bool)
        mask[positions] = True
        cell = benchmark.subset(mask)
        add_baselines(cell)
        context = {"dataset": "PHS", "cohort": "PHS", "protocol": "PHS", "target_depth": float(depth), "target_tfx": float(tfx)}
        estimates.append(score_cell(cell, methods, settings, context)[0])
    write_table(_condition_labels(pd.concat(estimates, ignore_index=True)), out_dir / "estimates.tsv")
    return [f"PHS: {method} {reason}" for method, reason in benchmark.unavailable.items()]


def _target_gene_rows(cell: Benchmark, settings: RunSettings, context: Mapping[str, object]) -> pd.DataFrame:
    """Within-gene agreement of the prespecified targets in one condition, with counts when too sparse to plot."""
    rows = cell.gene_rows(TARGET_GENES)
    if rows.size == 0 or not _has_predictions(cell, REFERENCE):
        return pd.DataFrame()
    truth, prediction = cell.truth[rows], cell.scores[REFERENCE][rows]
    design = est.cluster_design(cell.samples["unit"].to_numpy(), cell.samples["stratum"].to_numpy())
    replicates = _replicate_positions(cell.samples, design)
    genes = cell.genes[rows]

    def statistic(draw: np.ndarray) -> Dict[str, float]:
        values = np.full((len(replicates), len(rows)), np.nan)
        for index, positions in enumerate(replicates.values()):
            columns = positions[draw]
            columns = columns[columns >= 0]
            if columns.size >= est.MIN_CORRELATION_N:
                values[index] = est.gene_spearman(truth[:, columns], prediction[:, columns]).rho
        return {f"gene_rho|{gene}": float(value) for gene, value in zip(genes, _finite_mean(values, axis=0))}

    summary = split_statistic(est.paired_cluster_bootstrap(statistic, design, settings.n_draws, settings.seed)).rename(columns={"method": "gene"})
    finite = np.isfinite(truth) & np.isfinite(prediction)
    with np.errstate(invalid="ignore"):
        mae = np.where(finite, np.abs(prediction - truth), 0.0).sum(axis=1) / finite.sum(axis=1)
        active = (truth >= est.ACTIVITY_THRESHOLD) & finite
    details = pd.DataFrame({"gene": genes, "mae": mae, "n_samples": finite.sum(axis=1), "n_truth_active": active.sum(axis=1), "n_truth_inactive": (finite & ~active).sum(axis=1)})
    if "pi_normal" in cell.proteus:
        call_active, call_inactive = est.aor_calls(_mdn_activity_odds_ratio(None, None, cell.proteus["pi_normal"][rows]))
        details["n_called_active"] = (call_active & finite).sum(axis=1)
        details["n_called_inactive"] = (call_inactive & finite).sum(axis=1)
        details["n_abstained"] = details["n_samples"] - details["n_called_active"] - details["n_called_inactive"]
        details["n_calls_correct"] = ((call_active & active) | (call_inactive & finite & ~active)).sum(axis=1)
    table = summary.drop(columns=["comparator", "gene_set"]).merge(details, on="gene", how="left")
    for name, value in reversed(list(context.items())):
        table.insert(0, name, value)
    return table


_TFX_LABELS = ("3%", "5%", "10%")
_LINE_METRICS = {"gvw_rho": "gvw_rho", "sample_rho": "sample_rho_mean", "mae": "mae", "rmse": "rmse"}
_LINE_METRIC_TITLES = [
    ("gvw_rho", "GVW Spearman \u03c1"), ("sample_rho_mean", "Mean Sample Spearman \u03c1"),
    ("mae", "Mean absolute error, log2(CPM+1)"), ("rmse", "RMSE, log2(CPM+1)"),
]


def _depth_labels(table: pd.DataFrame) -> List[str]:
    """Depth labels of the conditions in ``table``, deepest first."""
    return [f"{depth:g}\u00d7" for depth in sorted(set(table["target_depth"]), reverse=True)]


def _plot_grid(table: pd.DataFrame, name: Path, ylabel: str, reference: Optional[float] = None) -> None:
    """One estimate per cohort across target tumor fraction, one strip per depth."""
    if table.empty:
        return
    cohorts = [cohort for cohort in (*PATIENT_BENCHMARK_COHORTS, POOLED_PATIENTS) if cohort in set(table["cohort"])]
    plots.interval_points(
        table, str(name), x="tfx_label", series="cohort", x_order=list(_TFX_LABELS), facet="depth_label", facet_order=_depth_labels(table),
        series_order=cohorts, ylabel=ylabel, reference=reference, xlabel="Target tumor fraction of patient\u2013healthy admixtures",
    )


def run_depth_tfx(settings: RunSettings) -> List[str]:
    """Agreement, error, interval coverage and abstention across the patient-healthy admixtures.

    Only admixtures enter: their depth and tumor fraction are set by
    construction, where a library at its native tumor fraction or original
    depth has neither fixed. Each cohort is scored with the shortlist, and
    the patients of both cohorts pooled with every registered method. A
    condition without predictions is absent and never estimated from its
    neighbours.
    """
    out_dir = settings.section_dir("Benchmarking_Patient/DepthTFx")
    loaded = load_benchmark("PHA", ALL_METHODS, settings.cache_dir, with_proteus_fields=True)
    notes = [f"PHA: {method} {reason}" for method, reason in loaded.unavailable.items()]
    admixed = loaded.samples["protocol"].eq("PHA").to_numpy()
    for method, matrix in loaded.scores.items():
        if not np.isfinite(matrix[:, admixed]).any():
            warn_missing_input(f"Benchmarking_Patient/DepthTFx {method} admixture samples within PHA", method_paths(method, "PHA")[-1])
            notes.append(f"PHA: {method} has no admixture sample")
    benchmark, _ = _eligible(loaded.subset(admixed), "PHA")
    write_table(benchmark.samples.reset_index(), out_dir / "condition_manifest.tsv")
    write_table(coverage_table(benchmark), out_dir / "method_coverage.tsv")

    cells: List[Tuple[Dict[str, object], Benchmark, List[str]]] = []
    populations = [(cohort, benchmark.samples["cohort"].eq(cohort).to_numpy(), SHORTLIST_METHODS) for cohort in PATIENT_BENCHMARK_COHORTS]
    populations.append((POOLED_PATIENTS, np.ones(len(benchmark.samples), dtype=bool), ALL_METHODS))
    for cohort, in_population, methods in populations:
        population = benchmark.subset(in_population)
        for (depth, tfx), positions in population.samples.groupby(["target_depth", "target_tfx"]).indices.items():
            mask = np.zeros(len(population.samples), dtype=bool)
            mask[positions] = True
            context = {"dataset": "PHA", "cohort": cohort, "protocol": "PHA", "target_depth": float(depth), "target_tfx": float(tfx)}
            cells.append((context, population.subset(mask), [*methods, *BASELINES]))

    # Parents present in every admixture cell of their cohort: comparisons across cells on this
    # subset cannot be confounded by a patient who could not be diluted to every target. The
    # pooled population is scored once, on all feasible parents.
    matched: Dict[str, set] = {}
    for context, cell, _ in cells:
        units = set(cell.samples["unit"])
        matched[str(context["cohort"])] = matched.get(str(context["cohort"]), units) & units

    estimates, targets = [], []
    for context, cell, methods in cells:
        in_matched = cell.samples["unit"].isin(matched[str(context["cohort"])]).to_numpy()
        if in_matched.all():
            subsets = [("all feasible parents (= matched)", cell)]
        elif context["cohort"] == POOLED_PATIENTS:
            subsets = [("all feasible parents", cell)]
        else:
            subsets = [("all feasible parents", cell), ("matched parents", cell.subset(in_matched))]
        for parent_set, subset in subsets:
            labelled = {**context, "parent_set": parent_set}
            add_baselines(subset)
            estimates.append(score_cell(subset, methods, settings, labelled)[0])
            targets.append(_target_gene_rows(subset, settings, labelled))
            print(f"  scored {labelled}")

    table = _condition_labels(pd.concat(estimates, ignore_index=True))
    write_table(table, out_dir / "estimates.tsv")
    target_table = pd.concat(targets, ignore_index=True)
    if not target_table.empty:
        target_table = _condition_labels(target_table)
        write_table(target_table, out_dir / "target_genes.tsv")

    primary = table.loc[
        table["universe"].eq("shared") & table["comparator"].eq("") & ~table["parent_set"].eq("matched parents")
        & table["replicate"].isin(_SUMMARY_REPLICATES) & table["gene_set"].eq("all genes")
    ]
    for metric, method, stem, ylabel, reference in (
        ("gvw_rho", REFERENCE, "gvw_rho", "Proteus \u03c1GVW (95% CI, patients resampled)", None),
        ("sample_rho", REFERENCE, "sample_rho", "Proteus mean sample \u03c1 (95% CI)", None),
        ("mae", REFERENCE, "MAE", "Proteus mean absolute error, log2(CPM+1)", None),
        ("pi90_coverage_equal_patient", REFERENCE, "PI90_coverage", "Observed coverage of PI90 (equal-patient mean)", 0.90),
        ("pi90_median_width", REFERENCE, "PI90_width", "Median PI90 width, log2(CPM+1)", None),
        ("abstention_rate", _GATED, "abstention_rate", f"Abstention rate of activity calls (|AOR| \u2264 {est.aor_bound():g})", None),
    ):
        _plot_grid(primary.loc[primary["metric"].eq(metric) & primary["method"].eq(method)], out_dir / f"{stem}_by_depth_and_TFx", ylabel, reference)

    by_cohort = primary.loc[primary["cohort"].isin(PATIENT_BENCHMARK_COHORTS)].rename(columns={"method": "model"})
    for metric, stem, ylabel, reference in (
        ("gvw_rho", "gvw_rho", "\u03c1GVW (95% CI, patients resampled)", 0.0),
        ("mae", "MAE", "Mean absolute error, log2(CPM+1) (95% CI)", None),
    ):
        rows = by_cohort.loc[by_cohort["metric"].eq(metric)]
        if not rows.empty:
            plots.benchmark_condition_panels(
                rows, str(out_dir / f"model_comparison_{stem}"), facet="depth_label", facet_order=_depth_labels(rows),
                model_order=[model for model in [*SHORTLIST_METHODS, *BASELINES] if model in set(rows["model"])],
                cohort_order=list(PATIENT_BENCHMARK_COHORTS), size_by="tfx_label", size_order=list(reversed(_TFX_LABELS)), size_title="Tumor fraction",
                ylabel=ylabel, reference=reference,
            )

    # Every model against tumor fraction at one depth, the patients of both cohorts as one cohort.
    panel = _panel_table(table.loc[table["cohort"].eq(POOLED_PATIENTS) & ~table["parent_set"].eq("matched parents")], _LINE_METRICS, ["target_depth", "target_tfx"])
    panel["depth"] = [f"{value:g}x" for value in panel["target_depth"]]
    panel["tfx"] = [f"TF{value:.2f}" for value in panel["target_tfx"]]
    for view_name, view_models in benchmark_model_views().items():
        model_order = [model for model in view_models if model in set(panel["model"])]
        for depth in sorted(panel["depth"].unique(), key=lambda label: -float(label[:-1])):
            plots.benchmark_depth_lines(
                panel.loc[panel["model"].isin(model_order)], str(out_dir / f"benchmark_lines_{depth}_{view_name}"), depth=depth, model_order=model_order,
                metric_defs=[(column, title) for column, title in _LINE_METRIC_TITLES if column in panel.columns],
                title=f"Admixture metrics vs TFx \u2014 {depth} depth, {POOLED_PATIENTS} pooled ({view_name}; 95% CI, patients resampled)",
                interval_suffixes=("_ci_low", "_ci_high"),
            )

    if not target_table.empty:
        for gene in TARGET_GENES:
            rows = target_table.loc[target_table["gene"].eq(gene) & ~target_table["parent_set"].eq("matched parents")]
            _plot_grid(rows, out_dir / f"target_gene_{gene}", f"{gene}: within-gene \u03c1 across patients (95% CI)")
    return notes


def nested_gene_orders(n_genes: int, n_orders: int = N_GENE_ORDERS, seed: int = est.BOOTSTRAP_SEED) -> np.ndarray:
    """(n_orders, n_genes) seeded gene permutations; the first k genes of an order are its panel of size k.

    Panels of one order are nested by construction, and the same orders are
    used for every sample, condition and assay.
    """
    rng = np.random.default_rng(seed)
    return np.stack([rng.permutation(n_genes) for _ in range(n_orders)])


def panel_scores(standardised: np.ndarray, orders: np.ndarray, sizes: Sequence[int]) -> np.ndarray:
    """(n_orders, n_sizes, n_samples) mean standardised expression over the first ``size`` genes of each order.

    A sample missing a member is averaged over the members it has, so a panel
    of one gene is defined whenever that gene is.
    """
    finite = np.isfinite(standardised)
    values = np.where(finite, standardised, 0.0)
    scores = np.full((orders.shape[0], len(sizes), standardised.shape[1]), np.nan)
    for index, order in enumerate(orders):
        totals = np.cumsum(values[order], axis=0)
        counts = np.cumsum(finite[order], axis=0)
        for position, size in enumerate(sizes):
            with np.errstate(invalid="ignore", divide="ignore"):
                scores[index, position] = np.where(counts[size - 1] > 0, totals[size - 1] / counts[size - 1], np.nan)
    return scores


def _pearson_last_axis(values: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Pearson correlation along the last axis between each row of ``values`` and ``target``."""
    paired = np.isfinite(values) & np.isfinite(target)
    n = paired.sum(axis=-1)
    x = np.where(paired, values, 0.0)
    y = np.where(paired, np.broadcast_to(target, values.shape), 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        x_centred = np.where(paired, x - (x.sum(axis=-1) / n)[..., None], 0.0)
        y_centred = np.where(paired, y - (y.sum(axis=-1) / n)[..., None], 0.0)
        r = (x_centred * y_centred).sum(axis=-1) / np.sqrt((x_centred ** 2).sum(axis=-1) * (y_centred ** 2).sum(axis=-1))
    return np.where(n >= est.MIN_CORRELATION_N, r, np.nan)


def panel_size_cell(
    cell: Benchmark, member_rows: np.ndarray, centre: np.ndarray, scale: np.ndarray, orders: np.ndarray, sizes: Sequence[int],
) -> pd.DataFrame:
    """Agreement of reduced-panel scores of one gene set with its full-set tissue score, across the patients of one condition.

    Scores are the mean expression of the panel genes after standardising
    each gene with its mean and s.d. in the TDS training RNA, for tissue and
    prediction alike, so a single-gene panel is defined and no test RNA sets
    the scale. Three panels are scored at every size: tissue RNA on random
    panels (what panel composition alone costs), Proteus on the same random
    panels, and Proteus on its most confident genes, ranked once by the
    median absolute activity odds ratio over the samples of the condition
    (predictions only, never the RNA). Agreement is Pearson's r across
    patients; donor replicate sets are scored separately and averaged.
    """
    truth_z = (cell.truth[member_rows] - centre[:, None]) / scale[:, None]
    prediction_z = (cell.scores[REFERENCE][member_rows] - centre[:, None]) / scale[:, None]
    full = panel_scores(truth_z, orders[:1], [len(member_rows)])[0, 0]
    design = est.cluster_design(cell.samples["unit"].to_numpy(), cell.samples["stratum"].to_numpy())
    replicates = [positions[positions >= 0] for positions in _replicate_positions(cell.samples, design).values()]

    def agreement(scores: np.ndarray) -> np.ndarray:
        """(n_orders, n_sizes) agreement with the full tissue score, averaged over donor replicate sets."""
        values = [_pearson_last_axis(scores[:, :, columns], full[columns]) for columns in replicates if columns.size >= est.MIN_CORRELATION_N]
        return _finite_mean(np.stack(values), axis=0) if values else np.full(scores.shape[:2], np.nan)

    confidence = _finite_mean(np.abs(_mdn_activity_odds_ratio(None, None, cell.proteus["pi_normal"][member_rows])), axis=1)
    by_confidence = np.argsort(-np.where(np.isfinite(confidence), confidence, -np.inf), kind="stable")[None, :]
    series = {
        PANEL_SERIES[0]: _finite_mean(agreement(panel_scores(truth_z, orders, sizes)), axis=0),
        PANEL_SERIES[1]: _finite_mean(agreement(panel_scores(prediction_z, orders, sizes)), axis=0),
        PANEL_SERIES[2]: agreement(panel_scores(prediction_z, by_confidence, sizes))[0],
    }
    return pd.DataFrame([
        {"series": name, "panel_size": size, "agreement": float(values[position]), "n_units": len(design.clusters), "n_samples": cell.truth.shape[1]}
        for name, values in series.items() for position, size in enumerate(sizes)
    ])


def _panel_conditions(samples: pd.DataFrame) -> Dict[str, Tuple[str, np.ndarray]]:
    """Condition label -> (protocol, sample mask) at the panel depth: native tumor fraction, then each dilution from high to low."""
    at_depth = samples["target_depth"].eq(PANEL_DEPTH).to_numpy()
    conditions = {f"{PANEL_DEPTH:g}\u00d7, native TFx": ("native_downsampled", at_depth & samples["protocol"].eq("native_downsampled").to_numpy())}
    diluted = at_depth & samples["protocol"].eq("PHA").to_numpy()
    for tfx in sorted(samples.loc[diluted, "target_tfx"].dropna().unique(), reverse=True):
        conditions[f"{PANEL_DEPTH:g}\u00d7, {100 * tfx:g}% TFx"] = ("PHA", diluted & samples["target_tfx"].eq(tfx).to_numpy())
    return conditions


def _original_depth_agreement(gene_sets: Mapping[str, Sequence[str]], baseline: pd.DataFrame, settings: RunSettings) -> pd.Series:
    """Pearson's r across the pooled patients between the full-set Proteus and tissue scores of each gene set, at original depth.

    Scores are standardised as in ``panel_size_cell``. This is the starting
    agreement that dilution and smaller panels then erode, measured on
    libraries that are not part of the panel-size conditions.
    """
    tissue, predicted = [], []
    for cohort in PATIENT_BENCHMARK_COHORTS:
        benchmark, _ = _eligible(load_benchmark(cohort, [REFERENCE], settings.cache_dir), "original")
        if not _has_predictions(benchmark, REFERENCE):
            return pd.Series(dtype=float)
        tissue.append(pd.DataFrame(benchmark.truth, index=benchmark.genes, columns=benchmark.samples["unit"].to_numpy()))
        predicted.append(pd.DataFrame(benchmark.scores[REFERENCE], index=benchmark.genes, columns=benchmark.samples["unit"].to_numpy()))
    tissue_all, predicted_all = pd.concat(tissue, axis=1, join="inner"), pd.concat(predicted, axis=1, join="inner")
    standardisable = set(tissue_all.index.intersection(baseline.index[baseline["sd"] > 0]))
    agreement = {}
    for gene_set, members in gene_sets.items():
        members = [gene for gene in members if gene in standardisable]
        centre, scale = baseline.loc[members, "mean"].to_numpy()[:, None], baseline.loc[members, "sd"].to_numpy()[:, None]
        tissue_score = _finite_mean((tissue_all.loc[members].to_numpy(dtype=np.float64) - centre) / scale, axis=0)
        predicted_score = _finite_mean((predicted_all.loc[members].to_numpy(dtype=np.float64) - centre) / scale, axis=0)
        agreement[gene_set] = float(_pearson_last_axis(predicted_score, tissue_score))
    return pd.Series(agreement, dtype=float)


def run_panel_size(settings: RunSettings) -> List[str]:
    """How agreement of a program score with tissue falls as its gene panel shrinks, by tumor fraction at 30x.

    Every Hallmark set listing exactly 200 genes is scored on its usable
    members (present in RNA and predictions, with variance in the training
    RNA) and on panels of 100 down to 1 gene, across the patients of both
    cohorts pooled. Lines are the median over gene sets and bands their 5th
    to 95th percentile; random panels are averaged over the seeded gene
    orders within a set first. The analysis is drawn for all sets and for
    the ``N_TOP_GENE_SETS`` that Proteus recovers best at original depth
    with the full set, where there is agreement for dilution to erode. This
    removes genes from a score and does not pool sequencing reads.
    """
    out_dir = settings.section_dir("Benchmarking_Patient/PanelSize")
    baseline = training_expression_baseline()
    gene_sets = {name: list(dict.fromkeys(genes)) for name, genes in load_gmt(GSEA_HALLMARK_GMT, description="Hallmark GMT").items() if len(genes) == HALLMARK_SET_SIZE}
    loaded = load_benchmark("PHA", [REFERENCE], settings.cache_dir, with_proteus_fields=True)
    notes: List[str] = []
    usable = loaded.genes.intersection(baseline.index[baseline["sd"] > 0])
    membership, tables = [], []
    cells: Dict[str, Benchmark] = {}
    for condition, (protocol, mask) in _panel_conditions(loaded.samples).items():
        has_prediction = mask & np.isfinite(loaded.scores[REFERENCE]).any(axis=0) if REFERENCE in loaded.scores else np.zeros_like(mask)
        if not has_prediction.any():
            warn_missing_input(f"Benchmarking_Patient/PanelSize {REFERENCE} samples at {condition} within PHA", method_paths(REFERENCE, "PHA")[-1])
            notes.append(f"{condition}: no {REFERENCE} prediction")
            continue
        cells[condition] = _eligible(loaded.subset(has_prediction), protocol)[0]
    original_depth = _original_depth_agreement(gene_sets, baseline, settings)
    top_sets = list(original_depth.dropna().sort_values(ascending=False, kind="stable").index[:N_TOP_GENE_SETS])
    if original_depth.dropna().empty:
        notes.append(f"no original-depth {REFERENCE} predictions for both cohorts; the best-recovered sets are not drawn")
    for gene_set, listed in gene_sets.items():
        members = [gene for gene in listed if gene in usable]
        membership.append({
            "gene_set": gene_set, "n_listed": len(listed), "n_usable": len(members),
            "original_depth_agreement": original_depth.get(gene_set, np.nan), "best_recovered": gene_set in top_sets,
        })
        member_rows = loaded.gene_rows(members)
        centre = baseline["mean"].reindex(members).to_numpy(dtype=np.float64)
        scale = baseline["sd"].reindex(members).to_numpy(dtype=np.float64)
        orders = nested_gene_orders(len(members), N_GENE_ORDERS, settings.seed)
        sizes = [len(members), *[size for size in PANEL_SIZES if size < len(members)]]
        for condition, cell in cells.items():
            table = panel_size_cell(cell, member_rows, centre, scale, orders, sizes)
            table["panel"] = np.where(table["panel_size"] == len(members), "all", table["panel_size"].astype(str))
            tables.append(table.assign(condition=condition, gene_set=gene_set))
    write_table(pd.DataFrame(membership), out_dir / "gene_set_membership.tsv")
    if not tables:
        return notes
    by_set = pd.concat(tables, ignore_index=True)
    write_table(by_set, out_dir / "panel_size_by_gene_set.tsv")
    cohorts = " and ".join(PATIENT_BENCHMARK_COHORTS)
    views = {"panel_size": (by_set, f"{len(gene_sets)} Hallmark sets")}
    if top_sets:
        views["panel_size_best_recovered_sets"] = (
            by_set.loc[by_set["gene_set"].isin(top_sets)], f"the {len(top_sets)} sets best recovered at original depth",
        )
    for stem, (rows, described) in views.items():
        summary = rows.groupby(["condition", "series", "panel"], sort=False)["agreement"].agg(
            estimate="median", band_low=lambda values: values.quantile(0.05), band_high=lambda values: values.quantile(0.95), n_gene_sets="count",
        ).reset_index()
        summary = summary.merge(rows.groupby("condition", sort=False)[["n_units", "n_samples"]].first().reset_index(), on="condition")
        plots.panel_size_curves(
            summary, str(out_dir / stem), facet="condition", facet_order=list(cells), series="series", series_order=list(PANEL_SERIES),
            panel_order=["all", *[str(size) for size in PANEL_SIZES]],
            ylabel="Pearson r with the full-set tissue score\n(median and 5-95% range over gene sets)",
            title=f"Hallmark program scores by panel size \u2014 {cohorts} pooled, {described}",
        )
    return [*notes, f"{len(gene_sets)} Hallmark sets list {HALLMARK_SET_SIZE} genes; usable members {min(row['n_usable'] for row in membership)}-{max(row['n_usable'] for row in membership)}"]


def run_ablations(settings: RunSettings) -> List[str]:
    """Input and output-head ablations against the full model in CRPC-WCDT and BLCA-RA, with paired differences to Proteus."""
    out_dir = settings.section_dir("Benchmarking_Patient/Ablations")
    cohorts, notes = _original_depth_cohorts(PATIENT_BENCHMARK_COHORTS, ABLATION_METHODS, settings)
    estimates = []
    for cohort, cell in cohorts.items():
        context = {"dataset": cohort, "cohort": cohort, "protocol": "original", "target_depth": "original", "target_tfx": "native"}
        estimates.append(score_cell(cell, ABLATION_METHODS, settings, context)[0])
    registry = method_registry_table()
    write_table(registry.loc[registry["method"].isin(ABLATION_METHODS)], out_dir / "ablation_inputs.tsv")
    write_table(pd.DataFrame({"pending": notes}), out_dir / "pending_inputs.tsv")
    if not estimates:
        return notes
    table = pd.concat(estimates, ignore_index=True)
    write_table(table, out_dir / "estimates.tsv")
    shown = list(PATIENT_BENCHMARK_COHORTS)
    _plot_cohort_estimates(table, out_dir, ABLATION_METHODS, "Ablations", shown)
    _plot_paired_differences(table, "gvw_rho", out_dir / "gvw_rho_paired_difference", "ΔρGVW, Proteus − ablation", ABLATION_METHODS, shown)
    _plot_paired_differences(table, "mae", out_dir / "MAE_paired_difference", "ΔMAE, Proteus − ablation", ABLATION_METHODS, shown)
    return notes
