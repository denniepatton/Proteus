"""Benchmarking_Synthetic (PHS) and Benchmarking_Patient (CRPC-WCDT, BLCA-RA) groups."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from concurrent.futures import as_completed, ProcessPoolExecutor
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from analysis.analysis_utils import (
    clean_epicseq_sample_names,
    clean_epicseq_sample_names_wcdt,
    compute_gene_variance,
    compute_onoff_confusion,
    compute_subset_metrics,
    ensure_dir,
    gene_list_available,
    get_gene_list,
    load_holdout_predictions_proteus_full,
    load_pdx_truth_for_phs,
    load_truth,
    mdn_activity_odds_ratio_wide,
    parse_phs_sample,
    PROJECT_ROOT,
    read_long_matrices,
)
from analysis.pipeline_config import (
    BENCHMARK_COMPLETE_MODELS,
    benchmark_model_views,
    PATIENT_BENCHMARK_COHORTS,
    SAMPLE_INVARIANT_MODELS,
)
from analysis.plot_utils import (
    benchmark_cohort_boxplots,
    benchmark_cohort_histograms,
    benchmark_cohort_retention_curve,
    benchmark_depth_lines,
    benchmark_patient_onoff_confusion_plot,
    ci_width_vs_absolute_residual_scatter,
    roc_gene_calling,
)
from analysis.panel_size import run_panel_size
from analysis.benchmark_estimates import (
    benchmark_inputs,
    run_ablations,
    run_depth_tfx,
    run_patient_estimates,
    run_synthetic_estimates,
)
from analysis.ci_driver_analysis import run_ci_driver_analysis
from analysis import estimands as est
from analysis.cohorts import canonical_sample_id, condition_table
from analysis.estimands import aor_bound
from analysis.comparators import (
    BASELINES,
    METHODS,
    activity_cuts,
    load_method_matrix,
    method_path,
    method_paths,
    training_expression_baseline,
)
from analysis.activity_calls import (
    flatten_activity_odds_ratio_pairs,
    model_activity_odds_ratio_block,
    ONOFF_THRESHOLD,
    write_pooled_benchmark_threshold_artifacts,
)
from analysis.common import (
    warn_missing_input,
    apply_prefix_map,
    build_prefix_map,
    file_manifest_entry,
    filter_prediction_bundle_to_samples,
    filter_wide_to_samples,
    load_filtered_subtypes_for_reference,
    maybe,
    MDN_PARAM_KEYS,
    prepare_proteus_analysis_bundle,
    require_existing_path,
    RunSettings,
    run_section,
    run_settings,
    section_results_dir,
    should_skip_section,
    write_run_manifest,
)

__all__ = ['panel_metric_values', 'panel_metric_intervals', 'run_benchmarking', 'run_benchmarking_panft']


# ---------------------------------------------------------------------------
# Analysis group: Benchmarking (PHS holdout — model comparison)
# ---------------------------------------------------------------------------

# TFx/depth grid and models — per README spec
_BENCH_TFX_ORDER = ["TF0.50", "TF0.30", "TF0.10", "TF0.05", "TF0.03", "TF0.01"]
_BENCH_DEPTH_ORDER = ["10x", "5x"]
_BENCH_EXCLUDED_DEPTHS = {"1x", "30x", "50x"}


def _shared_benchmark_universe(
    truth_wide: pd.DataFrame,
    model_preds: Dict[str, pd.DataFrame],
) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    """Truth and every model restricted to the gene-sample pairs finite for the truth and all models.

    Methods cover different genes (EPIC-Seq and APEX use their own gene
    tables), so scoring each on its own pairs would compare them on different
    transcriptomes. Pairs outside the shared set become NaN in every table,
    which the metric functions already leave out.
    """
    shared = np.isfinite(truth_wide.to_numpy(dtype=np.float64))
    aligned = {name: table.reindex(index=truth_wide.index, columns=truth_wide.columns) for name, table in model_preds.items()}
    for table in aligned.values():
        shared &= np.isfinite(table.to_numpy(dtype=np.float64))
    return truth_wide.where(shared), {name: table.where(shared) for name, table in aligned.items()}


def _add_benchmark_baselines(truth_wide: pd.DataFrame, model_preds: Dict[str, pd.DataFrame]) -> None:
    """Add the training-mean baseline on the pairs of ``truth_wide``: each gene's mean tumor RNA over the TDS training units."""
    finite = truth_wide.notna()
    training_mean = training_expression_baseline()["mean"].reindex(truth_wide.index).to_numpy(dtype=np.float64)
    model_preds["TrainingMean"] = pd.DataFrame(
        np.repeat(training_mean[:, None], truth_wide.shape[1], axis=1), index=truth_wide.index, columns=truth_wide.columns,
    ).where(finite)


def _validate_phs_sample_names(sample_names: Sequence[str], *, model_name: str) -> None:
    invalid_samples: List[str] = []
    for sample_name in sample_names:
        sample_name = str(sample_name)
        try:
            parse_phs_sample(sample_name)
        except ValueError:
            invalid_samples.append(sample_name)
            if len(invalid_samples) >= 5:
                break
    if invalid_samples:
        raise ValueError(
            f"Benchmarking_Synthetic loaded non-PHS sample names for {model_name}: "
            f"{invalid_samples}. Check the source predictions file."
        )


def _benchmark_grid_sample_names(sample_names: Sequence[str]) -> Tuple[List[str], List[str]]:
    """Split PHS sample names into in-grid and ignored benchmarking samples."""
    in_grid: List[str] = []
    ignored: List[str] = []
    allowed_depths = set(_BENCH_DEPTH_ORDER)
    allowed_tfx = set(_BENCH_TFX_ORDER)

    for sample_name in sample_names:
        sample_name = str(sample_name)
        info = parse_phs_sample(sample_name)
        if info["coverage"] in allowed_depths and info["tfx"] in allowed_tfx:
            in_grid.append(sample_name)
        else:
            ignored.append(sample_name)

    return sorted(in_grid), sorted(ignored)


def _validate_synthetic_sample_axes(
    sample_axes: Dict[str, pd.Index],
) -> Tuple[str, List[str], Dict[str, List[str]]]:
    if not sample_axes:
        raise ValueError("Benchmarking_Synthetic did not load any sample axes.")

    reference_model = next(iter(sample_axes))
    ignored_samples_by_model: Dict[str, List[str]] = {}

    reference_raw_samples = sorted(str(sample_name) for sample_name in sample_axes[reference_model])
    _validate_phs_sample_names(reference_raw_samples, model_name=reference_model)
    reference_samples, ignored_reference_samples = _benchmark_grid_sample_names(reference_raw_samples)
    ignored_samples_by_model[reference_model] = ignored_reference_samples
    reference_set = set(reference_samples)

    for model_name, sample_index in sample_axes.items():
        sample_names = [str(sample_name) for sample_name in sample_index]
        _validate_phs_sample_names(sample_names, model_name=model_name)
        grid_sample_names, ignored_samples = _benchmark_grid_sample_names(sample_names)
        ignored_samples_by_model[model_name] = ignored_samples
        sample_set = set(grid_sample_names)
        if sample_set == reference_set:
            continue
        missing = sorted(reference_set - sample_set)
        extra = sorted(sample_set - reference_set)
        raise ValueError(
            f"Benchmarking_Synthetic sample mismatch for {model_name} relative to {reference_model}. "
            f"Missing {len(missing)} in-grid samples and found {len(extra)} unexpected in-grid samples. "
            f"Missing examples: {missing[:5]}. Extra examples: {extra[:5]}."
        )

    return reference_model, reference_samples, ignored_samples_by_model


# Scalar metrics of the benchmark panels that carry a patient-resampled interval. The number of genes above a
# correlation cut has none: a draw repeats patients, the ties widen every gene's correlation, and the resampled
# count sits well above the observed one, so its percentiles do not bracket the value they would be drawn through.
_INTERVAL_METRICS = ("gvw_rho", "mean_gene_rho", "median_gene_rho", "mean_top10pct_gene_rho", "rmse", "sample_rho_mean")
_INTERVAL_SUFFIXES = ("_ci_low", "_ci_high")


def panel_metric_values(truth: np.ndarray, prediction: np.ndarray, weights: Optional[np.ndarray] = None) -> Dict[str, float]:
    """The gene-level scalar metrics of the benchmark panels for one model, as ``compute_subset_metrics`` defines them.

    Works on arrays so that a bootstrap can score resampled patients, where
    one patient may appear twice. ``weights`` are per-gene truth variances;
    without them they are taken from ``truth``, so a draw re-estimates them
    from its own patients.
    """
    correlation = est.gene_spearman(truth, prediction)
    rho = correlation.rho
    usable = correlation.n_pairs >= est.MIN_CORRELATION_N
    weights = est.truth_variance(truth) if weights is None else np.asarray(weights, dtype=np.float64)
    defined = np.isfinite(rho)
    paired = np.isfinite(truth) & np.isfinite(prediction)
    with np.errstate(invalid="ignore", divide="ignore"):
        gene_rmse = np.sqrt(np.where(paired, (prediction - truth) ** 2, 0.0).sum(axis=1) / paired.sum(axis=1))
    candidates = np.flatnonzero(usable)
    n_top = max(1, int(np.ceil(candidates.size * 0.10)))
    top = candidates[np.argsort(-np.where(np.isfinite(weights[candidates]), weights[candidates], -np.inf), kind="stable")[:n_top]]
    top = top[np.isfinite(weights[top]) & defined[top]]
    return {
        "gvw_rho": est.weighted_gene_mean(rho, weights),
        "mean_gene_rho": float(rho[defined].mean()) if defined.any() else float("nan"),
        "median_gene_rho": float(np.median(rho[defined])) if defined.any() else float("nan"),
        "mean_top10pct_gene_rho": float(rho[top].mean()) if top.size else float("nan"),
        "n_genes_rho_ge070": float((rho[defined] >= 0.70).sum()),
        "rmse": float(gene_rmse[usable].mean()) if usable.any() else float("nan"),
    }


def panel_metric_intervals(
    truth: pd.DataFrame, predictions: Mapping[str, pd.DataFrame], units: Sequence[str], strata: Sequence[str], settings: RunSettings,
    weights: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Patient-resampled 95% intervals of the panel metrics: one row per model, ``<metric>_ci_low`` / ``<metric>_ci_high`` columns.

    Biological units (patients, or xenograft lines) are redrawn within
    strata and every model is rescored on the same draw. The panels keep
    their point estimates; only the intervals come from here.
    """
    truth_values = truth.to_numpy(dtype=np.float64)
    values = {model: table.reindex(index=truth.index, columns=truth.columns).to_numpy(dtype=np.float64) for model, table in predictions.items()}
    sample_rho = {model: est.sample_spearman(truth_values, matrix)[0] for model, matrix in values.items()}
    design = est.cluster_design(units, strata)

    def statistic(draw: np.ndarray) -> Dict[str, float]:
        columns = est.draw_columns(design, draw)
        drawn_truth = truth_values[:, columns]
        scored: Dict[str, float] = {}
        for model, matrix in values.items():
            metrics = panel_metric_values(drawn_truth, matrix[:, columns], weights)
            scored.update({f"{model}|{metric}": metrics[metric] for metric in _INTERVAL_METRICS if metric in metrics})
            drawn_rho = sample_rho[model][columns]
            scored[f"{model}|sample_rho_mean"] = float(np.nanmean(drawn_rho)) if np.isfinite(drawn_rho).any() else float("nan")
        return scored

    summary = est.paired_cluster_bootstrap(statistic, design, settings.n_draws, settings.seed, settings.n_workers)
    summary[["model", "metric"]] = summary["statistic"].str.split("|", expand=True)
    wide = summary.pivot(index="model", columns="metric", values=["ci_low", "ci_high"])
    return pd.DataFrame({
        f"{metric}{suffix}": wide[(bound, metric)]
        for metric in _INTERVAL_METRICS for bound, suffix in zip(("ci_low", "ci_high"), _INTERVAL_SUFFIXES)
    }).reset_index()


def _bench_worker(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Process-pool worker for one (tfx, depth, model) benchmark combo."""
    m = compute_subset_metrics(
        payload["tw"], payload["pw"], n_workers=1, var_map=payload["var_map"],
    )
    return {
        "tfx": payload["tfx"],
        "depth": payload["depth"],
        "model": payload["model"],
        "m": m,
    }


def _write_synthetic_benchmark_view(
    metrics_table: pd.DataFrame,
    gene_rho_table: pd.DataFrame,
    sample_rho_table: pd.DataFrame,
    out_dir: str,
    view_name: str,
    model_order: Sequence[str],
    overwrite: bool,
    var_map: Dict[str, float],
) -> None:
    """Write one filtered synthetic benchmarking view (COMPLETE or SUBSET)."""
    view_out = ensure_dir(os.path.join(out_dir, view_name))
    metrics_view = metrics_table[metrics_table["model"].isin(model_order)].copy()
    gene_rho_view = gene_rho_table[gene_rho_table["model"].isin(model_order)].copy()
    sample_rho_view = sample_rho_table[sample_rho_table["model"].isin(model_order)].copy()

    if metrics_view.empty:
        return

    metrics_view.to_csv(
        os.path.join(view_out, "summary_benchmarking.tsv"), sep="\t", index=False,
    )

    if not metrics_view.empty:
        for depth_val in ["10x", "5x"]:
            maybe(
                benchmark_depth_lines,
                overwrite,
                metrics_view,
                os.path.join(view_out, f"benchmark_lines_{depth_val}"),
                depth=depth_val,
                model_order=model_order,
                interval_suffixes=_INTERVAL_SUFFIXES,
            )
def _write_patient_benchmark_view(
    metrics_table: pd.DataFrame,
    gene_rho_table: pd.DataFrame,
    sample_rho_table: pd.DataFrame,
    out_dir: str,
    view_name: str,
    cohort_order: Sequence[str],
    model_order: Sequence[str],
    overwrite: bool,
) -> None:
    """Write one patient benchmarking view (COMPLETE or SUBSET) for the cohorts of ``cohort_order``."""
    view_out = ensure_dir(os.path.join(out_dir, view_name))
    in_view = metrics_table["model"].isin(model_order)
    metrics_view = metrics_table[in_view & metrics_table["cohort"].isin(cohort_order)].copy()
    gene_rho_view = gene_rho_table[gene_rho_table["model"].isin(model_order)].copy()
    sample_rho_view = sample_rho_table[sample_rho_table["model"].isin(model_order) & sample_rho_table["cohort"].isin(cohort_order)].copy()

    if metrics_view.empty:
        return

    metrics_view.to_csv(os.path.join(view_out, "summary_benchmarking.tsv"), sep="\t", index=False)

    for metric_col, ylabel in [
        ("gvw_rho", "GVW-ρ"),
        ("mean_gene_rho", "Mean Gene ρ"),
        ("rmse", "Mean Gene RMSE"),
        ("mean_top10pct_gene_rho", "Mean ρ (Top 10%)"),
        ("n_genes_rho_ge070", "Genes with ρ≥0.70"),
    ]:
        interval_cols = (f"{metric_col}{_INTERVAL_SUFFIXES[0]}", f"{metric_col}{_INTERVAL_SUFFIXES[1]}")
        has_interval = all(column in metrics_view.columns for column in interval_cols)
        maybe(
            benchmark_cohort_boxplots,
            overwrite,
            metrics_view,
            os.path.join(view_out, f"benchmark_cohort_{metric_col}"),
            metric_col=metric_col,
            ylabel=f"{ylabel} (95% CI, patients resampled)" if has_interval else ylabel,
            title=f"Benchmarking Patient ({view_name}) — {ylabel}",
            cohort_order=cohort_order,
            model_order=model_order,
            interval_cols=interval_cols if has_interval else None,
        )

    if not sample_rho_view.empty:
        maybe(
            benchmark_cohort_boxplots,
            overwrite,
            sample_rho_view,
            os.path.join(view_out, "benchmark_cohort_sample_rho"),
            metric_col="spearman_rho",
            ylabel="Sample ρ",
            title=f"Benchmarking Patient ({view_name}) — Per-Sample Spearman ρ",
            cohort_order=cohort_order,
            model_order=model_order,
        )

    # A model that predicts one value per gene has no correlation across samples to distribute.
    gene_rho_view = gene_rho_view[~gene_rho_view["model"].isin(SAMPLE_INVARIANT_MODELS)]
    distribution_order = [model for model in model_order if model not in SAMPLE_INVARIANT_MODELS]
    if not gene_rho_view.empty:
        maybe(
            benchmark_cohort_histograms,
            overwrite,
            gene_rho_view,
            os.path.join(view_out, "benchmark_cohort_gene_rho_hist"),
            cohort_order=cohort_order,
            model_order=distribution_order,
            title=f"Benchmarking Patient ({view_name}) — Per-Gene Spearman ρ",
        )

        maybe(
            benchmark_cohort_retention_curve,
            overwrite,
            gene_rho_view,
            os.path.join(view_out, "benchmark_cohort_gene_rho_retention_curve"),
            cohort_order=cohort_order,
            model_order=distribution_order,
            title=f"Benchmarking Patient ({view_name}) — Mean Spearman ρ by Retained Genes",
        )


# EPIC-Seq sample name cleaners per cohort.  CRPC-WCDT uses long-form
# names (e.g. DTB-097-Progression-cfDNA_recalibrated) while BLCA-RA uses
# the standard cram suffix form (e.g. 15-109_1107.cram).
_PANFT_EPIC_CLEANERS = {
    "CRPC-WCDT": clean_epicseq_sample_names_wcdt,
    "BLCA-RA": clean_epicseq_sample_names,
}

_ROC_GENE_SETS = {
    "DruggableGenome_Tier1": "DruggableGenome_Tier1",
    "CancerSurfaceome": "CancerSurfaceome",
}


def _compute_roc_for_model(
    truth_flat: np.ndarray,
    pred_flat: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compute ROC curve for binary on/off classification.

    truth_flat and pred_flat are 1-D arrays of matching length.
    Binary labels: truth >= threshold → on (1), else off (0).
    """
    from sklearn.metrics import roc_curve, roc_auc_score

    y_true = (truth_flat >= ONOFF_THRESHOLD).astype(int)
    # One observed class carries no discrimination information: undefined, not 0.5.
    if y_true.sum() == 0 or y_true.sum() == len(y_true):
        return np.array([]), np.array([]), float("nan")

    auc = roc_auc_score(y_true, pred_flat)
    fpr, tpr, _ = roc_curve(y_true, pred_flat)
    return fpr, tpr, auc


def _shared_roc_pair_arrays(
    truth_wide: pd.DataFrame,
    model_preds: Dict[str, pd.DataFrame],
    common_genes: Sequence[str],
    model_order: Sequence[str],
) -> Tuple[List[str], np.ndarray, Dict[str, np.ndarray]]:
    """Align ROC comparisons to the largest finite intersection across models."""
    comparable_models = [
        model_name
        for model_name in model_order
        if model_name in model_preds
    ]
    if not comparable_models:
        return [], np.array([], dtype=np.float64), {}

    common_samples = [
        sample
        for sample in truth_wide.columns
        if all(sample in model_preds[model_name].columns for model_name in comparable_models)
    ]
    aligned_genes = [
        gene_name
        for gene_name in common_genes
        if all(gene_name in model_preds[model_name].index for model_name in comparable_models)
    ]
    if len(common_samples) < 3 or len(aligned_genes) < 5:
        return [], np.array([], dtype=np.float64), {}

    truth_block = truth_wide.loc[aligned_genes, common_samples].to_numpy(dtype=np.float64)
    valid = np.isfinite(truth_block)
    pred_blocks: Dict[str, np.ndarray] = {}
    for model_name in comparable_models:
        pred_block = model_preds[model_name].loc[aligned_genes, common_samples].to_numpy(dtype=np.float64)
        pred_blocks[model_name] = pred_block
        valid &= np.isfinite(pred_block)

    if int(valid.sum()) < 10:
        return [], np.array([], dtype=np.float64), {}

    truth_flat = truth_block[valid]
    pred_flat_map = {
        model_name: pred_block[valid]
        for model_name, pred_block in pred_blocks.items()
    }
    return comparable_models, truth_flat, pred_flat_map


def _run_roc_gene_calling(
    truth_wide: pd.DataFrame,
    model_preds: Dict[str, pd.DataFrame],
    proteus_mdn: Dict[str, Dict[str, Optional[pd.DataFrame]]],
    out_dir: str,
    overwrite: bool,
    model_order: Sequence[str],
    cohort: str,
) -> None:
    """Compute and plot ROC curves for on/off gene calling.

    Parameters
    ----------
    proteus_mdn : dict
        ``{model_name: {mdn_key: wide_df_or_none}}`` for Proteus models with
        full MDN parameter outputs.
    """
    for gs_display, gs_key in _ROC_GENE_SETS.items():
        if not gene_list_available(gs_key):
            continue
        gene_list = list(dict.fromkeys(get_gene_list(gs_key)))
        common_genes = [g for g in gene_list if g in truth_wide.index]
        if len(common_genes) < 10:
            print(f"    [skip] ROC {gs_display}: only {len(common_genes)} genes "
                  f"overlap with truth")
            continue

        roc_curves: Dict[str, Tuple[np.ndarray, np.ndarray, float]] = {}

        comparable_models, shared_truth_flat, shared_pred_flat = _shared_roc_pair_arrays(
            truth_wide,
            model_preds,
            common_genes,
            model_order,
        )
        shared_n = int(len(shared_truth_flat))

        for model_name in comparable_models:
            fpr, tpr, auc = _compute_roc_for_model(
                shared_truth_flat,
                shared_pred_flat[model_name],
            )
            if not np.isfinite(auc):
                print(f"    ROC {gs_display}: {model_name} undefined (one activity class among {shared_n} pairs)")
                continue
            roc_curves[model_name] = (fpr, tpr, auc, shared_n)

        if roc_curves:
            maybe(roc_gene_calling, overwrite,
                   roc_curves,
                   os.path.join(out_dir, f"ROC_{gs_display}_{cohort}"),
                   title=f"ROC Gene On/Off — {gs_display} ({cohort})",
                   model_order=list(model_order))

        print(f"    ROC {gs_display}: {len(roc_curves)} curves")


def _call_view_models(view_name: str, view_models: Sequence[str], available: Mapping[str, Any]) -> List[str]:
    """Models of a view that enter its activity-call panels (ROC and on/off confusion).

    The shortlist leaves the training mean to the comparator panels: a
    constant per-gene value says nothing about calling a gene in a sample.
    """
    return [model for model in view_models if model in available and not (view_name == "SUBSET" and model in BASELINES)]


def _confusion_rows(
    truth_wide: pd.DataFrame,
    model_preds: Mapping[str, pd.DataFrame],
    proteus_mdn: Mapping[str, Mapping[str, Optional[pd.DataFrame]]],
    model_order: Sequence[str],
    genes: Sequence[str],
    cohort: str,
    cuts: Mapping[str, float],
) -> List[Dict[str, Any]]:
    """On/off confusion of every model over ``genes`` in one population.

    ``cuts`` gives the score at or above which each method calls a gene
    active (``comparators.activity_cuts``); a method without one makes no
    calls and has no row. A model with mixture weights has a second row,
    ``<model> (uncertainty-informed)``, calling only where the activity odds
    ratio is beyond the run's bound.
    """
    rows: List[Dict[str, Any]] = []
    mdn_keys = ("p0_wide", "pi_gamma_wide", "pi_normal_wide")

    def append(row_model: str, confusion: Dict[str, Any]) -> None:
        if confusion.get("n_total", 0) <= 0:
            return
        fpr = float(confusion.get("fpr", float("nan")))
        rows.append({
            "model": row_model, "cohort": cohort, "uncertainty_rule": f"aor_abs_lt_{aor_bound():g}",
            **{name: int(confusion.get(name, 0)) for name in ("n_total", "n_truth_on", "n_truth_off", "n_on", "n_off", "n_indet")},
            **{name: float(confusion.get(name, float("nan"))) for name in ("accuracy", "ppv", "npv", "sensitivity")},
            "fpr": fpr, "specificity": 1.0 - fpr if np.isfinite(fpr) else float("nan"),
            "coverage": float(confusion.get("coverage", float("nan"))),
        })

    for model_name in model_order:
        if model_name not in model_preds or model_name not in cuts:
            continue
        pred_wide = model_preds[model_name]
        samples = [sample for sample in pred_wide.columns if sample in truth_wide.columns]
        model_genes = [gene_name for gene_name in genes if gene_name in pred_wide.index]
        mdn_tables = proteus_mdn.get(model_name, {})
        if all(mdn_tables.get(key) is not None for key in mdn_keys):
            mdn_genes = [gene_name for gene_name in model_genes if all(gene_name in mdn_tables[key].index for key in mdn_keys)]
            mdn_samples = [sample for sample in samples if all(sample in mdn_tables[key].columns for key in mdn_keys)]
            if len(mdn_genes) >= 5 and len(mdn_samples) >= 3:
                truth = truth_wide.loc[mdn_genes, mdn_samples].to_numpy(dtype=np.float64).ravel()
                prediction = pred_wide.loc[mdn_genes, mdn_samples].to_numpy(dtype=np.float64).ravel()
                activity_odds_ratio = mdn_activity_odds_ratio_wide(
                    *[mdn_tables[key].loc[mdn_genes, mdn_samples] for key in mdn_keys],
                ).to_numpy(dtype=np.float64).ravel()
                append(model_name, compute_onoff_confusion(truth, prediction, threshold=ONOFF_THRESHOLD, prediction_threshold=cuts[model_name]))
                append(f"{model_name} (uncertainty-informed)", compute_onoff_confusion(
                    truth, prediction, activity_odds_ratio_flat=activity_odds_ratio,
                    lower_threshold=-aor_bound(), upper_threshold=aor_bound(), threshold=ONOFF_THRESHOLD,
                ))
                continue
        if len(samples) < 3 or len(model_genes) < 5:
            continue
        append(model_name, compute_onoff_confusion(
            truth_wide.loc[model_genes, samples].to_numpy(dtype=np.float64).ravel(),
            pred_wide.loc[model_genes, samples].to_numpy(dtype=np.float64).ravel(),
            threshold=ONOFF_THRESHOLD, prediction_threshold=cuts[model_name],
        ))
    return rows


def _view_confusion_rows(
    truth_wide: pd.DataFrame,
    model_preds: Mapping[str, pd.DataFrame],
    proteus_mdn: Mapping[str, Mapping[str, Optional[pd.DataFrame]]],
    cohort: str,
    cuts: Mapping[str, float],
) -> Dict[Tuple[str, str], List[Dict[str, Any]]]:
    """Confusion rows of one population for every model view and call gene set."""
    rows: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for gs_display, gs_key in _ROC_GENE_SETS.items():
        if not gene_list_available(gs_key):
            continue
        genes = [gene_name for gene_name in dict.fromkeys(get_gene_list(gs_key)) if gene_name in truth_wide.index]
        if len(genes) < 10:
            continue
        for view_name, view_models in benchmark_model_views().items():
            view_order = _call_view_models(view_name, view_models, model_preds)
            if view_order:
                rows[(view_name, gs_display)] = _confusion_rows(truth_wide, model_preds, proteus_mdn, view_order, genes, cohort, cuts)
    return rows


def _score_patient_models(
    cohort: str, truth_wide: pd.DataFrame, model_preds: Mapping[str, pd.DataFrame], strata: Sequence[str], settings: RunSettings,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Optional[pd.DataFrame]]:
    """Panel metrics of every model on one population: metric rows, per-gene and per-sample correlations, and intervals.

    Each original-depth library is one patient, so the samples are the
    units redrawn for the intervals, within ``strata``.
    """
    model_order = [model for model in BENCHMARK_COMPLETE_MODELS if model in model_preds]
    intervals = None
    if truth_wide.shape[1] >= est.MIN_CORRELATION_N:
        print(f"  Patient-resampled intervals of the panel metrics, {cohort} ({settings.n_draws} draws) ...")
        intervals = panel_metric_intervals(
            truth_wide, {model: model_preds[model] for model in model_order}, list(truth_wide.columns), list(strata), settings,
        ).assign(cohort=cohort)
    metric_rows: List[Dict[str, Any]] = []
    gene_rho_rows: List[Dict[str, Any]] = []
    sample_rho_rows: List[Dict[str, Any]] = []
    for model in model_order:
        m = compute_subset_metrics(truth_wide, model_preds[model])
        metric_rows.append({
            "cohort": cohort, "model": model,
            "sample_rho_mean": float(np.nanmean(m["sample_rho"])) if len(m["sample_rho"]) else np.nan,
            **{name: m[name] for name in ("mean_gene_rho", "median_gene_rho", "gvw_rho", "rmse", "mean_top10pct_gene_rho", "n_genes_rho_ge070")},
            "n_samples": len(m["sample_rho"]),
        })
        gene_rho_rows += [
            {"cohort": cohort, "model": model, "gene": gene, "spearman_rho": rho}
            for gene, rho in zip(m.get("gene_rho_genes", []), m["gene_rho_array"])
        ]
        sample_rho_rows += [{"cohort": cohort, "model": model, "spearman_rho": rho} for rho in m["sample_rho"]]
    return metric_rows, gene_rho_rows, sample_rho_rows, intervals


def run_benchmarking_panft(args: argparse.Namespace) -> None:
    """Benchmarking_Patient: CRPC-WCDT and BLCA-RA at original depth, then the bootstrap sub-analyses.

    The panels compare every registered method on one set of gene-sample
    pairs, per cohort; the paired
    differences of Proteus to each comparator are added to ``COMPLETE``.
    ``Ablations`` holds the input ablations against the full model,
    ``DepthTFx`` the patient-healthy admixtures and ``PanelSize`` the
    Hallmark panel-size experiment.
    """
    print("\n" + "=" * 70)
    print("  ANALYSIS GROUP: Benchmarking_Patient")
    print("=" * 70)

    if not should_skip_section("Benchmarking_Patient", args):
        _run_patient_benchmark(args)
    settings = run_settings(args)
    for directory, name, runner in (
        ("COMPLETE", "Estimates", run_patient_estimates), ("Ablations", "Ablations", run_ablations),
        ("DepthTFx", "DepthTFx", run_depth_tfx), ("PanelSize", "PanelSize", run_panel_size),
    ):
        run_section(f"Benchmarking_Patient/{directory}", runner, lambda name=name: benchmark_inputs(f"Patient_{name}"), settings)


def _run_patient_benchmark(args: argparse.Namespace) -> None:
    """Panels and tables of the original-depth patient benchmark (COMPLETE and SUBSET views)."""
    out_dir = section_results_dir("Benchmarking_Patient")
    write_run_manifest("Benchmarking_Patient", out_dir, args)

    subset_view_models = tuple(benchmark_model_views().get("SUBSET", ()))
    pooled_threshold_pairs: Dict[str, Dict[str, List[np.ndarray]]] = {}
    confusion_rows: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    cohort_inputs: Dict[str, Tuple[pd.DataFrame, Dict[str, pd.DataFrame], Dict[str, Dict[str, Optional[pd.DataFrame]]]]] = {}

    # Pooled uncertainty-vs-residual arrays across both patient cohorts.
    pooled_ci_width: List[np.ndarray] = []
    pooled_ci_abs_residual: List[np.ndarray] = []
    pooled_abs_aor: List[np.ndarray] = []
    pooled_aor_abs_residual: List[np.ndarray] = []
    # Gene labels for subset filtering (tracked independently per x-axis type)
    _pooled_gene_labels_ci: List[np.ndarray] = []
    _pooled_gene_labels_aor: List[np.ndarray] = []
    # Per-gene truth variance (gene → list of per-sample values across cohorts)
    _gene_truth_values: Dict[str, List[float]] = {}

    # Accumulate metrics, per-gene rho, and per-sample rho across cohorts
    all_metrics_rows: List[Dict[str, Any]] = []
    all_gene_rho_rows: List[Dict[str, Any]] = []
    all_sample_rho_rows: List[Dict[str, Any]] = []
    interval_tables: List[pd.DataFrame] = []
    settings = run_settings(args)

    # Per-cohort Proteus bundles for the CIDriverAnalysis sub-analysis
    # (matched, restricted patient sets pooled across cohorts after the loop).
    ci_driver_bundles: Dict[str, Dict[str, Any]] = {}

    for cohort in PATIENT_BENCHMARK_COHORTS:
        print(f"\n  ── Cohort: {cohort} ──")

        # Load truth
        truth_path = PROJECT_ROOT / "labels" / f"{cohort}_Log2CPMplus1.tsv"
        require_existing_path(truth_path, description=f"Benchmarking_Patient truth for {cohort}")
        truth_wide = load_truth(cohort)
        subtypes_df = load_filtered_subtypes_for_reference(
            cohort,
            truth_wide.columns,
            minimum_tfx=args.minimum_tfx,
            report_context=f"Benchmarking_Patient {cohort}",
        )
        keep_samples = list(subtypes_df.index) if args.minimum_tfx > 0.0 and subtypes_df is not None else None
        if keep_samples is not None:
            truth_wide = filter_wide_to_samples(truth_wide, keep_samples)
            if truth_wide is not None and truth_wide.shape[1] == 0:
                print(f"  [skip] No samples remain for {cohort} after minimum TFx filtering")
                continue
        print(f"  Truth: {truth_wide.shape[0]} genes × {truth_wide.shape[1]} samples")

        # Build short→prefixed map from truth column names for this cohort
        pmap = build_prefix_map(truth_wide.columns, cohort)

        # Collect model predictions for this cohort, in registry order
        model_preds: Dict[str, pd.DataFrame] = {}
        proteus_mdn: Dict[str, Dict[str, Optional[pd.DataFrame]]] = {}
        for model_name in BENCHMARK_COMPLETE_MODELS:
            if model_name in BASELINES:
                continue
            paths = method_paths(model_name, cohort)
            if not paths:
                continue
            path = paths[0]
            if not path.exists():
                warn_missing_input(f"Benchmarking_Patient {model_name} predictions for {cohort}", path)
                continue
            if METHODS[model_name].reader != "proteus":
                pred = load_method_matrix(model_name, cohort)
                if METHODS[model_name].reader == "epic":
                    pred.columns = _PANFT_EPIC_CLEANERS.get(cohort, clean_epicseq_sample_names)(pred.columns)
                apply_prefix_map(pred, pmap)
                model_preds[model_name] = filter_wide_to_samples(pred, keep_samples)
                print(f"    Loaded {model_name}: {model_preds[model_name].shape[1]} samples")
                continue
            full_data = load_holdout_predictions_proteus_full(str(path))
            for key in ("pred_wide", "ci_lo_wide", "ci_hi_wide", *MDN_PARAM_KEYS):
                table = full_data.get(key)
                if table is not None:
                    apply_prefix_map(table, pmap)
            if keep_samples is not None:
                full_data = filter_prediction_bundle_to_samples(full_data, keep_samples)
            analysis_data = full_data
            if model_name == "Proteus":
                analysis_data = prepare_proteus_analysis_bundle(full_data)
            pred = analysis_data["pred_wide"]
            mdn_tables: Dict[str, Optional[pd.DataFrame]] = {}
            for key in (
                "ci_lo_wide",
                "ci_hi_wide",
                "p0_wide",
                "pi_gamma_wide",
                "pi_normal_wide",
                "gamma_beta_wide",
                "normal_mean_wide",
                "normal_stdev_wide",
            ):
                table = full_data.get(key)
                mdn_tables[key] = table
            model_preds[model_name] = pred
            proteus_mdn[model_name] = mdn_tables
            print(f"    Loaded {model_name}: {pred.shape[1]} samples")

        if not model_preds:
            print(f"  [skip] No model predictions for {cohort}")
            continue

        # Restrict truth and every model to the single sample set common to all
        # models, so each model is scored on identical patients. Without this,
        # each model intersected with truth independently (yielding divergent n). The
        # restriction is applied to truth, predictions, and the Proteus MDN
        # tables here so all downstream metrics/ROC/CI/AOR use the same samples.
        common_samples = [
            sample
            for sample in truth_wide.columns
            if all(sample in pw.columns for pw in model_preds.values())
        ]
        if not common_samples:
            print(f"  [skip] No samples common to all models for {cohort}")
            continue
        dropped_samples = [s for s in truth_wide.columns if s not in set(common_samples)]
        if dropped_samples:
            print(
                f"  Restricting to {len(common_samples)} samples common to all "
                f"{len(model_preds)} models (dropped {len(dropped_samples)}: "
                f"{', '.join(sorted(dropped_samples))})"
            )
        truth_wide = truth_wide[common_samples]
        for _model_name in list(model_preds.keys()):
            model_preds[_model_name] = model_preds[_model_name][common_samples]
        for _model_name, _mdn_tables in proteus_mdn.items():
            proteus_mdn[_model_name] = {
                _table_key: (
                    _table[common_samples] if _table is not None else None
                )
                for _table_key, _table in _mdn_tables.items()
            }

        # Capture the matched Proteus bundle for CIDriverAnalysis. Only stored
        # when the full MDN tables required to derive AOR/CI are present.
        _ci_mdn = proteus_mdn.get("Proteus", {})
        _ci_pred = model_preds.get("Proteus")
        if (
            _ci_pred is not None
            and subtypes_df is not None
            and all(
                _ci_mdn.get(_k) is not None
                for _k in ("ci_lo_wide", "ci_hi_wide", "p0_wide", "pi_gamma_wide", "pi_normal_wide")
            )
        ):
            ci_driver_bundles[cohort] = {
                "truth_wide": truth_wide,
                "pred_wide": _ci_pred,
                "ci_lo": _ci_mdn["ci_lo_wide"],
                "ci_hi": _ci_mdn["ci_hi_wide"],
                "p0": _ci_mdn["p0_wide"],
                "pi_gamma": _ci_mdn["pi_gamma_wide"],
                "pi_normal": _ci_mdn["pi_normal_wide"],
                "tfx": pd.to_numeric(subtypes_df["tfx"], errors="coerce").reindex(common_samples),
            }

        # The uncertainty-versus-residual panels below describe Proteus alone and keep every pair it predicts;
        # the model comparisons use the pairs shared by all models.
        proteus_truth_wide = truth_wide
        proteus_pred_wide = model_preds.get("Proteus")
        truth_wide, model_preds = _shared_benchmark_universe(truth_wide, model_preds)
        _add_benchmark_baselines(truth_wide, model_preds)

        metric_rows, gene_rho_rows, sample_rho_rows, intervals = _score_patient_models(
            cohort, truth_wide, model_preds, [cohort] * truth_wide.shape[1], settings,
        )
        all_metrics_rows += metric_rows
        all_gene_rho_rows += gene_rho_rows
        all_sample_rho_rows += sample_rho_rows
        if intervals is not None:
            interval_tables.append(intervals)
        cohort_inputs[cohort] = (truth_wide, model_preds, proteus_mdn)

        # ROC on/off gene calling (per cohort)
        for view_name, view_models in benchmark_model_views().items():
            view_order = _call_view_models(view_name, view_models, model_preds)
            view_preds = {m: model_preds[m] for m in view_order}
            _run_roc_gene_calling(
                truth_wide,
                view_preds,
                {m: proteus_mdn[m] for m in view_order if m in proteus_mdn},
                ensure_dir(os.path.join(out_dir, view_name)),
                args.overwrite,
                view_order,
                cohort,
            )

        # Accumulate CI-width / |residual| pairs from Proteus for this cohort.
        # Uses the canonical "Proteus" model (full CI tables required).
        _proteus_mdn_tables = proteus_mdn.get("Proteus", {})
        _proteus_pred = proteus_pred_wide
        if (
            _proteus_pred is not None
            and _proteus_mdn_tables.get("ci_lo_wide") is not None
            and _proteus_mdn_tables.get("ci_hi_wide") is not None
        ):
            _ci_lo = _proteus_mdn_tables["ci_lo_wide"]
            _ci_hi = _proteus_mdn_tables["ci_hi_wide"]
            _common_genes = list(
                proteus_truth_wide.index
                .intersection(_proteus_pred.index)
                .intersection(_ci_lo.index)
                .intersection(_ci_hi.index)
            )
            _common_samples = [
                sample
                for sample in proteus_truth_wide.columns
                if (
                    sample in _proteus_pred.columns
                    and sample in _ci_lo.columns
                    and sample in _ci_hi.columns
                )
            ]
            if len(_common_genes) >= 10 and len(_common_samples) >= 2:
                _t = proteus_truth_wide.loc[_common_genes, _common_samples].to_numpy(dtype=np.float64)
                _p = _proteus_pred.loc[_common_genes, _common_samples].to_numpy(dtype=np.float64)
                _lo = _ci_lo.loc[_common_genes, _common_samples].to_numpy(dtype=np.float64)
                _hi = _ci_hi.loc[_common_genes, _common_samples].to_numpy(dtype=np.float64)
                _valid = (
                    np.isfinite(_t) & np.isfinite(_p) & np.isfinite(_lo) & np.isfinite(_hi)
                )
                # gene label broadcast: shape (n_genes, n_samples)
                _gene_labels_2d = np.array(
                    [[gene_name] * len(_common_samples) for gene_name in _common_genes],
                    dtype=object,
                )
                pooled_ci_width.append((_hi - _lo)[_valid])
                pooled_ci_abs_residual.append(np.abs(_t - _p)[_valid])
                _pooled_gene_labels_ci.append(_gene_labels_2d[_valid])
                # Accumulate per-gene truth values for variance calculation
                for gi, gene_name in enumerate(_common_genes):
                    gene_row = _t[gi, :]
                    finite_vals = gene_row[np.isfinite(gene_row)].tolist()
                    _gene_truth_values.setdefault(gene_name, []).extend(finite_vals)

        # Accumulate |AOR| / |residual| pairs from Proteus for this cohort.
        if (
            _proteus_pred is not None
            and _proteus_mdn_tables.get("p0_wide") is not None
            and _proteus_mdn_tables.get("pi_gamma_wide") is not None
            and _proteus_mdn_tables.get("pi_normal_wide") is not None
        ):
            _p0 = _proteus_mdn_tables["p0_wide"]
            _pi_gamma = _proteus_mdn_tables["pi_gamma_wide"]
            _pi_normal = _proteus_mdn_tables["pi_normal_wide"]
            _common_genes_aor = list(
                proteus_truth_wide.index
                .intersection(_proteus_pred.index)
                .intersection(_p0.index)
                .intersection(_pi_gamma.index)
                .intersection(_pi_normal.index)
            )
            _common_samples_aor = [
                sample
                for sample in proteus_truth_wide.columns
                if (
                    sample in _proteus_pred.columns
                    and sample in _p0.columns
                    and sample in _pi_gamma.columns
                    and sample in _pi_normal.columns
                )
            ]
            if len(_common_genes_aor) >= 10 and len(_common_samples_aor) >= 2:
                _t_aor = proteus_truth_wide.loc[_common_genes_aor, _common_samples_aor].to_numpy(dtype=np.float64)
                _p_aor = _proteus_pred.loc[_common_genes_aor, _common_samples_aor].to_numpy(dtype=np.float64)
                _aor = mdn_activity_odds_ratio_wide(
                    _p0.loc[_common_genes_aor, _common_samples_aor],
                    _pi_gamma.loc[_common_genes_aor, _common_samples_aor],
                    _pi_normal.loc[_common_genes_aor, _common_samples_aor],
                ).to_numpy(dtype=np.float64)
                _valid_aor = (
                    np.isfinite(_t_aor) & np.isfinite(_p_aor) & np.isfinite(_aor)
                )
                _gene_labels_aor_2d = np.array(
                    [[gene_name] * len(_common_samples_aor) for gene_name in _common_genes_aor],
                    dtype=object,
                )
                pooled_abs_aor.append(np.abs(_aor)[_valid_aor])
                pooled_aor_abs_residual.append(np.abs(_t_aor - _p_aor)[_valid_aor])
                _pooled_gene_labels_aor.append(_gene_labels_aor_2d[_valid_aor])

        cut_table = activity_cuts(list(model_preds))
        cuts = dict(zip(cut_table["method"], cut_table["cut"]))
        for gs_display, gs_key in _ROC_GENE_SETS.items():
            if not gene_list_available(gs_key):
                continue
            gene_list = list(dict.fromkeys(get_gene_list(gs_key)))
            common_genes = [gene_name for gene_name in gene_list if gene_name in truth_wide.index]
            if len(common_genes) < 10:
                continue

            for model_name in subset_view_models:
                if model_name not in model_preds or model_name not in proteus_mdn:
                    continue
                activity_block = model_activity_odds_ratio_block(
                    truth_wide,
                    model_preds[model_name],
                    proteus_mdn[model_name],
                    common_genes,
                )
                if activity_block is None:
                    continue
                flattened = flatten_activity_odds_ratio_pairs(
                    activity_block[0],
                    activity_block[1],
                    threshold=ONOFF_THRESHOLD,
                )
                if flattened is None:
                    continue
                pair_store = pooled_threshold_pairs.setdefault(
                    model_name,
                    {"truth_flat": [], "activity_odds_ratio_flat": []},
                )
                pair_store["truth_flat"].append(flattened["truth_flat"])
                pair_store["activity_odds_ratio_flat"].append(flattened["activity_odds_ratio_flat"])

        for key, rows in _view_confusion_rows(truth_wide, model_preds, proteus_mdn, cohort, cuts).items():
            confusion_rows.setdefault(key, []).extend(rows)

    metrics_table = pd.DataFrame(all_metrics_rows)
    gene_rho_table = pd.DataFrame(all_gene_rho_rows)
    sample_rho_table = pd.DataFrame(all_sample_rho_rows)

    if metrics_table.empty:
        print("  [skip] No metrics computed")
        return
    if interval_tables:
        metrics_table = metrics_table.merge(pd.concat(interval_tables, ignore_index=True), on=["cohort", "model"], how="left")

    # ── CI-width / |AOR| vs |residual| scatter plots ──────────────────────
    if (pooled_ci_width and _pooled_gene_labels_ci) or (pooled_abs_aor and _pooled_gene_labels_aor):

        # Per-gene variance from pooled truth values (used for top-10% filter)
        _gene_variance: Dict[str, float] = {}
        for gene_name, vals in _gene_truth_values.items():
            arr = np.asarray(vals, dtype=np.float64)
            finite = arr[np.isfinite(arr)]
            if len(finite) >= 3:
                _gene_variance[gene_name] = float(np.var(finite, ddof=1))

        # Top 10% most variable genes by truth variance
        if _gene_variance:
            _var_series = pd.Series(_gene_variance)
            _top10_threshold = float(_var_series.quantile(0.90))
            _top10_genes: set = set(_var_series[_var_series >= _top10_threshold].index.tolist())
        else:
            _top10_genes = set()

        def _scatter_subset_masks(all_gene_labels: np.ndarray) -> Dict[str, Optional[np.ndarray]]:
            masks: Dict[str, Optional[np.ndarray]] = {"WholeGenome": None}
            for _gs_display, _gs_key in _ROC_GENE_SETS.items():
                if gene_list_available(_gs_key):
                    _gs_genes = set(dict.fromkeys(get_gene_list(_gs_key)))
                    masks[_gs_display] = np.isin(all_gene_labels, list(_gs_genes))
            if _top10_genes:
                masks["Top10PctMostVariable"] = np.isin(all_gene_labels, list(_top10_genes))
            return masks

        if pooled_ci_width and _pooled_gene_labels_ci:
            _all_ci_width = np.concatenate(pooled_ci_width)
            _all_ci_abs_residual = np.concatenate(pooled_ci_abs_residual)
            _all_ci_gene_labels = np.concatenate(_pooled_gene_labels_ci).astype(str)
            _ci_scatter_subsets = _scatter_subset_masks(_all_ci_gene_labels)

            for _subset_label, _mask in _ci_scatter_subsets.items():
                if _mask is not None:
                    _xv = _all_ci_width[_mask]
                    _yv = _all_ci_abs_residual[_mask]
                else:
                    _xv = _all_ci_width
                    _yv = _all_ci_abs_residual
                if len(_xv) < 100:
                    print(f"  [skip] CI-width scatter {_subset_label}: too few points ({len(_xv)})")
                    continue
                _scatter_stem = os.path.join(
                    out_dir, f"CIWidth_vs_AbsResidual_{_subset_label}"
                )
                maybe(
                    ci_width_vs_absolute_residual_scatter,
                    args.overwrite,
                    _xv,
                    _yv,
                    _scatter_stem,
                    title=f"CI Width vs |Residual| — {_subset_label.replace('PctMostVariable', '% Most Variable')}  (CRPC-WCDT + BLCA-RA, Proteus)",
                    x_label="90% CI width",
                    fit_label="Linear fit",
                    x_max=8.0,
                    y_max=8.0,
                )
                print(f"  CIWidth scatter {_subset_label}: {len(_xv):,} pairs")

        if pooled_abs_aor and _pooled_gene_labels_aor:
            _all_abs_aor = np.concatenate(pooled_abs_aor)
            _all_aor_abs_residual = np.concatenate(pooled_aor_abs_residual)
            _all_aor_gene_labels = np.concatenate(_pooled_gene_labels_aor).astype(str)
            _aor_scatter_subsets = _scatter_subset_masks(_all_aor_gene_labels)

            for _subset_label, _mask in _aor_scatter_subsets.items():
                if _mask is not None:
                    _xv = _all_abs_aor[_mask]
                    _yv = _all_aor_abs_residual[_mask]
                else:
                    _xv = _all_abs_aor
                    _yv = _all_aor_abs_residual
                if len(_xv) < 100:
                    print(f"  [skip] AbsAOR scatter {_subset_label}: too few points ({len(_xv)})")
                    continue
                _scatter_stem = os.path.join(
                    out_dir, f"AbsAOR_vs_AbsResidual_{_subset_label}"
                )
                maybe(
                    ci_width_vs_absolute_residual_scatter,
                    args.overwrite,
                    _xv,
                    _yv,
                    _scatter_stem,
                    title=f"|AOR| vs |Residual| — {_subset_label.replace('PctMostVariable', '% Most Variable')}  (CRPC-WCDT + BLCA-RA, Proteus)",
                    x_label="|Activity odds ratio|",
                    fit_label="Linear fit",
                    x_max=10.0,
                    y_max=8.0,
                )
                print(f"  AbsAOR scatter {_subset_label}: {len(_xv):,} pairs")

    subset_model_order = [model_name for model_name in subset_view_models if model_name in pooled_threshold_pairs]
    if subset_model_order:
        write_pooled_benchmark_threshold_artifacts(
            pooled_threshold_pairs,
            ensure_dir(os.path.join(out_dir, "SUBSET")),
            args.overwrite,
            subset_model_order,
        )

    for (view_name, gs_display), rows in confusion_rows.items():
        view_out = ensure_dir(os.path.join(out_dir, view_name))
        conf_df = pd.DataFrame(rows)
        if conf_df.empty:
            continue
        stem = f"OnOffConfusion_AORAbs{aor_bound():g}_{gs_display}_by_cohort"
        conf_df.to_csv(os.path.join(view_out, f"{stem}.tsv"), sep="\t", index=False)
        present_models = set(conf_df["model"].astype(str))
        maybe(
            benchmark_patient_onoff_confusion_plot,
            args.overwrite,
            conf_df,
            os.path.join(view_out, stem),
            title=f"On/Off Confusion - {gs_display} (abs(AOR) < {aor_bound():g}), by cohort",
            model_order=[model for model in ("Proteus (uncertainty-informed)", *benchmark_model_views()[view_name]) if model in present_models],
            cohort_order=list(PATIENT_BENCHMARK_COHORTS),
        )

    # Save summary TSV
    metrics_table.to_csv(
        os.path.join(out_dir, "summary_benchmarking_all.tsv"), sep="\t", index=False,
    )
    print(f"\n  Summary: {len(metrics_table)} rows")
    print(metrics_table.to_string(index=False))

    for view_name, view_models in benchmark_model_views().items():
        _write_patient_benchmark_view(
            metrics_table,
            gene_rho_table,
            sample_rho_table,
            out_dir,
            view_name,
            list(PATIENT_BENCHMARK_COHORTS),
            [m for m in view_models if m in set(metrics_table["model"])],
            args.overwrite,
        )

    # CIDriverAnalysis: pooled, matched-patient drivers of confidence vs error.
    if ci_driver_bundles:
        try:
            run_ci_driver_analysis(
                ci_driver_bundles,
                ensure_dir(os.path.join(out_dir, "CIDriverAnalysis")),
                overwrite=args.overwrite,
            )
        except FileNotFoundError as error:
            # The driver analysis reads the compiled TDS training stores, which may live on another filesystem.
            warn_missing_input(f"CIDriverAnalysis inputs ({error})", Path(os.environ.get("PROTEUS_ZARR_DIR", "compiled Zarr stores")))

    print("\n  Done")


def run_benchmarking(args: argparse.Namespace) -> None:
    """Benchmarking_Synthetic: the PHS TFx/depth grid, then the paired differences to Proteus written into COMPLETE."""
    print("\n" + "=" * 70)
    print("  ANALYSIS GROUP: Benchmarking_Synthetic")
    print("=" * 70)

    if not should_skip_section("Benchmarking_Synthetic", args):
        _run_synthetic_benchmark(args)
    run_section(
        "Benchmarking_Synthetic/COMPLETE", run_synthetic_estimates, lambda: benchmark_inputs("Synthetic_Estimates"), run_settings(args),
    )


def _run_synthetic_benchmark(args: argparse.Namespace) -> None:
    """Metrics per (TFx, depth, model) cell of the PHS grid and their depth-specific line plots.

    Every registered method with PHS predictions is scored on the
    gene-sample pairs finite for the truth and all of them, beside the
    training-mean baseline.
    """
    out_dir = section_results_dir("Benchmarking_Synthetic")
    write_run_manifest("Benchmarking_Synthetic", out_dir, args)
    n_workers = args.n_workers

    # ── Load model predictions and build truth ──────────────────────────
    model_preds: Dict[str, pd.DataFrame] = {}  # model_name -> wide (genes × samples)
    sample_axes: Dict[str, pd.Index] = {}
    manifest_inputs: List[Dict[str, Any]] = []

    for model_name in BENCHMARK_COMPLETE_MODELS:
        if model_name in BASELINES:
            continue
        paths = method_paths(model_name, "PHS")
        if not paths:
            continue
        path = paths[0]
        if not path.exists():
            warn_missing_input(f"Benchmarking_Synthetic {model_name} predictions", path)
            continue
        pred_wide = load_method_matrix(model_name, "PHS")
        model_preds[model_name] = pred_wide
        manifest_inputs.append({
            "model": model_name,
            "source_type": METHODS[model_name].reader,
            "genes": int(pred_wide.shape[0]),
            "samples": int(pred_wide.shape[1]),
            "sample_names": [str(sample_name) for sample_name in pred_wide.columns],
            **file_manifest_entry(path),
        })
        print(f"  Loaded {model_name}: {pred_wide.shape[0]} genes × {pred_wide.shape[1]} samples [{path}]")
    if "Proteus" not in model_preds:
        raise FileNotFoundError(f"Benchmarking_Synthetic needs the Proteus PHS predictions: {method_path('Proteus', 'PHS')}")

    # Methods name the PHS libraries with or without the ``_merge`` suffix; all take the Proteus spelling.
    proteus_names = {
        canonical_sample_id(str(sample_name)): str(sample_name)
        for sample_name in read_long_matrices(method_path("Proteus", "PHS"), ["prediction_mean"])["prediction_mean"].columns
    }
    for model_name, pred_wide in model_preds.items():
        apply_prefix_map(pred_wide, proteus_names)
        sample_axes[model_name] = pred_wide.columns

    reference_model, all_samples, ignored_samples_by_model = _validate_synthetic_sample_axes(sample_axes)
    for model_name, ignored_samples in ignored_samples_by_model.items():
        if not ignored_samples:
            continue
        print(
            f"  {model_name}: ignoring {len(ignored_samples)} out-of-grid PHS samples "
            f"before synthetic benchmarking alignment"
        )
    for manifest_entry in manifest_inputs:
        manifest_entry["ignored_out_of_grid_samples"] = ignored_samples_by_model.get(
            str(manifest_entry.get("model")),
            [],
        )
    for model_name, pred_wide in list(model_preds.items()):
        model_preds[model_name] = pred_wide.loc[:, all_samples].copy()

    # Build truth from PDX expression labels
    truth_wide = load_pdx_truth_for_phs(all_samples)
    print(f"  Truth: {truth_wide.shape[0]} genes × {truth_wide.shape[1]} samples")

    # Pre-compute gene variance from the 10 unique PDX profiles only
    # (PHS samples are admixtures of the same 10 PDXs at various TFx/depth,
    # so variance from 181 duplicated columns would be misleading).
    unique_pdx_names = set()
    pdx_col_map: Dict[str, str] = {}  # pdx_name -> first PHS sample w/ that PDX
    for s in all_samples:
        info = parse_phs_sample(s)
        pdx_name = info["pdx"]
        if pdx_name not in unique_pdx_names:
            unique_pdx_names.add(pdx_name)
            pdx_col_map[pdx_name] = s
    unique_truth = truth_wide[list(pdx_col_map.values())]
    unique_truth.columns = list(pdx_col_map.keys())
    var_map = compute_gene_variance(unique_truth)
    print(f"  Variance map: {len(var_map)} genes from {len(unique_pdx_names)} unique PDX profiles")

    truth_wide, model_preds = _shared_benchmark_universe(truth_wide, model_preds)
    _add_benchmark_baselines(truth_wide, model_preds)

    truth_sources = [
        PROJECT_ROOT / "labels" / "PC-PDX_Log2CPMplus1.tsv",
        PROJECT_ROOT / "labels" / "SCLC-PDX_Log2CPMplus1.tsv",
    ]
    write_run_manifest(
        "Benchmarking_Synthetic",
        out_dir,
        args,
        extra={
            "reference_model": reference_model,
            "reference_sample_count": len(all_samples),
            "reference_samples": all_samples,
            "ignored_out_of_grid_samples_by_model": ignored_samples_by_model,
            "excluded_depths": sorted(_BENCH_EXCLUDED_DEPTHS),
            "input_files": manifest_inputs + [
                {
                    "model": "truth_PC-PDX",
                    "source_type": "truth",
                    **file_manifest_entry(truth_sources[0]),
                },
                {
                    "model": "truth_SCLC-PDX",
                    "source_type": "truth",
                    **file_manifest_entry(truth_sources[1]),
                },
            ],
        },
    )

    # ── Parse sample metadata and build grid ────────────────────────────
    sample_meta = []
    for s in all_samples:
        info = parse_phs_sample(s)
        sample_meta.append({
            "sample": s,
            "pdx": info["pdx"],
            "depth": info["coverage"],
            "tfx": info["tfx"],
        })
    meta_df = pd.DataFrame(sample_meta)

    # Filter to analysis grid (exclude 1x, 30x, 50x)
    meta_df = meta_df[~meta_df["depth"].isin(_BENCH_EXCLUDED_DEPTHS)]
    grid_samples = set(meta_df["sample"])
    print(f"  Grid samples (after depth filter): {len(grid_samples)}")

    # ── Compute metrics per (TFx, depth, model) ────────────────────────
    model_order = [m for m in BENCHMARK_COMPLETE_MODELS if m in model_preds]

    metrics_rows = []     # one row per (tfx, depth, model) with scalar metrics
    gene_rho_rows = []    # one row per (tfx, depth, model, gene) with gene rho
    sample_rho_rows = []  # one row per (tfx, depth, model, sample) with sample rho

    # Build work items for parallel dispatch
    work_items: List[Dict[str, Any]] = []
    for tfx in _BENCH_TFX_ORDER:
        for depth in _BENCH_DEPTH_ORDER:
            cell_samples = sorted(
                meta_df[(meta_df["tfx"] == tfx) & (meta_df["depth"] == depth)]["sample"]
            )
            if not cell_samples:
                continue

            # Subset truth to these samples
            tw = truth_wide[[s for s in cell_samples if s in truth_wide.columns]]
            if tw.shape[1] < 1:
                continue

            for model_name in model_order:
                pw_full = model_preds.get(model_name)
                if pw_full is None:
                    continue
                pw = pw_full[[s for s in cell_samples if s in pw_full.columns]]
                if pw.shape[1] < 1:
                    continue
                work_items.append({
                    "tw": tw, "pw": pw, "var_map": var_map,
                    "tfx": tfx, "depth": depth, "model": model_name,
                })

    # Parallel computation across all (TFx, depth, model) combos
    pool_workers = min(n_workers, len(work_items)) if n_workers > 1 else 1
    print(f"  Computing {len(work_items)} combos across {pool_workers} workers ...")

    # Results keep the order of the grid, not the order in which workers finish, so the tables are reproducible.
    results_list: List[Dict[str, Any]] = [{} for _ in work_items]
    if pool_workers > 1 and len(work_items) > 1:
        with ProcessPoolExecutor(max_workers=pool_workers) as pool:
            futures = {pool.submit(_bench_worker, item): i
                       for i, item in enumerate(work_items)}
            for done, fut in enumerate(as_completed(futures), start=1):
                results_list[futures[fut]] = fut.result()
                if done % 20 == 0 or done == len(work_items):
                    print(f"    [{done}/{len(work_items)}] computed")
    else:
        for index, item in enumerate(work_items):
            results_list[index] = _bench_worker(item)

    # Unpack results
    for r in results_list:
        m = r["m"]
        metrics_rows.append({
            "tfx": r["tfx"], "depth": r["depth"], "model": r["model"],
            "sample_rho_mean": float(np.nanmean(m["sample_rho"])) if len(m["sample_rho"]) else np.nan,
            "mean_gene_rho": m["mean_gene_rho"],
            "median_gene_rho": m["median_gene_rho"],
            "gvw_rho": m["gvw_rho"],
            "rmse": m["rmse"],
            "mean_top10pct_gene_rho": m["mean_top10pct_gene_rho"],
            "n_genes_rho_ge070": m["n_genes_rho_ge070"],
        })

        # Per-gene Spearman rho for histogram grids
        gene_names = m.get("gene_rho_genes", np.array([], dtype=object))
        for gi, rho_val in enumerate(m["gene_rho_array"]):
            gene_rho_rows.append({
                "tfx": r["tfx"], "depth": r["depth"], "model": r["model"],
                "gene": gene_names[gi] if gi < len(gene_names) else "",
                "spearman_rho": rho_val,
            })

        # Per-sample Spearman rho for boxplot grids
        for rho_val in m["sample_rho"]:
            sample_rho_rows.append({
                "tfx": r["tfx"], "depth": r["depth"], "model": r["model"],
                "spearman_rho": rho_val,
            })

    metrics_table = pd.DataFrame(metrics_rows)
    gene_rho_table = pd.DataFrame(gene_rho_rows)
    sample_rho_table = pd.DataFrame(sample_rho_rows)

    if metrics_table.empty:
        print("  [skip] No metrics computed — no grid cells had data")
        return

    # Intervals: xenograft lines are redrawn within each cell; the gene weights stay those of the point estimates.
    settings = run_settings(args)
    cell_weights = np.array([var_map.get(gene, 0.0) for gene in truth_wide.index], dtype=np.float64)
    interval_tables: List[pd.DataFrame] = []
    cells = list(dict.fromkeys((item["tfx"], item["depth"]) for item in work_items))
    print(f"  Line-resampled intervals for {len(cells)} cells ({settings.n_draws} draws) ...")
    for tfx, depth in cells:
        cell_items = [item for item in work_items if (item["tfx"], item["depth"]) == (tfx, depth)]
        cell_truth = cell_items[0]["tw"]
        if cell_truth.shape[1] < est.MIN_CORRELATION_N:
            continue
        conditions = condition_table(list(cell_truth.columns))
        interval_tables.append(panel_metric_intervals(
            cell_truth, {item["model"]: item["pw"] for item in cell_items},
            conditions["unit"].tolist(), conditions["stratum"].tolist(), settings, weights=cell_weights,
        ).assign(tfx=tfx, depth=depth))
    if interval_tables:
        metrics_table = metrics_table.merge(pd.concat(interval_tables, ignore_index=True), on=["tfx", "depth", "model"], how="left")

    # Save summary TSV
    metrics_table.to_csv(
        os.path.join(out_dir, "summary_benchmarking_all.tsv"), sep="\t", index=False,
    )
    print(f"  Summary: {len(metrics_table)} rows")

    # ── Plots ──────────────────────────────────────────────────────────
    print("  Generating benchmark plots ...")
    for view_name, view_models in benchmark_model_views().items():
        _write_synthetic_benchmark_view(
            metrics_table,
            gene_rho_table,
            sample_rho_table,
            out_dir,
            view_name,
            [m for m in view_models if m in set(metrics_table["model"])],
            args.overwrite,
            var_map,
        )

    print("  Done")
