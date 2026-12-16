"""Examples, Calibration, Validation_PDX and Validation_Patient groups."""

from __future__ import annotations

import argparse
import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from analysis.analysis_utils import (
    cohort_summary_table,
    compute_gene_variance,
    ensure_dir,
    gene_level_metrics,
    gene_list_available,
    GENE_SET_BREAKS,
    get_gene_list,
    load_holdout_predictions_proteus_full,
    load_subtypes,
    load_truth,
    mdn_activity_odds_ratio_wide,
    MDN_DRAW_SEED,
    mdn_monte_carlo_sample,
    mdn_on_probability_wide,
    print_summary_table,
    PROJECT_ROOT,
    sample_level_metrics,
    STANDARD_GENE_SETS,
    variance_group_metrics,
)
from analysis.cup_analysis import input_paths as cup_input_paths, run_cup_analysis
from analysis.estimands import aor_bound
from analysis.enrichment_utils import (
    aggregate_ssgsea_score_matrices as _aggregate_ssgsea_score_matrices,
    compute_retained_ssgsea_score_matrix,
    compute_ssgsea_score_matrix as _compute_ssgsea_score_matrix,
)
from analysis.examples import run_examples as run_examples_workflow
from analysis.pipeline_config import (
    VALIDATION_CUP_PATH,
    VALIDATION_PATIENT_CV_COHORTS,
    VALIDATION_PATIENT_HOLDOUT_COHORTS,
    VALIDATION_PATIENT_HOLDOUT_PATHS,
    VALIDATION_PDX_COHORTS,
)
from analysis.reliability import _compute_gene_pearson_r, compute_gene_features, ReliabilityModel, retention_curve
from analysis.plot_utils import (
    active_confidence_threshold_plot,
    batch_gene_scatters,
    batch_sample_scatters,
    double_heatmap,
    inactive_confidence_threshold_plot,
    metric_distribution,
    metric_distribution_by_variance,
    plot_reliability_scatter,
    plot_reliability_weights,
    plot_retention_curve,
    roc_gene_calling,
)
from analysis.activity_calls import compute_patient_cv_activity_thresholds
from analysis.common import (
    apply_prefix_map,
    attach_median_point_summary,
    build_prefix_map,
    build_tds_truth,
    compute_score_roc_curve,
    crpc_ra_display_subtypes,
    DEFAULT_GOI_PC,
    DOWNSTREAM_ACTIVE_DIM_THRESHOLD,
    filter_prediction_bundle_to_samples,
    filter_wide_to_samples,
    gene_level_ci_inputs,
    load_filtered_subtypes_for_reference,
    load_main_tds_cv_full,
    load_validation_pdx_holdout_data,
    maybe,
    MDN_PARAM_KEYS,
    prepare_proteus_analysis_bundle,
    require_existing_path,
    require_relative_input_path,
    aor_ambiguity_band,
    save_prediction_mean_wide_tsv,
    save_summary_tsv,
    run_section,
    run_settings,
    section_results_dir,
    should_skip_section,
    TDS_CV_COHORT_CONFIG,
    VALIDATION_GOI_BLCA,
    VALIDATION_GOI_CRPC,
    VALIDATION_GOI_SCLC,
    write_run_manifest,
    zscore_series,
    warn_missing_input,
)
from analysis.crpc_ra import (
    build_mc_draws_from_mdn_tables,
    compute_crpc_ra_shortlist_score_bundle,
    crosscohort_score_scatter,
    run_crpc_ra_pluvicto_vs_untreated_analysis,
    run_crpc_ra_pure_phenotype_heatmap,
    run_crpc_ra_shortlist_score_scatters,
)
from analysis.differential_expression import load_shortlist_sets
from analysis.gene_architecture import gene_architecture_inputs, run_gene_architecture
from analysis.leave_cohort_out import leave_cohort_out_inputs, run_leave_cohort_out
from analysis.specimen_effects import run_specimen_effects, specimen_effects_inputs
from analysis.ihc import IHC_FILES, run_ihc_analysis
from analysis.interval_coverage import interval_coverage_inputs, run_interval_coverage
from analysis.metastasis_composition import run_crpc_ra_metastasis_composition_analysis
from analysis.oof_diagnostics import write_oof_validation_diagnostics
from analysis.pam50 import run_pam50_analysis

__all__ = ['run_calibration', 'run_examples', 'run_validation_patient', 'run_validation_pdx']


def run_examples(args: argparse.Namespace) -> None:
    """Generate the consolidated Examples outputs.

    Uses the full TDS truth pool for the RNA-seq mixture fit and the
    existing PC-PDX study subset for the naive-example plots.
    """
    print("\n" + "=" * 70)
    print("  ANALYSIS GROUP: Examples")
    print("=" * 70)

    if should_skip_section("Examples", args):
        return

    out_dir = section_results_dir("Examples")
    write_run_manifest("Examples", out_dir, args)
    tds_truth = build_tds_truth(args.minimum_tfx)
    if tds_truth.empty:
        raise ValueError("TDS truth pool is empty; cannot build Examples outputs")
    cv_bundle = load_main_tds_cv_full(args.minimum_tfx)
    cv_full = cv_bundle["cv_full"] if cv_bundle is not None else None
    run_examples_workflow(out_dir, tds_truth, args.overwrite, cv_full)
    print("\n  Done")


def _run_reliability_evaluation(
    ho_data: Dict[str, Any],
    dev_truth_wide: pd.DataFrame,
    truth_pool_wide: pd.DataFrame,
    reliability_model: ReliabilityModel,
    cohort_name: str,
    out_dir: str,
    *,
    overwrite: bool = False,
) -> None:
    """Evaluate the gene-level reliability model on holdout data.

    Computes gene-level features from HO predictions (using all available
    MDN columns), uses the pre-trained ridge model to predict per-gene
    reliability r̂, and compares against true per-gene Pearson r on HO
    samples.

    Parameters
    ----------
    ho_data : dict from load_holdout_predictions_proteus_full (subset to
        holdout samples).  Keys: pred_wide, ci_lo_wide, ci_hi_wide,
        p0_wide, pi_gamma_wide, pi_normal_wide, gamma_beta_wide,
        normal_stdev_wide.
    dev_truth_wide : Development truth pool used for static gene features.
    truth_pool_wide : Truth pool that includes the evaluated holdout samples.
    reliability_model : Pre-trained reliability model (fitted on OOF data).
    cohort_name : Label for the cohort.
    out_dir : Output directory for this cohort.
    overwrite : Whether to overwrite existing plot files.
    """
    rel_out = ensure_dir(os.path.join(out_dir, "reliability"))

    ho_pred = ho_data["pred_wide"]
    ho_ci_lo = ho_data.get("ci_lo_wide")
    ho_ci_hi = ho_data.get("ci_hi_wide")

    if ho_ci_lo is None or ho_ci_hi is None:
        print(f"    [skip] No CIs for reliability evaluation on {cohort_name} HO")
        return

    ho_truth = truth_pool_wide.reindex(index=ho_pred.index, columns=ho_pred.columns)
    common = ho_truth.columns.intersection(ho_pred.columns)
    if len(common) < 2:
        return

    pw = ho_pred[common]
    tw = ho_truth[common]
    lo = ho_ci_lo.reindex_like(pw)
    hi = ho_ci_hi.reindex_like(pw)

    # Build kwargs for compute_gene_features with all available MDN columns
    feat_kwargs: Dict[str, Any] = {}
    for mk in ("p0_wide", "pi_gamma_wide", "pi_normal_wide",
                "gamma_beta_wide", "normal_stdev_wide"):
        v = ho_data.get(mk)
        if v is not None:
            feat_kwargs[mk] = v.reindex_like(pw)

    ho_features = compute_gene_features(
        pw, lo, hi, dev_truth_wide, **feat_kwargs,
    )
    ho_gene_r = _compute_gene_pearson_r(tw, pw)
    print(f"    HO features: {ho_features.shape[0]} genes × {ho_features.shape[1]} features")
    print(f"    HO gene r: {ho_gene_r.notna().sum()} genes with valid Pearson r")

    # Predict reliability and evaluate
    predicted_r = reliability_model.predict(ho_features)
    eval_result = reliability_model.evaluate(predicted_r, ho_gene_r)
    print(f"    Reliability evaluation ({cohort_name} HO):")
    print(f"      Spearman ρ = {eval_result['spearman_rho']:.4f}")
    print(f"      RMSE(z)    = {eval_result['rmse_z']:.4f}")

    # Scatter: predicted r̂ vs true r
    maybe(plot_reliability_scatter, overwrite,
           predicted_r, ho_gene_r,
           os.path.join(rel_out, "reliability_scatter"),
           title=f"Reliability — {cohort_name} HO")

    # Retention curve: gene retention by predicted reliability
    ret = retention_curve(predicted_r, ho_gene_r)
    baseline_mean_r = float(ho_gene_r.dropna().mean()) if ho_gene_r.notna().any() else None
    maybe(plot_retention_curve, overwrite,
           ret,
           os.path.join(rel_out, "retention_curve"),
           baseline_mean_r=baseline_mean_r,
           title=f"Retention Curve — {cohort_name} HO")

    # Save gene reliability scores
    rel_path = os.path.join(rel_out, "gene_reliability_scores.tsv")
    rel_df = pd.DataFrame({
        "predicted_r": predicted_r,
        "true_r": ho_gene_r,
    })
    rel_df.index.name = "gene"
    rel_df = rel_df.sort_values("predicted_r", ascending=False)
    rel_df.to_csv(rel_path, sep="\t")
    print(f"    Gene reliability scores saved ({len(rel_df)} rows)")


def _run_cv_suite(
    pred_wide: pd.DataFrame,
    truth_wide: pd.DataFrame,
    label: str,
    out_dir: str,
    *,
    ci_lo: Optional[pd.DataFrame] = None,
    ci_hi: Optional[pd.DataFrame] = None,
    activity_odds_ratio_wide: Optional[pd.DataFrame] = None,
    lower_threshold: Optional[float] = None,
    upper_threshold: Optional[float] = None,
    active_confidence_wide: Optional[pd.DataFrame] = None,
    active_threshold: Optional[float] = None,
    goi: Optional[Dict[str, List[str]]] = None,
    subtypes_df: Optional[pd.DataFrame] = None,
    heatmap_gene_sets: Optional[List[str]] = None,
    gene_scatter_sets: Optional[List[str]] = None,
    var_map: Optional[Dict[str, float]] = None,
    gene_met: Optional[pd.DataFrame] = None,
    sample_met: Optional[pd.DataFrame] = None,
    n_workers: int = 1,
    overwrite: bool = False,
    scatter_ci: bool = False,
    dim_ambiguous: bool = False,
    sample_scatter_axis_max: Optional[float] = None,
) -> None:
    """Full plot/output suite for one cohort's combined CV+HO results.

    Parameters
    ----------
    goi : dict mapping subtype → gene list for sample scatter highlights.
    subtypes_df : DataFrame(index=sample, columns=[subtype, tfx, status, ...]).
        If ``status`` column is present, holdout samples get hollow markers.
    heatmap_gene_sets : which gene set names to make double-heatmaps for.
    gene_scatter_sets : gene set names to generate batch gene scatters for.
    var_map : pre-computed gene variance from full study cohort.
    """
    t0 = time.time()
    print(f"\n── {label} (plots + outputs) ──")

    if heatmap_gene_sets is None:
        heatmap_gene_sets = ["PC-Phenotyping", "PAM50", "Targets_CRPC"]
    if goi is None:
        goi = DEFAULT_GOI_PC
    if var_map is None:
        var_map = compute_gene_variance(truth_wide)
    tfx_dict = None
    if subtypes_df is not None and "tfx" in subtypes_df.columns:
        tfx_dict = subtypes_df["tfx"].to_dict()
    display_subtypes_df = crpc_ra_display_subtypes(subtypes_df) if "CRPC-RA" in label else subtypes_df

    # Gene- and sample-level metrics (reuse from cohort_summary_table if provided)
    if gene_met is None:
        gene_met = gene_level_metrics(truth_wide, pred_wide, n_workers=n_workers)
    if sample_met is None:
        sample_met = sample_level_metrics(truth_wide, pred_wide, n_workers=n_workers)

    # Save metric TSVs
    gene_met.to_csv(os.path.join(out_dir, "gene_metrics.tsv"), sep="\t")
    sample_met.to_csv(os.path.join(out_dir, "sample_metrics.tsv"), sep="\t")

    # Variance group summary
    vg = variance_group_metrics(truth_wide, pred_wide, var_map, gene_met=gene_met)
    vg.to_csv(os.path.join(out_dir, "variance_group_metrics.tsv"), sep="\t", index=False)
    print(f"  Variance groups:\n{vg.to_string(index=False)}")

    # ── Gene metric distributions (square, dashed zero line) ──
    maybe(metric_distribution, overwrite, gene_met["pearson_r"], "pearson_r",
           os.path.join(out_dir, "gene_pearson_r_dist"), xlim=(-1, 1), square=True)

    maybe(metric_distribution, overwrite, gene_met["spearman_rho"], "spearman_rho",
           os.path.join(out_dir, "gene_spearman_rho_dist"), xlim=(-1, 1), square=True)

    maybe(metric_distribution, overwrite, gene_met["rmse"], "gene_rmse",
           os.path.join(out_dir, "gene_rmse_dist"), square=True)

    # Variance-colored metric distributions
    maybe(metric_distribution_by_variance, overwrite, gene_met, var_map, "pearson_r",
           os.path.join(out_dir, "gene_pearson_r_dist_by_variance"), xlim=(-1, 1),
           title=f"{label} — Pearson r by Variance Group", square=True)

    maybe(metric_distribution_by_variance, overwrite, gene_met, var_map, "spearman_rho",
           os.path.join(out_dir, "gene_spearman_rho_dist_by_variance"), xlim=(-1, 1),
           title=f"{label} — Spearman ρ by Variance Group", square=True)

    maybe(metric_distribution_by_variance, overwrite, gene_met, var_map, "rmse",
           os.path.join(out_dir, "gene_rmse_dist_by_variance"),
           title=f"{label} — RMSE by Variance Group", square=True)

    # Double heatmap for key gene sets (with breaks and subtypes)
    for gs_name in heatmap_gene_sets:
        resolved = STANDARD_GENE_SETS.get(gs_name, gs_name)
        if not gene_list_available(resolved):
            continue
        genes = get_gene_list(resolved)
        breaks = GENE_SET_BREAKS.get(gs_name)
        truth_sort_genes = None
        if gs_name == "PC-Phenotyping" and breaks:
            truth_sort_genes = genes[:breaks[-1]]
        maybe(double_heatmap, overwrite, truth_wide, pred_wide, genes,
               os.path.join(out_dir, f"double_heatmap_{gs_name}"),
               subtypes=subtypes_df, breaks=breaks, truth_sort_genes=truth_sort_genes)

    # Per-gene target scatters for GOI sets (tumor only)
    if gene_scatter_sets:
        for gs_name in gene_scatter_sets:
            resolved = STANDARD_GENE_SETS.get(gs_name, gs_name)
            if not gene_list_available(resolved):
                continue
            genes = get_gene_list(resolved)
            gs_dir = ensure_dir(os.path.join(out_dir, f"gene_tumor_scatters_{gs_name}"))
            _ci_lo_gs, _ci_hi_gs = gene_level_ci_inputs(
                ci_lo,
                ci_hi,
                scatter_ci=scatter_ci,
                dim_ambiguous=dim_ambiguous,
            )
            batch_gene_scatters(
                truth_wide, pred_wide, genes, gs_dir,
                subtypes_df=subtypes_df,
                tfx_dict=tfx_dict,
                ci_lo_wide=_ci_lo_gs, ci_hi_wide=_ci_hi_gs,
                activity_odds_ratio_wide=activity_odds_ratio_wide,
                lower_threshold=lower_threshold,
                upper_threshold=upper_threshold,
                active_confidence_wide=active_confidence_wide,
                active_threshold=active_threshold,
                dim_threshold_genes=dim_ambiguous,
                n_workers=n_workers,
            )

    # Per-sample scatters (parallelised) — exclude PHT admix samples
    sample_dir = ensure_dir(os.path.join(out_dir, "sample_scatters"))
    non_pht_samples = [s for s in truth_wide.columns if not str(s).startswith("PHT")]
    tw_no_pht = truth_wide[non_pht_samples]
    pw_no_pht = pred_wide[[s for s in non_pht_samples if s in pred_wide.columns]]
    batch_sample_scatters(
        tw_no_pht, pw_no_pht, sample_dir,
        goi=goi, subtypes_df=subtypes_df, n_workers=n_workers,
        axis_max=sample_scatter_axis_max,
    )

    elapsed = time.time() - t0
    print(f"  Done ({elapsed:.1f}s)")


# ---------------------------------------------------------------------------
# Analysis group: Patient_Validation (Holdout — Patient Biopsies)
# ---------------------------------------------------------------------------


def _run_holdout_suite(
    pred_wide: pd.DataFrame,
    truth_wide: pd.DataFrame,
    label: str,
    out_dir: str,
    *,
    ci_lo: Optional[pd.DataFrame] = None,
    ci_hi: Optional[pd.DataFrame] = None,
    subtypes_df: Optional[pd.DataFrame] = None,
    heatmap_gene_sets: Optional[List[str]] = None,
    goi: Optional[Dict[str, List[str]]] = None,
    n_workers: int = 1,
    overwrite: bool = False,
    summaries: Optional[List[Dict]] = None,
    scatter_ci: bool = False,
) -> Dict[str, Any]:
    """Full analysis suite for holdout predictions against truth."""
    t0 = time.time()
    print(f"\n── {label} ──")

    # Align
    common_genes = truth_wide.index.intersection(pred_wide.index)
    common_samples = truth_wide.columns.intersection(pred_wide.columns)
    print(f"  Common: {len(common_genes)} genes × {len(common_samples)} samples")

    if len(common_samples) < 2:
        print(f"  [skip] Too few common samples for {label}")
        return {}

    tw = truth_wide.loc[common_genes, common_samples]
    pw = pred_wide.loc[common_genes, common_samples]

    summary = cohort_summary_table(tw, pw, label=label, n_workers=n_workers)
    if summaries is not None:
        summaries.append(summary)

    gene_met: pd.DataFrame = summary["_gene_metrics"]
    sample_met: pd.DataFrame = summary["_sample_metrics"]
    var_map = compute_gene_variance(tw)

    gene_met.to_csv(os.path.join(out_dir, "gene_metrics.tsv"), sep="\t")
    sample_met.to_csv(os.path.join(out_dir, "sample_metrics.tsv"), sep="\t")

    vg = variance_group_metrics(tw, pw, var_map, gene_met=gene_met)
    vg.to_csv(os.path.join(out_dir, "variance_group_metrics.tsv"), sep="\t", index=False)
    print(f"  Variance groups:\n{vg.to_string(index=False)}")

    # Plots
    maybe(metric_distribution, overwrite, gene_met["pearson_r"], "pearson_r",
           os.path.join(out_dir, "gene_pearson_r_dist"), xlim=(-1, 1), square=True)

    maybe(metric_distribution, overwrite, gene_met["spearman_rho"], "spearman_rho",
           os.path.join(out_dir, "gene_spearman_rho_dist"), xlim=(-1, 1), square=True)

    maybe(metric_distribution, overwrite, gene_met["rmse"], "gene_rmse",
           os.path.join(out_dir, "gene_rmse_dist"), square=True)

    # Variance-colored metric distributions
    maybe(metric_distribution_by_variance, overwrite, gene_met, var_map, "pearson_r",
           os.path.join(out_dir, "gene_pearson_r_dist_by_variance"), xlim=(-1, 1), square=True)

    maybe(metric_distribution_by_variance, overwrite, gene_met, var_map, "spearman_rho",
           os.path.join(out_dir, "gene_spearman_rho_dist_by_variance"), xlim=(-1, 1), square=True)

    maybe(metric_distribution_by_variance, overwrite, gene_met, var_map, "rmse",
           os.path.join(out_dir, "gene_rmse_dist_by_variance"), square=True)

    # Double heatmaps
    _heatmap_sets = heatmap_gene_sets if heatmap_gene_sets is not None else [
        "PC-Phenotyping", "PAM50", "Targets_CRPC",
    ]
    for gs_name in _heatmap_sets:
        resolved = STANDARD_GENE_SETS.get(gs_name, gs_name)
        if not gene_list_available(resolved):
            continue
        genes = get_gene_list(resolved)
        breaks = GENE_SET_BREAKS.get(gs_name)
        truth_sort_genes = None
        if gs_name == "PC-Phenotyping" and breaks:
            truth_sort_genes = genes[:breaks[-1]]
        maybe(double_heatmap, overwrite, tw, pw, genes,
               os.path.join(out_dir, f"double_heatmap_{gs_name}"),
               subtypes=subtypes_df, breaks=breaks, truth_sort_genes=truth_sort_genes)

    # Per-sample scatters
    sample_dir = ensure_dir(os.path.join(out_dir, "sample_scatters"))

    _goi = goi if goi is not None else DEFAULT_GOI_PC
    batch_sample_scatters(
        tw, pw, sample_dir,
        goi=_goi, subtypes_df=subtypes_df, n_workers=n_workers,
        axis_max=15.0,
    )

    elapsed = time.time() - t0
    print(f"  Done ({elapsed:.1f}s)")
    return summary


# Per-cohort gene-set config: heatmap gene sets, scatter gene sets, and GOI.
_VALIDATION_COHORT_CONFIG: Dict[str, Dict[str, Any]] = {
    "CRPC-WCDT": {
        "heatmap": ["PC-Phenotyping", "Targets_CRPC"],
        "scatter": ["Targets_CRPC"],
        "goi": VALIDATION_GOI_CRPC,
    },
    "BLCA-RA": {
        "heatmap": ["Targets_BLCA"],
        "scatter": ["Targets_BLCA"],
        "goi": VALIDATION_GOI_BLCA,
    },
    "CRPC-RA": {
        "heatmap": ["PC-Phenotyping", "Targets_CRPC"],
        "scatter": ["Targets_CRPC"],
        "goi": VALIDATION_GOI_CRPC,
    },
    "SCLC": {
        "heatmap": ["Targets_SCLC"],
        "scatter": ["Targets_SCLC"],
        "goi": VALIDATION_GOI_SCLC,
    },
}

# Composite target gene list for Collected gene scatters (union across cancers).
_COLLECTED_TARGET_SETS = ["Targets_CRPC", "Targets_BLCA", "Targets_SCLC"]


def _run_patient_validation_cohort(
    cohort: str,
    model_path: str,
    out_dir: str,
    args: argparse.Namespace,
) -> Optional[Dict[str, Any]]:
    """Run Patient_Validation analysis for a single cohort.

    Loads holdout predictions from ``model_path``, runs the full
    per-cohort suite (metrics + plots), and returns data for Collected.

    Returns a dict with cohort-level data for the Collected analysis,
    or None if the cohort is skipped.
    """
    truth_path = PROJECT_ROOT / "labels" / f"{cohort}_Log2CPMplus1.tsv"
    require_existing_path(truth_path, description=f"Validation_Patient truth for {cohort}")
    truth_wide = load_truth(cohort)
    subtypes_df = load_filtered_subtypes_for_reference(
        cohort,
        truth_wide.columns,
        minimum_tfx=args.minimum_tfx,
        report_context=f"Validation_Patient {cohort}",
    )
    if args.minimum_tfx > 0.0 and subtypes_df is not None:
        truth_wide = filter_wide_to_samples(truth_wide, subtypes_df.index)
        if truth_wide is not None and truth_wide.shape[1] == 0:
            print(f"  [skip] No samples remain for {cohort} after minimum TFx filtering")
            return None

    # Build short→prefixed map and add prefixes to prediction columns
    pmap = build_prefix_map(truth_wide.columns, cohort)

    tfx_dict = None
    if subtypes_df is not None and "tfx" in subtypes_df.columns:
        tfx_dict = subtypes_df["tfx"].to_dict()
    display_subtypes_df = crpc_ra_display_subtypes(subtypes_df) if cohort == "CRPC-RA" else subtypes_df

    cohort_cfg = _VALIDATION_COHORT_CONFIG.get(cohort, {
        "heatmap": ["PC-Phenotyping", "Targets_CRPC"],
        "scatter": ["Targets_CRPC"],
        "goi": DEFAULT_GOI_PC,
    })

    # Output directly into cohort folder (no model subfolder)
    cohort_out = ensure_dir(os.path.join(out_dir, cohort))
    summaries: List[Dict[str, Any]] = []

    path = require_relative_input_path(
        model_path,
        description=f"Validation_Patient predictions for {cohort}",
    )

    full_data = load_holdout_predictions_proteus_full(str(path))
    for key in ("pred_wide", "ci_lo_wide", "ci_hi_wide", "activity_odds_ratio_wide", "active_confidence_wide", *MDN_PARAM_KEYS):
        apply_prefix_map(full_data.get(key), pmap)
    if args.minimum_tfx > 0.0 and subtypes_df is not None:
        full_data = filter_prediction_bundle_to_samples(full_data, subtypes_df.index)
    analysis_data = prepare_proteus_analysis_bundle(full_data)
    save_prediction_mean_wide_tsv(
        analysis_data.get("pred_wide"),
        os.path.join(cohort_out, "compiled_predictions_mean_wide.tsv"),
    )
    pred = analysis_data["pred_wide"]
    ci_lo = analysis_data.get("ci_lo_wide")
    ci_hi = analysis_data.get("ci_hi_wide")
    activity_odds_ratio_wide = analysis_data.get("activity_odds_ratio_wide")
    active_confidence_wide = analysis_data.get("active_confidence_wide")
    activity_lower_threshold, activity_upper_threshold = aor_ambiguity_band(
        activity_odds_ratio_available=activity_odds_ratio_wide is not None,
        report_context=f"Validation_Patient {cohort} holdout",
        dim_ambiguous=args.dim_ambiguous,
    )
    active_threshold = (
        DOWNSTREAM_ACTIVE_DIM_THRESHOLD
        if active_confidence_wide is not None
        else None
    )
    label = f"{cohort}"

    suite_result = _run_holdout_suite(
        pred, truth_wide, label, cohort_out,
        ci_lo=ci_lo, ci_hi=ci_hi, subtypes_df=display_subtypes_df,
        heatmap_gene_sets=cohort_cfg["heatmap"],
        goi=cohort_cfg["goi"],
        n_workers=args.n_workers, overwrite=args.overwrite,
        summaries=summaries, scatter_ci=args.scatter_ci,
    )
    if suite_result:
        attach_median_point_summary(
            suite_result,
            truth_wide,
            {key: full_data.get(key) for key in MDN_PARAM_KEYS},
            n_workers=args.n_workers,
        )

    # Gene target scatters
    _ci_lo_tgt, _ci_hi_tgt = gene_level_ci_inputs(
        ci_lo,
        ci_hi,
        scatter_ci=args.scatter_ci,
        dim_ambiguous=args.dim_ambiguous,
    )
    for gs_name in cohort_cfg.get("scatter", []):
        resolved = STANDARD_GENE_SETS.get(gs_name, gs_name)
        if not gene_list_available(resolved):
            continue
        genes = get_gene_list(resolved)
        target_dir = ensure_dir(
            os.path.join(cohort_out, f"target_scatters_{gs_name}"))
        batch_gene_scatters(
            truth_wide, pred, genes, target_dir,
            subtypes_df=display_subtypes_df, tfx_dict=tfx_dict,
            ci_lo_wide=_ci_lo_tgt, ci_hi_wide=_ci_hi_tgt,
            activity_odds_ratio_wide=activity_odds_ratio_wide,
            lower_threshold=activity_lower_threshold,
            upper_threshold=activity_upper_threshold,
            active_confidence_wide=active_confidence_wide,
            active_threshold=active_threshold,
            dim_threshold_genes=args.dim_ambiguous,
            n_workers=args.n_workers,
        )

    if summaries:
        print(f"\n  ── {cohort} Summary ──")
        print_summary_table(summaries)
        save_summary_tsv(summaries, os.path.join(cohort_out, "summary_metrics.tsv"))

    # IHC correlation analysis (for cohorts with IHC scoring data)
    run_ihc_analysis(
        truth_wide,
        pred,
        cohort,
        cohort_out,
        ci_lo_wide=ci_lo,
        ci_hi_wide=ci_hi,
        activity_odds_ratio_wide=activity_odds_ratio_wide,
        lower_threshold=activity_lower_threshold,
        upper_threshold=activity_upper_threshold,
        active_confidence_wide=active_confidence_wide,
        active_threshold=active_threshold,
        subtypes_df=display_subtypes_df,
        tfx_dict=tfx_dict,
        dim_ambiguous=args.dim_ambiguous,
        overwrite=args.overwrite,
    )

    run_pam50_analysis(
        pred,
        cohort_out,
        args.overwrite,
        cohort_label=cohort,
        truth_wide=truth_wide,
    )

    # Return data for Collected analysis
    return {
        "cohort": cohort,
        "truth_wide": truth_wide,
        "pred_wide": pred,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "activity_odds_ratio_wide": activity_odds_ratio_wide,
        "active_confidence_wide": active_confidence_wide,
        "predictive_variance_wide": analysis_data.get("predictive_variance_wide"),
        "subtypes_df": display_subtypes_df,
        "tfx_dict": tfx_dict,
        "status": "holdout",
        **{key: full_data.get(key) for key in MDN_PARAM_KEYS},
    }


def _load_cup_cohort() -> Optional[Dict[str, Any]]:
    """CUP patients with matched tumor RNA, as a held-out cohort of the cross-cohort panels.

    The CUP labels name a patient's tumor RNA by its cfDNA sample, so the
    matched patients are the predicted samples with a label column. CUP is
    not filtered on tumor fraction. Its predictions hold about 700 fewer
    genes than those of the other cohorts; they are laid on the label genes
    so that such a gene stays in the cross-cohort gene set and is missing
    for CUP alone, instead of being dropped for every cohort.
    """
    path = PROJECT_ROOT / VALIDATION_CUP_PATH
    if not path.exists():
        warn_missing_input("Validation_Patient CrossCohort CUP predictions", path)
        return None
    full_data = load_holdout_predictions_proteus_full(str(path))
    truth_wide = load_truth("CUP")
    matched = [sample for sample in full_data["pred_wide"].columns if sample in truth_wide.columns]
    if not matched:
        print("    [skip] CUP: no predicted sample has a tumor RNA label")
        return None
    full_data = filter_prediction_bundle_to_samples(full_data, matched)
    subtypes_df = load_subtypes("CUP").reindex(matched)
    return {
        "cohort": "CUP",
        "truth_wide": truth_wide[matched],
        "pred_wide": full_data["pred_wide"].reindex(truth_wide.index),
        "ci_lo": full_data.get("ci_lo_wide"),
        "ci_hi": full_data.get("ci_hi_wide"),
        "activity_odds_ratio_wide": full_data.get("activity_odds_ratio_wide"),
        "active_confidence_wide": full_data.get("active_confidence_wide"),
        "subtypes_df": subtypes_df,
        "tfx_dict": subtypes_df["tfx"].to_dict(),
        "status": "holdout",
        **{key: full_data.get(key) for key in MDN_PARAM_KEYS},
    }


def _run_patient_validation_cv_cohort(
    cohort: str,
    cv_pred: pd.DataFrame,
    cv_ci_lo: Optional[pd.DataFrame],
    cv_ci_hi: Optional[pd.DataFrame],
    cv_full: Dict[str, Any],
    cohort_map_cv: Dict[str, str],
    out_dir: str,
    args: argparse.Namespace,
) -> Optional[Dict[str, Any]]:
    """Run patient-validation analysis for one cohort using OOF CV predictions."""
    truth_path = PROJECT_ROOT / "labels" / f"{cohort}_Log2CPMplus1.tsv"
    require_existing_path(truth_path, description=f"Validation_Patient truth for {cohort}")

    truth_wide = load_truth(cohort)
    subtypes_df = load_filtered_subtypes_for_reference(
        cohort,
        truth_wide.columns,
        minimum_tfx=args.minimum_tfx,
        report_context=f"Validation_Patient {cohort}",
    )
    if args.minimum_tfx > 0.0 and subtypes_df is not None:
        truth_wide = filter_wide_to_samples(truth_wide, subtypes_df.index)
    cohort_samples_all = [
        s for s in cv_pred.columns
        if cohort_map_cv.get(s) == cohort
    ]
    if not cohort_samples_all:
        print(f"    [skip] No CV samples for {cohort}")
        return None

    cohort_subtypes_df = load_filtered_subtypes_for_reference(
        cohort,
        cohort_samples_all,
        minimum_tfx=args.minimum_tfx,
        report_context=f"Validation_Patient {cohort}",
    )
    cohort_samples = list(cohort_samples_all)
    if args.minimum_tfx > 0.0 and cohort_subtypes_df is not None:
        allowed_full_samples = set(cohort_subtypes_df.index)
        cohort_samples = [sample_name for sample_name in cohort_samples_all if sample_name in allowed_full_samples]
    if not cohort_samples:
        print(f"    [skip] No CV samples remain for {cohort} after minimum TFx filtering")
        return None

    prefix_reference_samples = pd.Index(truth_wide.columns).union(pd.Index(cohort_samples))
    if cohort_subtypes_df is not None:
        prefix_reference_samples = prefix_reference_samples.union(pd.Index(cohort_subtypes_df.index.astype(str)))
    pmap = build_prefix_map(prefix_reference_samples, cohort)

    pred_all_c = cv_pred[cohort_samples].copy()
    apply_prefix_map(pred_all_c, pmap)
    ci_lo_all_c = (
        cv_ci_lo[[s for s in cohort_samples if s in cv_ci_lo.columns]].copy()
        if cv_ci_lo is not None else None
    )
    ci_hi_all_c = (
        cv_ci_hi[[s for s in cohort_samples if s in cv_ci_hi.columns]].copy()
        if cv_ci_hi is not None else None
    )
    apply_prefix_map(ci_lo_all_c, pmap)
    apply_prefix_map(ci_hi_all_c, pmap)

    full_mdn_tables: Dict[str, Optional[pd.DataFrame]] = {}
    for key in MDN_PARAM_KEYS:
        table = cv_full.get(key)
        if table is None:
            full_mdn_tables[key] = None
            continue
        table_c = table[[s for s in cohort_samples if s in table.columns]].copy()
        apply_prefix_map(table_c, pmap)
        full_mdn_tables[key] = table_c

    full_activity_odds_ratio_wide = None
    activity_odds_ratio_table = cv_full.get("activity_odds_ratio_wide")
    if activity_odds_ratio_table is not None:
        activity_odds_ratio_c = activity_odds_ratio_table[[s for s in cohort_samples if s in activity_odds_ratio_table.columns]].copy()
        apply_prefix_map(activity_odds_ratio_c, pmap)
        full_activity_odds_ratio_wide = activity_odds_ratio_c
    elif full_mdn_tables.get("p0_wide") is not None and full_mdn_tables.get("pi_gamma_wide") is not None and full_mdn_tables.get("pi_normal_wide") is not None:
        full_activity_odds_ratio_wide = mdn_activity_odds_ratio_wide(
            full_mdn_tables["p0_wide"],
            full_mdn_tables["pi_gamma_wide"],
            full_mdn_tables["pi_normal_wide"],
        )

    full_active_confidence_wide = None
    if all(full_mdn_tables.get(key) is not None for key in MDN_PARAM_KEYS):
        full_active_confidence_wide = mdn_on_probability_wide(
            full_mdn_tables["p0_wide"],
            full_mdn_tables["pi_gamma_wide"],
            full_mdn_tables["pi_normal_wide"],
            full_mdn_tables["gamma_beta_wide"],
            full_mdn_tables["normal_mean_wide"],
            full_mdn_tables["normal_stdev_wide"],
        )

    full_analysis_bundle: Dict[str, Any] = {
        "pred_wide": pred_all_c,
        "ci_lo_wide": ci_lo_all_c,
        "ci_hi_wide": ci_hi_all_c,
        "activity_odds_ratio_wide": full_activity_odds_ratio_wide,
        "active_confidence_wide": full_active_confidence_wide,
        **full_mdn_tables,
    }
    common_samples = truth_wide.columns.intersection(full_analysis_bundle["pred_wide"].columns)
    if len(common_samples) == 0:
        print(f"    [skip] No overlapping truth/pred samples for {cohort}")
        return None

    truth_c = truth_wide[common_samples]
    analysis_bundle = filter_prediction_bundle_to_samples(full_analysis_bundle, common_samples)
    pred_c = analysis_bundle["pred_wide"]
    ci_lo_c = analysis_bundle.get("ci_lo_wide")
    ci_hi_c = analysis_bundle.get("ci_hi_wide")
    mdn_tables = {key: analysis_bundle.get(key) for key in MDN_PARAM_KEYS}
    activity_odds_ratio_wide = analysis_bundle.get("activity_odds_ratio_wide")
    active_confidence_wide = analysis_bundle.get("active_confidence_wide")
    activity_lower_threshold, activity_upper_threshold = aor_ambiguity_band(
        activity_odds_ratio_available=activity_odds_ratio_wide is not None,
        report_context=f"Validation_Patient {cohort} CV",
        dim_ambiguous=args.dim_ambiguous,
    )
    active_threshold = (
        DOWNSTREAM_ACTIVE_DIM_THRESHOLD
        if active_confidence_wide is not None
        else None
    )

    tfx_dict = None
    if subtypes_df is not None and "tfx" in subtypes_df.columns:
        tfx_dict = subtypes_df["tfx"].to_dict()

    cohort_cfg = _VALIDATION_COHORT_CONFIG.get(cohort, {
        "heatmap": ["PC-Phenotyping", "Targets_CRPC"],
        "scatter": ["Targets_CRPC"],
        "goi": DEFAULT_GOI_PC,
    })
    cohort_out = ensure_dir(os.path.join(out_dir, cohort))
    save_prediction_mean_wide_tsv(
        full_analysis_bundle.get("pred_wide"),
        os.path.join(cohort_out, "compiled_predictions_mean_wide.tsv"),
    )

    summary = cohort_summary_table(
        truth_c, pred_c, label=f"Proteus CV — {cohort}", n_workers=args.n_workers,
    )
    attach_median_point_summary(
        summary,
        truth_c,
        mdn_tables,
        n_workers=args.n_workers,
    )
    _run_cv_suite(
        pred_c,
        truth_c,
        f"Proteus CV ({cohort})",
        cohort_out,
        ci_lo=ci_lo_c,
        ci_hi=ci_hi_c,
        activity_odds_ratio_wide=activity_odds_ratio_wide,
        lower_threshold=activity_lower_threshold,
        upper_threshold=activity_upper_threshold,
        active_confidence_wide=active_confidence_wide,
        active_threshold=active_threshold,
        subtypes_df=subtypes_df,
        heatmap_gene_sets=cohort_cfg["heatmap"],
        goi=cohort_cfg["goi"],
        gene_scatter_sets=cohort_cfg.get("scatter", []),
        gene_met=summary["_gene_metrics"],
        sample_met=summary["_sample_metrics"],
        n_workers=args.n_workers,
        overwrite=args.overwrite,
        scatter_ci=args.scatter_ci,
        dim_ambiguous=args.dim_ambiguous,
        sample_scatter_axis_max=15.0,
    )

    if cohort == "CRPC-RA":
        all_crpc_ra_pred_wide = pred_all_c
        all_crpc_ra_subtypes_df = cohort_subtypes_df

        crpc_ra_pred_draws = build_mc_draws_from_mdn_tables(
            mdn_tables, pred_c.columns, n_draws=args.montecarlo_draws,
        )
        crpc_ra_score_bundle = compute_crpc_ra_shortlist_score_bundle(
            truth_c, pred_c, pred_draws=crpc_ra_pred_draws,
        )
        run_crpc_ra_shortlist_score_scatters(
            truth_c,
            pred_c,
            cohort_out,
            subtypes_df=subtypes_df,
            score_bundle=crpc_ra_score_bundle,
            overwrite=args.overwrite,
        )
        run_crpc_ra_pure_phenotype_heatmap(
            truth_c,
            pred_c,
            cohort_out,
            subtypes_df=subtypes_df,
            overwrite=args.overwrite,
        )
        run_crpc_ra_pluvicto_vs_untreated_analysis(
            truth_c,
            pred_c,
            cohort_out,
            death_bundle=full_analysis_bundle,
            subtypes_df=subtypes_df,
            death_subtypes_df=cohort_subtypes_df,
            all_crpc_ra_pred_wide=all_crpc_ra_pred_wide,
            all_crpc_ra_subtypes_df=all_crpc_ra_subtypes_df,
            minimum_tfx=args.minimum_tfx,
            overwrite=args.overwrite,
        )
        run_crpc_ra_metastasis_composition_analysis(
            truth_c,
            pred_c,
            cohort_out,
            subtypes_df=subtypes_df,
            pred_draws=crpc_ra_pred_draws,
            overwrite=args.overwrite,
        )

    if cohort in IHC_FILES:
        run_ihc_analysis(
            truth_c,
            pred_c,
            cohort,
            cohort_out,
            ci_lo_wide=ci_lo_c,
            ci_hi_wide=ci_hi_c,
            activity_odds_ratio_wide=activity_odds_ratio_wide,
            lower_threshold=activity_lower_threshold,
            upper_threshold=activity_upper_threshold,
            active_confidence_wide=active_confidence_wide,
            active_threshold=active_threshold,
            subtypes_df=subtypes_df,
            tfx_dict=tfx_dict,
            dim_ambiguous=args.dim_ambiguous,
            overwrite=args.overwrite,
        )

    run_pam50_analysis(
        pred_c,
        cohort_out,
        args.overwrite,
        cohort_label=cohort,
        truth_wide=truth_c,
    )

    save_summary_tsv([summary], os.path.join(cohort_out, "summary_metrics.tsv"))
    return {
        "cohort": cohort,
        "truth_wide": truth_c,
        "pred_wide": pred_c,
        "ci_lo": ci_lo_c,
        "ci_hi": ci_hi_c,
        "activity_odds_ratio_wide": activity_odds_ratio_wide,
        "active_confidence_wide": active_confidence_wide,
        "predictive_variance_wide": analysis_bundle.get("predictive_variance_wide"),
        "subtypes_df": subtypes_df,
        "tfx_dict": tfx_dict,
        "status": "validation",
        **mdn_tables,
    }


def _is_ne_like_subtype(cohort: str, subtype: Any) -> bool:
    """Map cohort-specific subtype labels to the requested NE-like labels."""
    subtype_str = str(subtype).strip().upper()
    if cohort in {"CRPC-RA", "CRPC-WCDT"}:
        return ("NEPC" in subtype_str) or ("AMPC" in subtype_str)
    if cohort == "BLCA-RA":
        return subtype_str == "NE"
    return False


def _concat_score_matrices(score_parts: List[pd.DataFrame]) -> Optional[pd.DataFrame]:
    """Concatenate score matrices after intersecting to a common set index."""
    non_empty = [part for part in score_parts if part is not None and not part.empty]
    if not non_empty:
        return None

    common_index = non_empty[0].index
    for part in non_empty[1:]:
        common_index = common_index.intersection(part.index)
    if len(common_index) == 0:
        return None

    combined = pd.concat([part.loc[common_index] for part in non_empty], axis=1)
    ordered_index = [name for name in ("ARG.10", "NE.10", "CCP.31") if name in combined.index]
    return combined.loc[ordered_index] if ordered_index else combined


def _zscore_score_matrix(
    score_matrix: Optional[pd.DataFrame],
) -> Optional[pd.DataFrame]:
    """Column-wise z-score transform for a score matrix."""
    if score_matrix is None or score_matrix.empty:
        return None
    return score_matrix.apply(zscore_series, axis=1)


def _run_collected_validation(
    cohort_data: List[Dict[str, Any]],
    out_dir: str,
    args: argparse.Namespace,
    label: str = "CrossCohort",
    *,
    cohort_order: Optional[Sequence[str]] = None,
    target_sets: Optional[Sequence[str]] = None,
    include_ne10_roc: bool = True,
    run_pam50_crosscohort: bool = False,
) -> None:
    """Cross-cohort validation analysis combining all cohorts with truth.

    Produces:
      - Summary metrics, gene-level and sample-level metric TSVs
      - Gene metric distribution plots (Pearson r, Spearman ρ, RMSE)
      - Gene scatter plots on a composite target gene list (union of
        Targets_CRPC, Targets_BLCA, Targets_SCLC), colored by cohort
        (palette) and sized by TFx, with circle (validation/CV) or
        diamond (holdout) markers based on each cohort entry's status
      - No per-sample scatters (redundant with per-cohort output)

    Variance is pooled across all cohorts for GVW metrics, reflecting
    the pan-cancer / cross-cohort evaluation intent of this analysis.
    """
    collected_out = ensure_dir(os.path.join(out_dir, "CrossCohort"))
    print(f"\n  ── {label} (all validation cohorts) ──")

    if cohort_order is None:
        cohort_order = VALIDATION_PATIENT_HOLDOUT_COHORTS + VALIDATION_PATIENT_CV_COHORTS
    if target_sets is None:
        target_sets = _COLLECTED_TARGET_SETS

    expected_cohorts = set(cohort_order)
    ordered_cohort_data = [
        cd for cohort in cohort_order
        for cd in cohort_data
        if cd["cohort"] == cohort
    ]
    cohort_data = [cd for cd in ordered_cohort_data if cd["cohort"] in expected_cohorts]
    missing_cohorts = [
        cohort for cohort in cohort_order
        if cohort not in {cd["cohort"] for cd in cohort_data}
    ]
    if missing_cohorts:
        print(f"    [warn] Missing cohorts in {label}: {', '.join(missing_cohorts)}")

    # Intersect genes across all cohorts
    all_genes = None
    for cd in cohort_data:
        idx = cd["truth_wide"].index.intersection(cd["pred_wide"].index)
        all_genes = idx if all_genes is None else all_genes.intersection(idx)

    if all_genes is None or len(all_genes) < 10:
        print("    [skip] Too few common genes across cohorts")
        return

    # Build combined truth and pred on the common gene index
    truth_parts, pred_parts = [], []
    ci_lo_parts, ci_hi_parts = [], []
    for cd in cohort_data:
        tw = cd["truth_wide"].loc[all_genes]
        pw = cd["pred_wide"].loc[all_genes]
        common_samples = tw.columns.intersection(pw.columns)
        if len(common_samples) > 0:
            truth_parts.append(tw[common_samples])
            pred_parts.append(pw[common_samples])
            _lo = cd.get("ci_lo")
            _hi = cd.get("ci_hi")
            if _lo is not None and _hi is not None:
                lo_genes = all_genes.intersection(_lo.index)
                hi_genes = all_genes.intersection(_hi.index)
                ci_genes = lo_genes.intersection(hi_genes)
                lo_samp = [s for s in common_samples if s in _lo.columns]
                hi_samp = [s for s in common_samples if s in _hi.columns]
                ci_samp = sorted(set(lo_samp) & set(hi_samp))
                if len(ci_genes) > 0 and len(ci_samp) > 0:
                    ci_lo_parts.append(_lo.loc[ci_genes, ci_samp])
                    ci_hi_parts.append(_hi.loc[ci_genes, ci_samp])

    if not truth_parts:
        print("    [skip] No overlapping samples")
        return

    combined_truth = pd.concat(truth_parts, axis=1)
    combined_pred = pd.concat(pred_parts, axis=1)
    combined_ci_lo: Optional[pd.DataFrame] = None
    combined_ci_hi: Optional[pd.DataFrame] = None
    combined_activity_odds_ratio: Optional[pd.DataFrame] = None
    combined_active_confidence: Optional[pd.DataFrame] = None
    if ci_lo_parts and ci_hi_parts:
        combined_ci_lo = pd.concat(ci_lo_parts, axis=1).reindex(
            index=all_genes, columns=combined_pred.columns)
        combined_ci_hi = pd.concat(ci_hi_parts, axis=1).reindex(
            index=all_genes, columns=combined_pred.columns)
    active_conf_parts: List[pd.DataFrame] = []
    for cd in cohort_data:
        active_conf = cd.get("active_confidence_wide")
        if active_conf is None:
            continue
        active_genes = all_genes.intersection(active_conf.index)
        active_samples = [sample for sample in combined_pred.columns if sample in active_conf.columns]
        if len(active_genes) > 0 and len(active_samples) > 0:
            active_conf_parts.append(active_conf.loc[active_genes, active_samples])
    if active_conf_parts:
        combined_active_confidence = pd.concat(active_conf_parts, axis=1).reindex(
            index=all_genes, columns=combined_pred.columns,
        )
    activity_odds_parts: List[pd.DataFrame] = []
    for cd in cohort_data:
        activity_odds = cd.get("activity_odds_ratio_wide")
        if activity_odds is None:
            continue
        activity_genes = all_genes.intersection(activity_odds.index)
        activity_samples = [sample for sample in combined_pred.columns if sample in activity_odds.columns]
        if len(activity_genes) > 0 and len(activity_samples) > 0:
            activity_odds_parts.append(activity_odds.loc[activity_genes, activity_samples])
    if activity_odds_parts:
        combined_activity_odds_ratio = pd.concat(activity_odds_parts, axis=1).reindex(
            index=all_genes, columns=combined_pred.columns,
        )
    combined_mdn_tables: Dict[str, Optional[pd.DataFrame]] = {}
    for key in MDN_PARAM_KEYS:
        mdn_parts: List[pd.DataFrame] = []
        for cd in cohort_data:
            table = cd.get(key)
            if table is None:
                continue
            mdn_genes = all_genes.intersection(table.index)
            mdn_samples = [sample for sample in combined_pred.columns if sample in table.columns]
            if len(mdn_genes) > 0 and len(mdn_samples) > 0:
                mdn_parts.append(table.loc[mdn_genes, mdn_samples])
        combined_mdn_tables[key] = (
            pd.concat(mdn_parts, axis=1).reindex(index=all_genes, columns=combined_pred.columns)
            if mdn_parts else None
        )
    combined_active_threshold = (
        DOWNSTREAM_ACTIVE_DIM_THRESHOLD
        if combined_active_confidence is not None
        else None
    )
    combined_lower_threshold, combined_upper_threshold = aor_ambiguity_band(
        activity_odds_ratio_available=combined_activity_odds_ratio is not None,
        report_context=label,
        dim_ambiguous=args.dim_ambiguous,
    )
    print(f"    Combined: {combined_truth.shape[0]} genes × "
          f"{combined_truth.shape[1]} samples")

    # Pooled variance across all cohorts for pan-cancer GVW weighting.
    # This gives equal influence per gene across the combined sample pool,
    # appropriate for cross-cohort performance evaluation.
    var_map = compute_gene_variance(combined_truth)
    summary = cohort_summary_table(
        combined_truth, combined_pred, label=label,
        n_workers=args.n_workers, var_map=var_map,
    )
    attach_median_point_summary(
        summary,
        combined_truth,
        combined_mdn_tables,
        n_workers=args.n_workers,
        var_map=var_map,
    )
    gene_met: pd.DataFrame = summary["_gene_metrics"]
    sample_met: pd.DataFrame = summary["_sample_metrics"]

    gene_met.to_csv(os.path.join(collected_out, "gene_metrics.tsv"), sep="\t")
    sample_met.to_csv(os.path.join(collected_out, "sample_metrics.tsv"), sep="\t")

    vg = variance_group_metrics(combined_truth, combined_pred, var_map,
                                gene_met=gene_met)
    vg.to_csv(os.path.join(collected_out, "variance_group_metrics.tsv"),
              sep="\t", index=False)
    print(f"    Variance groups:\n{vg.to_string(index=False)}")

    # Gene metric distributions
    maybe(metric_distribution, args.overwrite, gene_met["pearson_r"], "pearson_r",
           os.path.join(collected_out, "gene_pearson_r_dist"), xlim=(-1, 1), square=True)
    maybe(metric_distribution, args.overwrite, gene_met["spearman_rho"], "spearman_rho",
           os.path.join(collected_out, "gene_spearman_rho_dist"), xlim=(-1, 1), square=True)
    maybe(metric_distribution, args.overwrite, gene_met["rmse"], "gene_rmse",
           os.path.join(collected_out, "gene_rmse_dist"), square=True)

    maybe(metric_distribution_by_variance, args.overwrite, gene_met, var_map, "pearson_r",
           os.path.join(collected_out, "gene_pearson_r_dist_by_variance"),
           xlim=(-1, 1), title=f"{label} — Pearson r by Variance Group", square=True)
    maybe(metric_distribution_by_variance, args.overwrite, gene_met, var_map, "spearman_rho",
           os.path.join(collected_out, "gene_spearman_rho_dist_by_variance"),
           xlim=(-1, 1), title=f"{label} — Spearman ρ by Variance Group", square=True)
    maybe(metric_distribution_by_variance, args.overwrite, gene_met, var_map, "rmse",
           os.path.join(collected_out, "gene_rmse_dist_by_variance"),
           title=f"{label} — RMSE by Variance Group", square=True)

    # ── Composite gene scatter plots (colored by cohort, sized by TFx) ──
    # Build synthetic subtypes_df: "subtype" = cohort name for palette coloring,
    # "status" = "validation" (circle) or "holdout" (diamond).
    collected_subtypes_rows: List[Dict[str, Any]] = []
    merged_tfx: Dict[str, float] = {}
    for cd in cohort_data:
        status = cd.get("status", "holdout")
        tfx_dict = cd.get("tfx_dict") or {}
        sample_subtypes = cd.get("subtypes_df")
        for sample in cd["pred_wide"].columns:
            if sample in combined_pred.columns:
                sample_status = status
                if (
                    sample_subtypes is not None
                    and "status" in sample_subtypes.columns
                    and sample in sample_subtypes.index
                ):
                    sample_status = str(sample_subtypes.loc[sample, "status"])
                collected_subtypes_rows.append({
                    "sample": sample,
                    "cohort": cd["cohort"],
                    "subtype": cd["cohort"],
                    "tfx": tfx_dict.get(sample, np.nan),
                    "status": sample_status,
                })
                if sample in tfx_dict:
                    merged_tfx[sample] = tfx_dict[sample]

    collected_subtypes = pd.DataFrame(collected_subtypes_rows).set_index("sample")
    collected_tfx = merged_tfx if merged_tfx else None

    # Composite gene list: union of per-cancer target sets (deduped).
    composite_genes: List[str] = []
    seen_genes: set = set()
    for gs_name in target_sets:
        resolved = STANDARD_GENE_SETS.get(gs_name, gs_name)
        if not gene_list_available(resolved):
            continue
        for g in get_gene_list(resolved):
            if g not in seen_genes:
                composite_genes.append(g)
                seen_genes.add(g)

    if composite_genes:
        target_dir = ensure_dir(os.path.join(collected_out, "gene_target_scatters"))
        gene_ci_lo, gene_ci_hi = gene_level_ci_inputs(
            combined_ci_lo,
            combined_ci_hi,
            scatter_ci=args.scatter_ci,
            dim_ambiguous=args.dim_ambiguous,
        )
        batch_gene_scatters(
            combined_truth, combined_pred, composite_genes, target_dir,
            subtypes_df=collected_subtypes, tfx_dict=collected_tfx,
            ci_lo_wide=gene_ci_lo, ci_hi_wide=gene_ci_hi,
            activity_odds_ratio_wide=combined_activity_odds_ratio,
            lower_threshold=combined_lower_threshold,
            upper_threshold=combined_upper_threshold,
            active_confidence_wide=combined_active_confidence,
            active_threshold=combined_active_threshold,
            dim_threshold_genes=args.dim_ambiguous,
            n_workers=args.n_workers,
        )

    shortlist_sets = load_shortlist_sets()
    if shortlist_sets:
        shortlist_out = ensure_dir(os.path.join(collected_out, "ShortlistScores"))
        truth_score_parts: List[pd.DataFrame] = []
        raw_score_parts: List[pd.DataFrame] = []
        score_ci_lo_parts: List[pd.DataFrame] = []
        score_ci_hi_parts: List[pd.DataFrame] = []
        # Two ways of carrying the predictive uncertainty into a score, beside the score of the point predictions:
        # scoring only the measurements with a confident activity call, and the median score over draws from the
        # predictive distributions with its 90% interval.
        confident_score_parts: List[pd.DataFrame] = []
        confident_count_parts: List[pd.DataFrame] = []
        median_score_parts: List[pd.DataFrame] = []

        for cd in cohort_data:
            common_samples = cd["truth_wide"].columns.intersection(cd["pred_wide"].columns)
            if len(common_samples) == 0:
                continue

            truth_scores = _compute_ssgsea_score_matrix(
                cd["truth_wide"][common_samples], shortlist_sets, min_size=3)
            raw_scores = _compute_ssgsea_score_matrix(
                cd["pred_wide"][common_samples], shortlist_sets, min_size=3)
            if not truth_scores.empty:
                truth_score_parts.append(truth_scores)
            if not raw_scores.empty:
                raw_score_parts.append(raw_scores)

            has_mdn = all(cd.get(key) is not None for key in MDN_PARAM_KEYS)
            if not has_mdn:
                print(f"    [warn] Shortlist ssGSEA uncertainty variants unavailable for {cd['cohort']}")
                continue

            activity_odds = mdn_activity_odds_ratio_wide(cd["p0_wide"], cd["pi_gamma_wide"], cd["pi_normal_wide"])
            confident_scores, confident_counts = compute_retained_ssgsea_score_matrix(
                cd["pred_wide"][common_samples], activity_odds.abs() > aor_bound(), shortlist_sets, min_size=3)
            if not confident_scores.empty:
                confident_score_parts.append(confident_scores)
            confident_count_parts.append(confident_counts)

            print(f"    Shortlist ssGSEA MC: {cd['cohort']} ({len(common_samples)} samples)")
            mc_draws = mdn_monte_carlo_sample(
                cd["p0_wide"][common_samples],
                cd["pi_gamma_wide"][common_samples],
                cd["pi_normal_wide"][common_samples],
                cd["gamma_beta_wide"][common_samples],
                cd["normal_mean_wide"][common_samples],
                cd["normal_stdev_wide"][common_samples],
                M=args.montecarlo_draws,
                seed=MDN_DRAW_SEED,
            )
            _, median_scores, ci_lo_scores, ci_hi_scores = _aggregate_ssgsea_score_matrices(
                mc_draws, shortlist_sets, min_size=3)
            if median_scores is not None and not median_scores.empty:
                median_score_parts.append(median_scores)
            if ci_lo_scores is not None and not ci_lo_scores.empty:
                score_ci_lo_parts.append(ci_lo_scores)
            if ci_hi_scores is not None and not ci_hi_scores.empty:
                score_ci_hi_parts.append(ci_hi_scores)

        truth_scores_all = _concat_score_matrices(truth_score_parts)
        raw_scores_all = _concat_score_matrices(raw_score_parts)
        score_ci_lo_all = _concat_score_matrices(score_ci_lo_parts)
        score_ci_hi_all = _concat_score_matrices(score_ci_hi_parts)
        confident_scores_all = _concat_score_matrices(confident_score_parts)
        median_scores_all = _concat_score_matrices(median_score_parts)
        truth_scores_all_z = _zscore_score_matrix(truth_scores_all)
        raw_scores_all_z = _zscore_score_matrix(raw_scores_all)

        if truth_scores_all is not None:
            truth_scores_all.to_csv(
                os.path.join(shortlist_out, "shortlist_scores_truth.tsv"), sep="\t")
        if raw_scores_all is not None:
            raw_scores_all.to_csv(
                os.path.join(shortlist_out, "shortlist_scores_raw.tsv"), sep="\t")
        if truth_scores_all_z is not None:
            truth_scores_all_z.to_csv(
                os.path.join(shortlist_out, "shortlist_scores_truth_zscore.tsv"), sep="\t")
        if raw_scores_all_z is not None:
            raw_scores_all_z.to_csv(
                os.path.join(shortlist_out, "shortlist_scores_raw_zscore.tsv"), sep="\t")
        if score_ci_lo_all is not None:
            score_ci_lo_all.to_csv(
                os.path.join(shortlist_out, "shortlist_score_ci_q5.tsv"), sep="\t")
        if score_ci_hi_all is not None:
            score_ci_hi_all.to_csv(
                os.path.join(shortlist_out, "shortlist_score_ci_q95.tsv"), sep="\t")
        if confident_scores_all is not None:
            confident_scores_all.to_csv(
                os.path.join(shortlist_out, "shortlist_scores_confident.tsv"), sep="\t")
            pd.concat(confident_count_parts, axis=1).rename_axis(index="Term").to_csv(
                os.path.join(shortlist_out, "shortlist_confident_gene_counts.tsv"), sep="\t")
        if median_scores_all is not None:
            median_scores_all.to_csv(
                os.path.join(shortlist_out, "shortlist_scores_mcmedian.tsv"), sep="\t")

        if truth_scores_all is not None and raw_scores_all is not None:
            scatter_out = ensure_dir(os.path.join(shortlist_out, "scatter_plots"))
            for set_name in truth_scores_all.index.intersection(raw_scores_all.index):
                maybe(
                    crosscohort_score_scatter,
                    args.overwrite,
                    truth_scores_all.loc[set_name],
                    raw_scores_all.loc[set_name],
                    collected_subtypes,
                    os.path.join(scatter_out, f"{set_name}_raw"),
                    title=f"{label} — {set_name} ssGSEA (Truth vs Predicted Raw)",
                    show_identity_line=False,
                    fit_line_color="#000000",
                    pred_ci_lo=(
                        score_ci_lo_all.loc[set_name]
                        if args.scatter_ci and score_ci_lo_all is not None and set_name in score_ci_lo_all.index
                        else None
                    ),
                    pred_ci_hi=(
                        score_ci_hi_all.loc[set_name]
                        if args.scatter_ci and score_ci_hi_all is not None and set_name in score_ci_hi_all.index
                        else None
                    ),
                )
                if confident_scores_all is not None and set_name in confident_scores_all.index:
                    maybe(
                        crosscohort_score_scatter,
                        args.overwrite,
                        truth_scores_all.loc[set_name],
                        confident_scores_all.loc[set_name].dropna(),
                        collected_subtypes,
                        os.path.join(scatter_out, f"{set_name}_confident"),
                        title=f"{label} — {set_name} ssGSEA (Truth vs Predicted, |AOR| > {aor_bound():g} measurements only)",
                        y_label=f"Predicted ssGSEA Score (|AOR| > {aor_bound():g})",
                        show_identity_line=False,
                        fit_line_color="#000000",
                    )
                if (
                    median_scores_all is not None
                    and score_ci_lo_all is not None
                    and score_ci_hi_all is not None
                    and all(set_name in table.index for table in (median_scores_all, score_ci_lo_all, score_ci_hi_all))
                ):
                    maybe(
                        crosscohort_score_scatter,
                        args.overwrite,
                        truth_scores_all.loc[set_name],
                        median_scores_all.loc[set_name],
                        collected_subtypes,
                        os.path.join(scatter_out, f"{set_name}_mcmedian"),
                        title=f"{label} — {set_name} ssGSEA (Truth vs Predicted, median of {args.montecarlo_draws} draws, 90% interval)",
                        y_label="Predicted ssGSEA Score (MC median)",
                        show_identity_line=False,
                        fit_line_color="#000000",
                        pred_ci_lo=score_ci_lo_all.loc[set_name],
                        pred_ci_hi=score_ci_hi_all.loc[set_name],
                    )
                if (
                    truth_scores_all_z is not None
                    and raw_scores_all_z is not None
                    and set_name in truth_scores_all_z.index
                    and set_name in raw_scores_all_z.index
                ):
                    maybe(
                        crosscohort_score_scatter,
                        args.overwrite,
                        truth_scores_all_z.loc[set_name],
                        raw_scores_all_z.loc[set_name],
                        collected_subtypes,
                        os.path.join(scatter_out, f"{set_name}_zscore"),
                        title=f"{label} — {set_name} ssGSEA (Truth vs Predicted Z-score)",
                        x_label=f"RNA-Seq {set_name} ssGSEA Z-score",
                        y_label=f"Predicted {set_name} ssGSEA Z-score",
                        show_identity_line=False,
                        fit_line_color="#000000",
                        fixed_square_limit=3.0,
                    )

        if include_ne10_roc:
            ne10_out = ensure_dir(os.path.join(shortlist_out, "NE10_ROC"))
            roc_cohort_order = [cohort for cohort in cohort_order if cohort != "SCLC"]

            def _build_ne10_curves(score_df: Optional[pd.DataFrame]) -> Tuple[Dict[str, Tuple], pd.DataFrame]:
                if score_df is None or "NE.10" not in score_df.index:
                    return {}, pd.DataFrame()
                curves: Dict[str, Tuple] = {}
                rows: List[Dict[str, Any]] = []
                for cd in cohort_data:
                    cohort = cd["cohort"]
                    if cohort == "SCLC":
                        continue
                    subtypes_df = cd.get("subtypes_df")
                    if subtypes_df is None or "subtype" not in subtypes_df.columns:
                        continue
                    shared_samples = [
                        sample for sample in score_df.columns
                        if sample in cd["pred_wide"].columns and sample in subtypes_df.index
                    ]
                    if not shared_samples:
                        continue

                    labels: List[int] = []
                    scores: List[float] = []
                    for sample in shared_samples:
                        score_val = pd.to_numeric(pd.Series([score_df.loc["NE.10", sample]]), errors="coerce").iloc[0]
                        if not np.isfinite(score_val):
                            continue
                        subtype_val = subtypes_df.loc[sample, "subtype"]
                        ne_like = int(_is_ne_like_subtype(cohort, subtype_val))
                        labels.append(ne_like)
                        scores.append(float(score_val))
                        rows.append({
                            "sample": sample,
                            "cohort": cohort,
                            "subtype": subtype_val,
                            "ne_like": ne_like,
                            "NE.10_score": float(score_val),
                        })

                    curve = compute_score_roc_curve(labels, scores)
                    if curve is not None:
                        curves[cohort] = curve
                    else:
                        print(f"    [warn] Skipping NE.10 ROC for {cohort}: insufficient class balance")

                return curves, pd.DataFrame(rows)

            raw_curves, raw_roc_df = _build_ne10_curves(raw_scores_all)
            if not raw_roc_df.empty:
                raw_roc_df.to_csv(os.path.join(ne10_out, "ne10_roc_inputs_raw.tsv"), sep="\t", index=False)
            if raw_curves:
                maybe(
                    roc_gene_calling,
                    args.overwrite,
                    raw_curves,
                    os.path.join(ne10_out, "ne10_roc_raw"),
                    title="NE.10 ROC — NE-like detection (Raw)",
                    model_order=roc_cohort_order,
                )

    if run_pam50_crosscohort:
        run_pam50_analysis(
            combined_pred,
            collected_out,
            args.overwrite,
            cohort_label=label,
            truth_wide=combined_truth,
            emit_truth_vs_pred_confusion=False,
            emit_score_roc=True,
            sample_meta=collected_subtypes,
        )

    # Save summary
    print_summary_table([summary])
    save_summary_tsv([summary], os.path.join(collected_out, "summary_metrics.tsv"))


def run_calibration(args: argparse.Namespace) -> None:
    """Calibration: held-out-fold diagnostics of the model outputs and empirical coverage of its PI90; nothing is recalibrated."""
    print("\n" + "=" * 70)
    print("  ANALYSIS GROUP: Calibration")
    print("=" * 70)

    if not should_skip_section("Calibration", args):
        _run_oof_calibration_diagnostics(args)
    run_section("Calibration/PI90Coverage", run_interval_coverage, interval_coverage_inputs, run_settings(args))


def _run_oof_calibration_diagnostics(args: argparse.Namespace) -> None:
    """OOF diagnostics for prediction, interval, and AOR surfaces."""
    out_dir = section_results_dir("Calibration")
    write_run_manifest("Calibration", out_dir, args)
    cv_bundle = load_main_tds_cv_full(args.minimum_tfx)
    if cv_bundle is None:
        return

    cv_full = cv_bundle["cv_full"]
    activity_threshold_summary = compute_patient_cv_activity_thresholds(
        cv_full,
        cv_bundle["cohort_map"],
    )
    if activity_threshold_summary is not None:
        on_curve = activity_threshold_summary["on_curve"]
        off_curve = activity_threshold_summary["off_curve"]
        threshold_rows = pd.DataFrame(
            [
                {
                    "target_ppv": float(on_curve["target_ppv"]),
                    "upper_threshold": float(activity_threshold_summary["upper_threshold"]),
                    "upper_target_met": bool(on_curve["target_met"]),
                    "upper_selected_coverage": float(on_curve["selected_coverage"]),
                    "upper_selected_ppv": float(on_curve["selected_ppv"]),
                    "upper_selected_fdr": float(on_curve["selected_fdr"]),
                    "upper_selected_n_predicted_on": int(on_curve["selected_n_predicted_on"]),
                    "target_npv": float(off_curve["target_npv"]),
                    "lower_threshold": float(activity_threshold_summary["lower_threshold"]),
                    "lower_target_met": bool(off_curve["target_met"]),
                    "lower_selected_coverage": float(off_curve["selected_coverage"]),
                    "lower_selected_npv": float(off_curve["selected_npv"]),
                    "lower_selected_for": float(off_curve["selected_for"]),
                    "lower_selected_n_predicted_off": int(off_curve["selected_n_predicted_off"]),
                    "n_total": int(on_curve["n_total"]),
                    "n_true_on": int(on_curve["n_true_on"]),
                    "n_true_off": int(off_curve["n_true_off"]),
                    "n_threshold_genes": int(activity_threshold_summary.get("n_threshold_genes", 0)),
                    "n_threshold_samples": int(activity_threshold_summary.get("n_threshold_samples", 0)),
                }
            ]
        )
        threshold_rows.to_csv(
            os.path.join(out_dir, "PatientCV_ActivityOddsRatioThresholds.tsv"),
            sep="\t",
            index=False,
        )

        active_curve_rows = pd.DataFrame(
            {
                "activity_odds_ratio_threshold": on_curve["threshold"],
                "coverage": on_curve["coverage"],
                "ppv": on_curve["ppv"],
                "fdr": on_curve["fdr"],
                "n_predicted_on": on_curve["n_predicted_on"],
            }
        )
        active_curve_rows.to_csv(
            os.path.join(out_dir, "ActiveConfidenceCurve_PatientCV_OOF.tsv"),
            sep="\t",
            index=False,
        )
        inactive_curve_rows = pd.DataFrame(
            {
                "activity_odds_ratio_threshold": off_curve["threshold"],
                "coverage": off_curve["coverage"],
                "npv": off_curve["npv"],
                "for": off_curve["for"],
                "n_predicted_off": off_curve["n_predicted_off"],
            }
        )
        inactive_curve_rows.to_csv(
            os.path.join(out_dir, "InactiveConfidenceCurve_PatientCV_OOF.tsv"),
            sep="\t",
            index=False,
        )

        active_confidence_threshold_plot(
            {"Proteus": on_curve},
            os.path.join(out_dir, "ActiveConfidenceThreshold_PatientCV_OOF"),
            title="Patient CV OOF Active Threshold (AOR)",
            model_order=["Proteus"],
        )
        inactive_confidence_threshold_plot(
            {"Proteus": off_curve},
            os.path.join(out_dir, "InactiveConfidenceThreshold_PatientCV_OOF"),
            title="Patient CV OOF Inactive Threshold (AOR)",
            model_order=["Proteus"],
        )
        print(
            "  Patient CV OOF activity odds ratio thresholds: "
            f"UB={activity_threshold_summary['upper_threshold']:.3f} "
            f"(PPV={on_curve['selected_ppv']:.3f}, coverage={on_curve['selected_coverage']:.3f}), "
            f"LB={activity_threshold_summary['lower_threshold']:.3f} "
            f"(NPV={off_curve['selected_npv']:.3f}, coverage={off_curve['selected_coverage']:.3f})"
        )
    else:
        print("  [skip] Unable to derive patient CV AOR thresholds")

    write_oof_validation_diagnostics(
        cv_full,
        cv_bundle["cohort_map"],
        out_dir,
        overwrite=args.overwrite,
        activity_threshold_summary=activity_threshold_summary,
    )


def run_validation_pdx(args: argparse.Namespace) -> None:
    """Validation_PDX analysis using TDS main-model CV + true holdout PDX samples."""
    print("\n" + "=" * 70)
    print("  ANALYSIS GROUP: Validation_PDX")
    print("=" * 70)

    if should_skip_section("Validation_PDX", args):
        return

    out_dir = section_results_dir("Validation_PDX")
    write_run_manifest("Validation_PDX", out_dir, args)
    n_workers = args.n_workers

    canonical_truth = build_tds_truth(args.minimum_tfx)
    if canonical_truth.empty:
        print("  [skip] No canonical TDS truth available")
        return

    cv_bundle = load_main_tds_cv_full(args.minimum_tfx)
    if cv_bundle is None:
        return

    cv_full = cv_bundle["cv_full"]
    cohort_map = cv_bundle["cohort_map"]
    proteus_pred = cv_full["pred_wide"]
    proteus_ci_lo = cv_full.get("ci_lo_wide")
    proteus_ci_hi = cv_full.get("ci_hi_wide")

    def _split_by_cohort(
        pred: pd.DataFrame,
        truth: pd.DataFrame,
        ci_lo: Optional[pd.DataFrame],
        ci_hi: Optional[pd.DataFrame],
        cohort: str,
    ) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame], Optional[pd.DataFrame], Optional[pd.DataFrame]]:
        samples = sorted(s for s in pred.columns if cohort_map.get(s) == cohort)
        if not samples:
            return None, None, None, None
        pred_c = pred[[s for s in samples if s in pred.columns]]
        truth_c = truth[[s for s in samples if s in truth.columns]]
        ci_lo_c = ci_lo[[s for s in samples if s in ci_lo.columns]] if ci_lo is not None else None
        ci_hi_c = ci_hi[[s for s in samples if s in ci_hi.columns]] if ci_hi is not None else None
        return pred_c, truth_c, ci_lo_c, ci_hi_c

    reliability_model: Optional[ReliabilityModel] = None
    if proteus_ci_lo is not None and cv_full.get("fold_data"):
        reliability_model = ReliabilityModel.fit(
            cv_full["fold_data"],
            canonical_truth,
            ridge_alpha=1.0,
        )
        print(f"  {reliability_model.summary()}")
        maybe(
            plot_reliability_weights,
            args.overwrite,
            reliability_model.feature_columns,
            reliability_model.weights,
            os.path.join(out_dir, "reliability_feature_weights"),
            title="Reliability Model Feature Weights (OOF)",
        )

    truth_pool, raw_ho_preds = load_validation_pdx_holdout_data(canonical_truth)
    analysis_ho_preds: Dict[str, Dict[str, Any]] = {}
    for cohort_name, ho_data in raw_ho_preds.items():
        analysis_ho_preds[cohort_name] = prepare_proteus_analysis_bundle(ho_data)
    shortlist_sets = load_shortlist_sets()

    all_summaries: List[Dict[str, Any]] = []
    crosscohort_data: List[Dict[str, Any]] = []
    for cohort_name in VALIDATION_PDX_COHORTS:
        print(f"\n  ── Cohort: {cohort_name} ──")
        cv_pred_c, _cv_truth, cv_ci_lo_c, cv_ci_hi_c = _split_by_cohort(
            proteus_pred,
            canonical_truth,
            proteus_ci_lo,
            proteus_ci_hi,
            cohort_name,
        )
        if cv_pred_c is None or cv_pred_c.shape[1] < 2:
            print(f"    [skip] Too few CV samples for {cohort_name}")
            continue

        cohort_out = ensure_dir(os.path.join(out_dir, cohort_name))
        ho_data = analysis_ho_preds.get(cohort_name)
        raw_ho_data = raw_ho_preds.get(cohort_name)
        ho_pred_c = ho_ci_lo_c_only = ho_ci_hi_c_only = None
        ho_samples: List[str] = []
        if ho_data is not None:
            ho_pred_c = ho_data["pred_wide"]
            ho_ci_lo_c_only = ho_data.get("ci_lo_wide")
            ho_ci_hi_c_only = ho_data.get("ci_hi_wide")
            ho_samples = sorted(ho_pred_c.columns)

        sample_status: Dict[str, str] = {s: "validation" for s in cv_pred_c.columns}
        for sample in ho_samples:
            sample_status[sample] = "holdout"

        subtypes_path = require_existing_path(
            PROJECT_ROOT / "labels" / f"{cohort_name}_TFX_Subtype.tsv",
            description=f"Validation_PDX subtype table for {cohort_name}",
        )
        subtypes_df = load_subtypes(cohort_name)
        subtypes_df = subtypes_df.copy()
        subtypes_df["status"] = subtypes_df.index.map(lambda s: sample_status.get(s, "unknown"))

        if ho_pred_c is not None:
            common_genes = cv_pred_c.index.intersection(ho_pred_c.index)
            combined_pred = pd.concat([cv_pred_c.loc[common_genes], ho_pred_c.loc[common_genes]], axis=1)
            combined_ci_lo = None
            combined_ci_hi = None
            if cv_ci_lo_c is not None and ho_ci_lo_c_only is not None:
                combined_ci_lo = pd.concat([cv_ci_lo_c.loc[common_genes], ho_ci_lo_c_only.loc[common_genes]], axis=1)
                combined_ci_hi = pd.concat([cv_ci_hi_c.loc[common_genes], ho_ci_hi_c_only.loc[common_genes]], axis=1)
        else:
            combined_pred = cv_pred_c
            combined_ci_lo = cv_ci_lo_c
            combined_ci_hi = cv_ci_hi_c

        combined_mdn_tables: Dict[str, Optional[pd.DataFrame]] = {}
        for key in MDN_PARAM_KEYS:
            cv_table = cv_full.get(key)
            cv_table_c = None
            if cv_table is not None:
                cv_samples = [sample for sample in cv_pred_c.columns if sample in cv_table.columns]
                if cv_samples:
                    cv_table_c = cv_table[cv_samples]
            ho_table = raw_ho_data.get(key) if raw_ho_data is not None else None
            if cv_table_c is not None and ho_table is not None:
                mdn_genes = cv_table_c.index.intersection(ho_table.index)
                combined_mdn_tables[key] = pd.concat(
                    [cv_table_c.loc[mdn_genes], ho_table.loc[mdn_genes]],
                    axis=1,
                )
            elif cv_table_c is not None:
                combined_mdn_tables[key] = cv_table_c
            else:
                combined_mdn_tables[key] = ho_table

        cv_truth_c = canonical_truth.reindex(index=cv_pred_c.index, columns=cv_pred_c.columns)
        combined_truth = truth_pool.reindex(index=combined_pred.index, columns=combined_pred.columns)

        cohort_cfg = TDS_CV_COHORT_CONFIG[cohort_name]
        cohort_summaries: List[Dict[str, Any]] = []
        cv_summary = cohort_summary_table(
            cv_truth_c,
            cv_pred_c,
            label=f"CV ({cohort_name})",
            n_workers=n_workers,
        )
        attach_median_point_summary(
            cv_summary,
            cv_truth_c,
            {key: cv_full.get(key) for key in MDN_PARAM_KEYS},
            n_workers=n_workers,
        )
        cohort_summaries.append(cv_summary)
        all_summaries.append(cv_summary)

        if ho_pred_c is not None and len(ho_samples) >= 2:
            ho_truth_c = truth_pool.reindex(index=ho_pred_c.index, columns=ho_pred_c.columns)
            ho_summary = cohort_summary_table(
                ho_truth_c,
                ho_pred_c,
                label=f"Holdout ({cohort_name})",
                n_workers=n_workers,
            )
            attach_median_point_summary(
                ho_summary,
                ho_truth_c,
                {key: raw_ho_data.get(key) for key in MDN_PARAM_KEYS},
                n_workers=n_workers,
            )
            cohort_summaries.append(ho_summary)
            all_summaries.append(ho_summary)

        combined_summary = cohort_summary_table(
            combined_truth,
            combined_pred,
            label=f"Combined ({cohort_name})",
            n_workers=n_workers,
        )
        attach_median_point_summary(
            combined_summary,
            combined_truth,
            combined_mdn_tables,
            n_workers=n_workers,
        )
        cohort_summaries.append(combined_summary)
        all_summaries.append(combined_summary)

        _run_cv_suite(
            combined_pred,
            combined_truth,
            f"Proteus ({cohort_name})",
            cohort_out,
            ci_lo=combined_ci_lo,
            ci_hi=combined_ci_hi,
            goi=cohort_cfg["goi"],
            subtypes_df=subtypes_df,
            heatmap_gene_sets=cohort_cfg["heatmap_gene_sets"],
            gene_scatter_sets=cohort_cfg.get("gene_scatter_sets", []),
            gene_met=combined_summary["_gene_metrics"],
            sample_met=combined_summary["_sample_metrics"],
            n_workers=n_workers,
            overwrite=args.overwrite,
            scatter_ci=args.scatter_ci,
            dim_ambiguous=args.dim_ambiguous,
        )

        if cohort_name == "PC-PDX" and shortlist_sets:
            common_samples = combined_truth.columns.intersection(combined_pred.columns)
            if len(common_samples) >= 3:
                score_meta = pd.DataFrame(index=common_samples)
                if subtypes_df is not None:
                    score_meta = subtypes_df.reindex(common_samples).copy()
                if "status" not in score_meta.columns:
                    score_meta["status"] = pd.Series(sample_status).reindex(common_samples)

                truth_scores = _compute_ssgsea_score_matrix(
                    combined_truth[common_samples], shortlist_sets, min_size=3,
                )
                raw_scores = _compute_ssgsea_score_matrix(
                    combined_pred[common_samples], shortlist_sets, min_size=3,
                )
                scatter_out = ensure_dir(os.path.join(cohort_out, "ShortlistScores", "scatter_plots"))

                if "CCP.31" in truth_scores.index and "CCP.31" in raw_scores.index:
                    maybe(
                        crosscohort_score_scatter,
                        args.overwrite,
                        truth_scores.loc["CCP.31"],
                        raw_scores.loc["CCP.31"],
                        score_meta,
                        os.path.join(scatter_out, "CCP.31_raw"),
                        title="PC-PDX — CCP.31 ssGSEA (Truth vs Predicted Raw)",
                        x_label="RNA-Seq CCP.31 ssGSEA Score",
                        y_label="Predicted CCP.31 ssGSEA Score",
                        color_column="subtype",
                        legend_title="Subtype",
                    )

                has_combined_mdn = all(combined_mdn_tables.get(key) is not None for key in MDN_PARAM_KEYS)
                if has_combined_mdn and "CCP.31" in truth_scores.index:
                    print(f"    Shortlist ssGSEA MC: {cohort_name} ({len(common_samples)} samples)")
                    mc_draws = mdn_monte_carlo_sample(
                        combined_mdn_tables["p0_wide"][common_samples],
                        combined_mdn_tables["pi_gamma_wide"][common_samples],
                        combined_mdn_tables["pi_normal_wide"][common_samples],
                        combined_mdn_tables["gamma_beta_wide"][common_samples],
                        combined_mdn_tables["normal_mean_wide"][common_samples],
                        combined_mdn_tables["normal_stdev_wide"][common_samples],
                        M=args.montecarlo_draws,
                        seed=42,
                    )
                    _, _, score_ci_lo, score_ci_hi = _aggregate_ssgsea_score_matrices(
                        mc_draws, shortlist_sets, min_size=3,
                    )
                    score_interval_out = ensure_dir(os.path.join(cohort_out, "ShortlistScores"))
                    if score_ci_lo is not None:
                        score_ci_lo.to_csv(os.path.join(score_interval_out, "shortlist_score_ci_q5.tsv"), sep="\t")
                    if score_ci_hi is not None:
                        score_ci_hi.to_csv(os.path.join(score_interval_out, "shortlist_score_ci_q95.tsv"), sep="\t")
                    if (
                        score_ci_lo is not None
                        and score_ci_hi is not None
                        and "CCP.31" in raw_scores.index
                        and "CCP.31" in score_ci_lo.index
                        and "CCP.31" in score_ci_hi.index
                    ):
                        maybe(
                            crosscohort_score_scatter,
                            args.overwrite,
                            truth_scores.loc["CCP.31"],
                            raw_scores.loc["CCP.31"],
                            score_meta,
                            os.path.join(scatter_out, "CCP.31_raw_score_ci"),
                            title="PC-PDX — CCP.31 ssGSEA (Truth vs Predicted Raw, 90% Score CI)",
                            x_label="RNA-Seq CCP.31 ssGSEA Score",
                            y_label="Predicted CCP.31 ssGSEA Score",
                            color_column="subtype",
                            legend_title="Subtype",
                            pred_ci_lo=score_ci_lo.loc["CCP.31"],
                            pred_ci_hi=score_ci_hi.loc["CCP.31"],
                        )

        if raw_ho_data is not None and reliability_model is not None:
            _run_reliability_evaluation(
                raw_ho_data,
                canonical_truth,
                truth_pool,
                reliability_model,
                cohort_name,
                cohort_out,
                overwrite=args.overwrite,
            )

        tfx_dict = subtypes_df["tfx"].to_dict() if subtypes_df is not None and "tfx" in subtypes_df.columns else None
        crosscohort_data.append(
            {
                "cohort": cohort_name,
                "truth_wide": combined_truth,
                "pred_wide": combined_pred,
                "ci_lo": combined_ci_lo,
                "ci_hi": combined_ci_hi,
                "subtypes_df": subtypes_df,
                "tfx_dict": tfx_dict,
                "status": "mixed",
                **combined_mdn_tables,
            }
        )

        save_summary_tsv(cohort_summaries, os.path.join(cohort_out, "summary_metrics.tsv"))

    if all_summaries:
        print("\n" + "─" * 70)
        print_summary_table(all_summaries)
        save_summary_tsv(all_summaries, os.path.join(out_dir, "summary_metrics.tsv"))

    if len(crosscohort_data) >= 2:
        _run_collected_validation(
            crosscohort_data,
            out_dir,
            args,
            label="CrossCohort",
            cohort_order=VALIDATION_PDX_COHORTS,
            target_sets=["Targets_CRPC", "Targets_SCLC"],
            include_ne10_roc=False,
        )


def run_validation_patient(args: argparse.Namespace) -> None:
    """Validation_Patient: per-cohort and cross-cohort validation, then the bootstrap sub-analyses.

    ``CUP`` scores the carcinomas of unknown primary against matched tumor RNA and IHC,
    ``GeneArchitecture`` relates held-out accuracy to gene architecture and to human-mouse sequence similarity,
    ``SpecimenEffects`` to the blood component and the post-mortem interval of the rapid-autopsy cohorts, and
    ``LeaveCohortOut`` compares the TDS model with production models that never saw a cohort.
    """
    print("\n" + "=" * 70)
    print("  ANALYSIS GROUP: Validation_Patient")
    print("=" * 70)

    if not should_skip_section("Validation_Patient", args):
        _run_patient_validation(args)
    settings = run_settings(args)
    run_section("Validation_Patient/CUP", run_cup_analysis, cup_input_paths, settings)
    run_section("Validation_Patient/GeneArchitecture", run_gene_architecture, gene_architecture_inputs, settings)
    run_section("Validation_Patient/SpecimenEffects", run_specimen_effects, specimen_effects_inputs, settings)
    run_section("Validation_Patient/LeaveCohortOut", run_leave_cohort_out, leave_cohort_out_inputs, settings)


def _run_patient_validation(args: argparse.Namespace) -> None:
    """Validation of the TDS main model on the held-out cohorts and on held-out folds of the CV cohorts."""
    out_dir = section_results_dir("Validation_Patient")
    write_run_manifest("Validation_Patient", out_dir, args)
    cohort_data: List[Dict[str, Any]] = []

    cv_bundle = load_main_tds_cv_full(args.minimum_tfx)

    cv_full = None
    cv_pred = None
    cv_ci_lo = None
    cv_ci_hi = None
    cohort_map_cv = None
    if cv_bundle is not None:
        cv_full = cv_bundle["cv_full"]
        cohort_map_cv = cv_bundle["cohort_map"]
        cv_pred = cv_full["pred_wide"]
        cv_ci_lo = cv_full.get("ci_lo_wide")
        cv_ci_hi = cv_full.get("ci_hi_wide")

    for cohort in VALIDATION_PATIENT_HOLDOUT_COHORTS:
        print(f"\n  ── Cohort: {cohort} (holdout) ──")
        holdout_path = VALIDATION_PATIENT_HOLDOUT_PATHS.get(cohort)
        if holdout_path is None:
            raise ValueError(f"Missing required hard-coded holdout path for Validation_Patient cohort {cohort}")
        result = _run_patient_validation_cohort(
            cohort,
            holdout_path,
            out_dir,
            args,
        )
        if result is not None:
            cohort_data.append(result)

    if cv_bundle is not None and cv_full is not None and cv_pred is not None and cohort_map_cv is not None:
        for cohort in VALIDATION_PATIENT_CV_COHORTS:
            print(f"\n  ── Cohort: {cohort} (CV) ──")
            result = _run_patient_validation_cv_cohort(
                cohort,
                cv_pred,
                cv_ci_lo,
                cv_ci_hi,
                cv_full,
                cohort_map_cv,
                out_dir,
                args,
            )
            if result is not None:
                cohort_data.append(result)

    print("\n  ── Cohort: CUP (holdout, cross-cohort panels only) ──")
    cup = _load_cup_cohort()
    if cup is not None:
        cohort_data.append(cup)

    if len(cohort_data) >= 2:
        _run_collected_validation(
            cohort_data,
            out_dir,
            args,
            label="CrossCohort",
            cohort_order=[*VALIDATION_PATIENT_HOLDOUT_COHORTS, "CUP", *VALIDATION_PATIENT_CV_COHORTS],
            run_pam50_crosscohort=True,
        )
