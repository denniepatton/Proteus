"""CRPC-RA analyses: cross-cohort score scatters, phenotype panels and the CRPC-RA / CRPC-Pluvicto overlap
(treated vs untreated, paired cycle 1 vs end stage).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from analysis.analysis_utils import (
    benjamini_hochberg,
    ensure_dir,
    exact_paired_wilcoxon_pvalue,
    extract_pluvicto_patient_id,
    format_pval,
    gene_list_available,
    GENE_SET_BREAKS,
    get_gene_list,
    load_holdout_predictions_proteus_full,
    load_palette,
    load_subtypes,
    load_truth,
    MDN_DRAW_SEED,
    mdn_monte_carlo_sample,
    MIN_CORRELATION_N,
    PROJECT_ROOT,
    read_long_matrices,
    STANDARD_GENE_SETS,
)
from analysis.enrichment_utils import (
    aggregate_ssgsea_score_matrices as _aggregate_ssgsea_score_matrices,
    compute_ssgsea_score_matrix as _compute_ssgsea_score_matrix,
)
from analysis.pipeline_config import DISCOVERY_PROTEUS_PATHS
from analysis.plot_utils import add_tfx_size_legend, clinical_correlation_scatter, double_heatmap
from analysis.cohorts import load_crpc_ra_pluvicto_key, load_tds_split, load_wgs_depth
from analysis.common import (
    analysis_safe_name,
    apply_prefix_map,
    build_prefix_map,
    concatenate_prediction_bundles_by_columns,
    CROSSCOHORT_DRAW_PRIORITY,
    crosscohort_priority,
    crpc_ra_display_subtypes,
    dedupe_names_preserve_order,
    filter_prediction_bundle_to_genes,
    filter_prediction_bundle_to_samples,
    filter_wide_to_samples,
    load_filtered_subtypes_for_reference,
    maybe,
    MDN_PARAM_KEYS,
    prepare_proteus_analysis_bundle,
    require_existing_path,
    require_relative_input_path,
    results_root,
    warn_missing_input,
    write_table,
    zscore_series,
)
from analysis.differential_expression import compare_limma_designs, load_shortlist_sets, precision_weights, run_weighted_limma_suite
from analysis.paired_visits import run_paired_variants
from analysis.specimen_effects import SPECIMEN_METADATA_PATH, load_specimen_metadata
from analysis.oof_diagnostics import nice_square_ticks, truth_pred_correlation_values
from analysis.pluvicto import select_pluvicto_baseline_samples

__all__ = [
    'CRPC_RA_BOOTSTRAP_RESAMPLES',
    'CRPC_RA_COMPOSITION_ORDER',
    'CRPC_RA_METS_ANALYSIS_DIRNAME',
    'CRPC_RA_METS_EXCLUDED_SAMPLES',
    'CRPC_RA_METS_EXPRESSION_PATH',
    'CRPC_RA_METS_METADATA_PATH',
    'CRPC_RA_PERMUTATION_RESAMPLES',
    'CRPC_RA_SHORTLIST_DISPLAY',
    'build_mc_draws_from_mdn_tables',
    'compute_crpc_ra_shortlist_score_bundle',
    'crosscohort_score_scatter',
    'median_shortlist_scores_from_draws',
    'paired_change_tables',
    'pluvicto_pair_table',
    'run_crpc_ra_pluvicto_vs_untreated_analysis',
    'run_crpc_ra_pure_phenotype_heatmap',
    'run_crpc_ra_shortlist_score_scatters',
]


CRPC_RA_METS_METADATA_PATH = PROJECT_ROOT / "reference" / "CRPC-RA_METS.tsv"
CRPC_RA_METS_EXPRESSION_PATH = PROJECT_ROOT / "labels" / "CRPC-RA-METS_Log2CPMplus1.tsv"
CRPC_RA_METS_ANALYSIS_DIRNAME = "MetastasisComposition"
CRPC_RA_METS_EXCLUDED_SAMPLES: Tuple[str, ...] = (
    "18-059H1_LIVER",
    "19-045M7_R_PELVIC_LN",
    "24-016F1_SPLEEN",
)
CRPC_RA_BOOTSTRAP_RESAMPLES = 500
CRPC_RA_PERMUTATION_RESAMPLES = 2000
CRPC_RA_COMPOSITION_ORDER: Tuple[str, ...] = (
    "LN-only",
    "Bone-only",
    "Liver-containing",
    "Bone-containing",
    "Visceral non-liver",
    "Mixed",
    "Other",
)
CRPC_RA_SHORTLIST_DISPLAY: Dict[str, str] = {
    "ARG.10": "AR.10",
    "NE.10": "NE.10",
    "CCP.31": "CCP.31",
}
_CRPC_RA_PAIRED_FEATURE_DISPLAY: Dict[str, str] = {
    "TPBG": "TPBG/5T4",
}
_CRPC_RA_PLUVICTO_KEY_PATH: Path = PROJECT_ROOT / "reference" / "CRPC-RA-Pluvicto_key.tsv"
_CRPC_RA_FULL_HOLDOUT_PREDICTIONS: str = "results_holdout/BioDVN/CRPC-RA/predictions_tumor.tsv"
_CRPC_RA_PLUVICTO_TREATMENT_GENES: Tuple[str, ...] = (
    "ZNF750",
    "ADH1B",
    "KCNH6",
    "PCDHB5",
    "TOX3",
    "ELF5",
    "KCNQ2",
    "GRHL2",
    "EDN2",
    "CACNA2D1",
    "SAMD11",
    "SSTR2",
    "FSCN2",
    "LRRC31",
    "KCNG1",
    "KRT7",
    "HUNK",
    "MAP1B",
    "SMOC1",
    "RANBP3L",
    "DLL3",
    "KLK3",
)
_CRPC_RA_PLUVICTO_PAIRED_FEATURES: Tuple[str, ...] = (
    "FOLH1",
    "DLL3",
    "KLK3",
    "STEAP1",
    "INSM1",
    "KLK2",
    "ASCL1",
    "AR",
    "ARG.10",
    "NE.10",
    "CCP.31",
)
_CRPC_RA_PLUVICTO_PAIRED_RNA_FEATURES: Tuple[str, ...] = (
    "ARG.10",
    "NE.10",
    "CCP.31",
    "FOLH1",
    "AR",
    "ASCL1",
    "DLL3",
    "KLK3",
    "HES6",
    "SCG2",
    "SERPINA3",
    "STEAP1",
    "KLK2",
    "ONECUT2",
    "TPBG",
)


def _load_crpc_ra_pluvicto_key() -> pd.DataFrame:
    """Load the explicit CRPC-RA death-sample to Pluvicto C1 patient map.

    This overlap is inherently cross-cohort: the CRPC-RA side contributes the
    TAN/death sample, while the CRPC-Pluvicto side contributes the baseline C1
    sample. The key file is therefore the single source of truth for matching
    those cohorts.
    """
    require_existing_path(
        _CRPC_RA_PLUVICTO_KEY_PATH,
        description="CRPC-RA / Pluvicto overlap key",
    )
    key_df = pd.read_csv(_CRPC_RA_PLUVICTO_KEY_PATH, sep="\t").fillna("")
    pluvicto_column = None
    if "Pluvicto_ID" in key_df.columns:
        pluvicto_column = "Pluvicto_ID"
    elif "Pluvicto_ID_2" in key_df.columns:
        pluvicto_column = "Pluvicto_ID_2"

    required_columns = {"TAN_ID"}
    missing_columns = sorted(required_columns.difference(key_df.columns))
    if pluvicto_column is None:
        missing_columns.append("Pluvicto_ID|Pluvicto_ID_2")
    if missing_columns:
        raise ValueError(
            "CRPC-RA / Pluvicto overlap key is missing required columns: "
            + ", ".join(missing_columns)
        )

    key_df["TAN_ID"] = key_df["TAN_ID"].astype(str).str.strip()
    key_df[pluvicto_column] = key_df[pluvicto_column].astype(str).str.strip()
    key_df["Pluvicto_ID"] = key_df[pluvicto_column]
    key_df = key_df.loc[
        (key_df["TAN_ID"] != "") & (key_df["Pluvicto_ID"] != "")
    ].copy()
    if key_df.empty:
        raise ValueError("CRPC-RA / Pluvicto overlap key does not contain any usable TAN/Pluvicto pairs")

    duplicated_tan = key_df.loc[key_df["TAN_ID"].duplicated(), "TAN_ID"].astype(str).tolist()
    if duplicated_tan:
        raise ValueError(
            "CRPC-RA / Pluvicto overlap key has duplicate TAN_ID entries: "
            + ", ".join(duplicated_tan)
        )

    duplicated_pluvicto = key_df.loc[
        key_df["Pluvicto_ID"].duplicated(),
        "Pluvicto_ID",
    ].astype(str).tolist()
    if duplicated_pluvicto:
        raise ValueError(
            "CRPC-RA / Pluvicto overlap key has duplicate Pluvicto_ID entries: "
            + ", ".join(duplicated_pluvicto)
        )
    return key_df


def _crpc_ra_pluvicto_ctdna_overlap_key() -> pd.DataFrame:
    """Return overlap rows with ctDNA/WGS available at the CRPC-RA TAN/death timepoint."""
    key_df = _load_crpc_ra_pluvicto_key().copy()
    if "cfDNA_WGS_TAN" not in key_df.columns:
        raise ValueError("CRPC-RA / Pluvicto overlap key is missing required column: cfDNA_WGS_TAN")
    ctdna_mask = key_df["cfDNA_WGS_TAN"].astype(str).str.strip().str.upper().eq("TRUE")
    filtered = key_df.loc[ctdna_mask].copy()
    if filtered.empty:
        raise ValueError("CRPC-RA / Pluvicto overlap key does not contain any ctDNA/WGS-overlap rows")
    return filtered


def _crpc_ra_pluvicto_rnaseq_overlap_key() -> pd.DataFrame:
    """Return overlap rows the key flags as having CRPC-RA RNA-seq at the TAN/death timepoint."""
    key_df = _load_crpc_ra_pluvicto_key().copy()
    if "RNA-Seq_TAN" not in key_df.columns:
        raise ValueError("CRPC-RA / Pluvicto overlap key is missing required column: RNA-Seq_TAN")
    rnaseq_mask = key_df["RNA-Seq_TAN"].astype(str).str.strip().str.upper().eq("TRUE")
    filtered = key_df.loc[rnaseq_mask].copy()
    if filtered.empty:
        raise ValueError("CRPC-RA / Pluvicto overlap key does not contain any RNA-seq-overlap rows")
    return filtered


def _crpc_ra_pluvicto_paired_patient_ids() -> List[str]:
    """Every overlap patient with end-stage cfDNA; none is excluded for tumor fraction."""
    return _crpc_ra_pluvicto_ctdna_overlap_key()["TAN_ID"].astype(str).tolist()


def pluvicto_pair_table() -> pd.DataFrame:
    """Every patient in both CRPC-RA and CRPC-Pluvicto with what each specimen has.

    Tumor fraction and depth are joined separately for the cycle 1 and the
    end-stage library; the end-stage value never stands in for cycle 1. A
    patient is paired when both libraries have frozen-model predictions.
    """
    key = load_crpc_ra_pluvicto_key()
    training = set(load_tds_split()["Sample"])
    depth = load_wgs_depth()

    def tumor_fraction(label_name: str) -> pd.Series:
        table = load_subtypes(label_name)
        if not table.index.is_unique:
            raise ValueError(f"labels/{label_name}_TFX_Subtype.tsv lists a sample more than once.")
        return pd.to_numeric(table["tfx"], errors="coerce")

    def predicted_samples(cohort: str) -> set:
        path = require_relative_input_path(
            f"results_holdout/BioDVN/{cohort}/predictions_tumor.tsv", description=f"{cohort} frozen-model predictions",
        )
        return {str(sample) for sample in read_long_matrices(path, ["prediction_mean"])["prediction_mean"].columns}

    end_stage_tfx, c1_tfx = tumor_fraction("CRPC-RA"), tumor_fraction("Pluvicto-Combined")
    end_stage_predicted, c1_predicted = predicted_samples("CRPC-RA"), predicted_samples("CRPC-Pluvicto")
    rna_columns = set(load_truth("CRPC-RA").columns)
    rows = []
    for _, entry in key.iterrows():
        label, c1_sample = f"CRPC-RA_{entry['TAN_ID']}", entry["Pluvicto_ID"]
        row = {
            "patient": entry["TAN_ID"], "end_stage_sample": label, "c1_sample": c1_sample, "key_note": entry.get("NOTE", ""),
            "in_tds_training": label in training,
            "has_end_stage_prediction": entry["TAN_ID"] in end_stage_predicted, "has_c1_prediction": c1_sample in c1_predicted,
            "has_end_stage_rna": label in rna_columns,
            "end_stage_tfx": end_stage_tfx.get(label, np.nan), "c1_tfx": c1_tfx.get(c1_sample, np.nan),
            "end_stage_depth": depth.get(("CRPC-RA", label), np.nan), "c1_depth": depth.get(("CRPC-Pluvicto", c1_sample), np.nan),
        }
        row["delta_tfx"] = row["end_stage_tfx"] - row["c1_tfx"]
        row["delta_depth"] = row["end_stage_depth"] - row["c1_depth"]
        row["paired"] = row["has_end_stage_prediction"] and row["has_c1_prediction"]
        missing = [name for name, present in (("end-stage cfDNA prediction", row["has_end_stage_prediction"]), ("cycle 1 cfDNA prediction", row["has_c1_prediction"])) if not present]
        row["status"] = "paired" if row["paired"] else "not paired: no " + " and no ".join(missing)
        rows.append(row)
    return pd.DataFrame(rows)


def paired_change_tables(c1: pd.DataFrame, end_stage: pd.DataFrame, pairs: pd.DataFrame, genes: Sequence[str]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Within-patient change of each gene with its sensitivity to the change in tumor fraction and in depth.

    ``c1`` and ``end_stage`` are genes x samples predictions; ``pairs`` has one
    row per patient with ``c1_sample``, ``end_stage_sample``, ``delta_tfx``
    and ``delta_depth``. Returns (per-pair values, per-gene summary,
    leave-one-pair-out summary). With a handful of pairs the two sensitivity
    correlations are descriptive: they cannot separate biology from tumor
    fraction or depth, and each is reported on its own for that reason.
    """
    from scipy.stats import spearmanr

    values, summary, influence = [], [], []
    for gene in genes:
        if gene not in c1.index or gene not in end_stage.index:
            summary.append({"gene": gene, "n_pairs": 0, "status": "gene absent from predictions"})
            continue
        before = c1.loc[gene, pairs["c1_sample"]].to_numpy(dtype=float)
        after = end_stage.loc[gene, pairs["end_stage_sample"]].to_numpy(dtype=float)
        change = after - before
        values.append(pd.DataFrame({
            "gene": gene, "patient": pairs["patient"].to_numpy(), "c1_prediction": before, "end_stage_prediction": after,
            "change_end_stage_minus_c1": change, "delta_tfx": pairs["delta_tfx"].to_numpy(), "delta_depth": pairs["delta_depth"].to_numpy(),
        }))

        def describe(keep: np.ndarray) -> Dict[str, float]:
            result = {"n_pairs": int(keep.sum()), "median_change": float(np.median(change[keep])), "mean_change": float(change[keep].mean())}
            for covariate in ("delta_tfx", "delta_depth"):
                driver = pairs[covariate].to_numpy(dtype=float)[keep]
                usable = np.isfinite(driver)
                defined = usable.sum() >= 4 and np.ptp(driver[usable]) > 0 and np.ptp(change[keep][usable]) > 0
                result[f"spearman_change_vs_{covariate}"] = float(spearmanr(driver[usable], change[keep][usable]).statistic) if defined else np.nan
            return result

        everyone = np.ones(len(pairs), dtype=bool)
        summary.append({
            "gene": gene, **describe(everyone), "wilcoxon_p_exact_paired": exact_paired_wilcoxon_pvalue(before, after),
            "status": "exploratory: few pairs; tumor fraction, depth and time are confounded within patient",
        })
        for index, patient in enumerate(pairs["patient"]):
            keep = everyone.copy()
            keep[index] = False
            influence.append({"gene": gene, "left_out_patient": patient, **describe(keep)})
    summary_table = pd.DataFrame(summary)
    if "wilcoxon_p_exact_paired" in summary_table:
        summary_table["wilcoxon_q_BH"] = benjamini_hochberg(summary_table["wilcoxon_p_exact_paired"])
    return (pd.concat(values, ignore_index=True) if values else pd.DataFrame()), summary_table, pd.DataFrame(influence)


def _report_overlap_rna_flag_discrepancies(treated_truth_samples: Sequence[str]) -> None:
    """Report overlap patients whose RNA-seq flag in the key disagrees with the RNA-seq matrix.

    The matrix decides group membership; the flag is curated metadata, so a
    disagreement is something to correct in the key or the matrix, not a
    reason to move a patient between groups.
    """
    flagged = {
        _canonical_crpc_ra_sample_name(patient_id, {})
        for patient_id in _crpc_ra_pluvicto_rnaseq_overlap_key()["TAN_ID"].astype(str)
    }
    with_rna = set(treated_truth_samples)
    flagged_without_rna = sorted(flagged - with_rna)
    unflagged_with_rna = sorted(with_rna - flagged)
    if flagged_without_rna:
        print(
            "    CRPC-RA / Pluvicto overlap key: flagged RNA-Seq_TAN but absent from the CRPC-RA RNA-seq matrix "
            "(not in the treated group): " + ", ".join(flagged_without_rna)
        )
    if unflagged_with_rna:
        print(
            "    CRPC-RA / Pluvicto overlap key: in the CRPC-RA RNA-seq matrix but not flagged RNA-Seq_TAN "
            "(kept in the treated group): " + ", ".join(unflagged_with_rna)
        )


def _canonical_crpc_ra_sample_name(sample_id: Any, prefix_map: Dict[str, str]) -> str:
    sample_str = str(sample_id).strip()
    if sample_str in prefix_map:
        return str(prefix_map[sample_str])
    if sample_str.startswith("CRPC-RA_"):
        return sample_str
    return f"CRPC-RA_{sample_str}"


def _rename_crpc_ra_overlap_prediction_columns(
    bundle: Dict[str, Any],
    overlap_rows: pd.DataFrame,
    truth_prefix_map: Dict[str, str],
) -> None:
    rename_map: Dict[str, str] = {}
    for _, row in overlap_rows.iterrows():
        tan_id = str(row.get("TAN_ID", "")).strip()
        if not tan_id:
            continue
        canonical_name = _canonical_crpc_ra_sample_name(tan_id, truth_prefix_map)
        rename_map[tan_id] = canonical_name
        for column_name in ("LTBx", "MC"):
            candidate = str(row.get(column_name, "")).strip()
            if candidate:
                rename_map[candidate] = canonical_name

    if not rename_map:
        return

    for key, value in bundle.items():
        if isinstance(value, pd.DataFrame):
            renamed_columns = [rename_map.get(str(column), str(column)) for column in value.columns]
            renamed = value.copy()
            renamed.columns = pd.Index(renamed_columns)
            if renamed.columns.duplicated().any():
                renamed = renamed.loc[:, ~renamed.columns.duplicated()].copy()
            bundle[key] = renamed
        elif key == "fold_data" and isinstance(value, dict):
            for fold_bundle in value.values():
                if isinstance(fold_bundle, dict):
                    _rename_crpc_ra_overlap_prediction_columns(fold_bundle, overlap_rows, truth_prefix_map)


def _load_crpc_ra_overlap_prediction_supplement(
    sample_names: Sequence[Any],
    *,
    overlap_rows: pd.DataFrame,
    minimum_tfx: float,
    prefix_map: Dict[str, str],
) -> Tuple[Optional[Dict[str, Any]], Optional[pd.DataFrame]]:
    requested_samples = [str(sample_name) for sample_name in sample_names]
    if not requested_samples:
        return None, None

    holdout_path = require_relative_input_path(
        _CRPC_RA_FULL_HOLDOUT_PREDICTIONS,
        description="Validation_Patient CRPC-RA-Full overlap supplement predictions",
    )
    full_data = load_holdout_predictions_proteus_full(str(holdout_path))
    for key in ("pred_wide", "ci_lo_wide", "ci_hi_wide", "activity_odds_ratio_wide", "active_confidence_wide", *MDN_PARAM_KEYS):
        apply_prefix_map(full_data.get(key), prefix_map)
    _rename_crpc_ra_overlap_prediction_columns(full_data, overlap_rows, prefix_map)

    full_pred_wide = full_data.get("pred_wide")
    if full_pred_wide is None or full_pred_wide.empty:
        return None, None
    available_samples = [sample_name for sample_name in requested_samples if sample_name in full_pred_wide.columns]
    if not available_samples:
        return None, None

    supplement_subtypes = load_filtered_subtypes_for_reference(
        "CRPC-RA",
        available_samples,
        minimum_tfx=minimum_tfx,
        report_context="Validation_Patient CRPC-RA overlap supplement",
    )
    if minimum_tfx > 0.0 and supplement_subtypes is not None:
        available_samples = [sample_name for sample_name in available_samples if sample_name in supplement_subtypes.index]
    if not available_samples:
        return None, None

    filtered_data = filter_prediction_bundle_to_samples(full_data, available_samples)
    pred_wide = filtered_data.get("pred_wide")
    if pred_wide is None or pred_wide.empty:
        return None, None

    analysis_data = prepare_proteus_analysis_bundle(filtered_data)
    if supplement_subtypes is not None:
        supplement_subtypes = supplement_subtypes.reindex(analysis_data["pred_wide"].columns)
    return analysis_data, supplement_subtypes


def crosscohort_score_scatter(
    truth_scores: pd.Series,
    pred_scores: pd.Series,
    sample_meta: pd.DataFrame,
    name: str,
    *,
    title: str,
    x_label: str = "Truth ssGSEA Score",
    y_label: str = "Predicted ssGSEA Score",
    color_column: str = "cohort",
    legend_title: str = "Cohort",
    pred_ci_lo: Optional[pd.Series] = None,
    pred_ci_hi: Optional[pd.Series] = None,
    point_labels: Optional[pd.Series] = None,
    highlighted_samples: Optional[Sequence[str]] = None,
    default_marker: str = "o",
    highlighted_marker: str = "D",
    marker_note: Optional[str] = None,
    show_identity_line: bool = False,
    fit_line_color: str = "#000000",
    fixed_square_limit: Optional[float] = None,
) -> None:
    """Scatter truth-vs-predicted score values using metadata-driven coloring."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import StrMethodFormatter
    from scipy.stats import t as t_dist

    shared = truth_scores.index.intersection(pred_scores.index).intersection(sample_meta.index)
    if len(shared) < MIN_CORRELATION_N:
        return

    truth_vals = pd.to_numeric(truth_scores.loc[shared], errors="coerce")
    pred_vals = pd.to_numeric(pred_scores.loc[shared], errors="coerce")
    valid = np.isfinite(truth_vals.values) & np.isfinite(pred_vals.values)
    if int(valid.sum()) < MIN_CORRELATION_N:
        return

    shared = shared[valid]
    truth_vals = truth_vals.loc[shared]
    pred_vals = pred_vals.loc[shared]
    meta = sample_meta.loc[shared]
    ci_lo_vals = pd.to_numeric(pred_ci_lo.reindex(shared), errors="coerce") if pred_ci_lo is not None else None
    ci_hi_vals = pd.to_numeric(pred_ci_hi.reindex(shared), errors="coerce") if pred_ci_hi is not None else None
    highlighted_set = {str(sample_name) for sample_name in highlighted_samples} if highlighted_samples is not None else set()
    palette = load_palette()

    shared_samples = list(shared)
    shared_samples = sorted(
        shared_samples,
        key=lambda sample_name: (
            crosscohort_priority(meta.loc[sample_name, color_column]) if color_column in meta.columns else len(CROSSCOHORT_DRAW_PRIORITY),
            str(sample_name),
        ),
    )

    fig, ax = plt.subplots(figsize=(5.8, 5.8))
    seen_groups: Dict[str, str] = {}
    for sample in shared_samples:
        group_name = str(meta.loc[sample, color_column]) if color_column in meta.columns else "Unknown"
        tfx_val = pd.to_numeric(pd.Series([meta.loc[sample, "tfx"]]), errors="coerce").iloc[0] \
            if "tfx" in meta.columns else np.nan
        color = palette.get(group_name, "#999999")
        sample_key = str(sample)
        status_text = str(meta.loc[sample, "status"]).strip().lower() if "status" in meta.columns else ""
        if status_text in {"validation", "cv", "oof"}:
            marker = "o"
        elif status_text == "holdout":
            marker = "D"
        else:
            marker = default_marker
        is_highlighted = sample_key in highlighted_set
        size = max(40.0, 260.0 * float(tfx_val)) if np.isfinite(tfx_val) else 60.0
        if ci_lo_vals is not None and ci_hi_vals is not None:
            ci_lo_val = ci_lo_vals.loc[sample]
            ci_hi_val = ci_hi_vals.loc[sample]
            if np.isfinite(ci_lo_val) and np.isfinite(ci_hi_val):
                y_value = float(pred_vals.loc[sample])
                ax.errorbar(
                    float(truth_vals.loc[sample]),
                    y_value,
                    yerr=np.array([[max(0.0, y_value - float(ci_lo_val))], [max(0.0, float(ci_hi_val) - y_value)]]),
                    fmt="none",
                    ecolor=color,
                    elinewidth=0.9,
                    alpha=0.35,
                    capsize=1.8,
                    zorder=1,
                )
        ax.scatter(
            float(truth_vals.loc[sample]),
            float(pred_vals.loc[sample]),
            s=size,
            c=color,
            marker=marker,
            edgecolors="black",
            linewidths=0.9 if is_highlighted else 0.5,
            alpha=0.78,
            zorder=4 if is_highlighted else 3,
        )
        if point_labels is not None and sample in point_labels.index:
            label_text = str(point_labels.loc[sample])
            if label_text:
                ax.text(
                    float(truth_vals.loc[sample]),
                    float(pred_vals.loc[sample]),
                    label_text,
                    fontsize=6,
                    alpha=0.82,
                    ha="left",
                    va="bottom",
                    clip_on=False,
                )
        seen_groups[group_name] = color

    # One range for both axes, fitted to everything drawn (points and interval whiskers), so the
    # panel is square and no wider than its data; the fit line then spans exactly that range.
    drawn = [truth_vals.to_numpy(dtype=np.float64), pred_vals.to_numpy(dtype=np.float64)]
    for whiskers in (ci_lo_vals, ci_hi_vals):
        if whiskers is not None:
            drawn.append(whiskers.to_numpy(dtype=np.float64))
    drawn_values = np.concatenate(drawn)
    drawn_values = drawn_values[np.isfinite(drawn_values)]
    lo, hi = float(drawn_values.min()), float(drawn_values.max())
    pad = 0.06 * max(hi - lo, 1e-6)
    axis_lo = lo - pad
    axis_hi = hi + pad
    if fixed_square_limit is not None:
        fixed_limit = float(fixed_square_limit)
        if not np.isfinite(fixed_limit) or fixed_limit <= 0.0:
            raise ValueError(f"fixed_square_limit must be positive and finite, not {fixed_square_limit!r}")
        axis_lo, axis_hi = -fixed_limit, fixed_limit
        shared_ticks = np.arange(-fixed_limit, fixed_limit + 1e-9, 1.0)
    else:
        shared_ticks = nice_square_ticks(axis_lo, axis_hi)
        shared_ticks = shared_ticks[(shared_ticks >= axis_lo) & (shared_ticks <= axis_hi)]

    if show_identity_line:
        ax.plot([axis_lo, axis_hi], [axis_lo, axis_hi], ls="--", color="#BBBBBB", lw=1.2)

    n_corr, r_p, p_p, r_s, p_s = truth_pred_correlation_values(
        truth_vals.values,
        pred_vals.values,
    )
    can_fit = (
        n_corr >= MIN_CORRELATION_N
        and np.isfinite(r_p)
        and float(np.ptp(truth_vals.values)) > 0.0
        and float(np.ptp(pred_vals.values)) > 0.0
    )
    if can_fit:
        coeffs = np.polyfit(truth_vals.values, pred_vals.values, 1)
        x_line = np.linspace(axis_lo, axis_hi, 100)
        fit_fn = np.poly1d(coeffs)
        y_line = fit_fn(x_line)
        ax.plot(x_line, y_line, color=fit_line_color, lw=1.5, alpha=0.9, zorder=2)

        n_fit = int(len(truth_vals))
        if n_fit > 3:
            x_vals = truth_vals.values.astype(np.float64)
            y_vals = pred_vals.values.astype(np.float64)
            residuals = y_vals - fit_fn(x_vals)
            s_err = np.sqrt(np.sum(residuals ** 2) / (n_fit - 2))
            mean_x = float(np.mean(x_vals))
            sxx = float(np.sum((x_vals - mean_x) ** 2))
            if sxx > 0.0 and np.isfinite(s_err):
                t_val = float(t_dist.ppf(0.975, n_fit - 2))
                ci = t_val * s_err * np.sqrt(1.0 / n_fit + (x_line - mean_x) ** 2 / sxx)
                ax.fill_between(
                    x_line,
                    y_line - ci,
                    y_line + ci,
                    color="#9E9E9E",
                    alpha=0.22,
                    zorder=1,
                )

    ax.set_xlim(axis_lo, axis_hi)
    ax.set_ylim(axis_lo, axis_hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks(shared_ticks)
    ax.set_yticks(shared_ticks)
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))

    if n_corr >= MIN_CORRELATION_N and np.isfinite(r_p) and np.isfinite(r_s):
        metric_text = (
            f"Pearson r = {r_p:.3f}  ({format_pval(p_p)})\n"
            f"Spearman ρ = {r_s:.3f}  ({format_pval(p_s)})\n"
            f"n = {n_corr}"
        )
    elif n_corr >= MIN_CORRELATION_N and r_p == 0.0 and r_s == 0.0:
        metric_text = (
            "Pearson r = 0.000  (p=NA)\n"
            "Spearman ρ = 0.000  (p=NA)\n"
            f"n = {n_corr}"
        )
    else:
        metric_text = f"Pearson r = NA\nSpearman ρ = NA\nn = {n_corr}"
    handles = [
        plt.Line2D(
            [0], [0], marker="o", color="w", label=group_name,
            markerfacecolor=color, markeredgecolor="black", markersize=8,
        )
        for group_name, color in sorted(
            seen_groups.items(),
            key=lambda item: (crosscohort_priority(item[0]), str(item[0])),
        )
    ]
    group_legend = None
    if handles:
        group_legend = ax.legend(handles=handles, title=legend_title, bbox_to_anchor=(1.02, 1.0),
                                 loc="upper left", fontsize=8)
    tfx_legend = None
    if "tfx" in meta.columns:
        tfx_legend = add_tfx_size_legend(ax, meta["tfx"], bbox_to_anchor=(1.18, 0.28))
    if group_legend is not None and tfx_legend is not None:
        ax.add_artist(group_legend)
    ax.set_xlabel(x_label, fontsize=11)
    ax.set_ylabel(y_label, fontsize=11)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_box_aspect(1)

    fig.subplots_adjust(right=0.69)
    # The statistics sit directly under the group legend, whatever its number of entries.
    text_x, text_y = 0.72, 0.72
    if group_legend is not None:
        fig.canvas.draw()
        legend_box = group_legend.get_window_extent().transformed(fig.transFigure.inverted())
        text_x, text_y = legend_box.x0, legend_box.y0 - 0.015
    fig.text(
        text_x,
        text_y,
        metric_text,
        ha="left",
        va="top",
        fontsize=8,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85),
    )
    if marker_note:
        fig.text(0.72, 0.20, marker_note, ha="left", va="bottom", fontsize=8)

    fig.savefig(f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def _crpc_ra_feature_y_label(feature_name: str, *, predicted: bool) -> str:
    display_name = CRPC_RA_SHORTLIST_DISPLAY.get(
        feature_name,
        _CRPC_RA_PAIRED_FEATURE_DISPLAY.get(feature_name, feature_name),
    )
    if feature_name in CRPC_RA_SHORTLIST_DISPLAY:
        if predicted:
            return f"Predicted {display_name} ssGSEA score"
        return f"{display_name} ssGSEA score"
    if predicted:
        return "Predicted expression (log2CPM+1)"
    return "Expression (log2CPM+1)"


def _crpc_ra_feature_display_name(feature_name: str) -> str:
    return CRPC_RA_SHORTLIST_DISPLAY.get(
        feature_name,
        _CRPC_RA_PAIRED_FEATURE_DISPLAY.get(feature_name, feature_name),
    )


def _compute_shortlist_scores_for_matrix(
    expr_wide: pd.DataFrame,
    sample_names: Optional[Sequence[Any]] = None,
) -> pd.DataFrame:
    """Compute shortlist ssGSEA scores for the selected samples."""
    shortlist_sets = load_shortlist_sets()
    if not shortlist_sets:
        return pd.DataFrame()

    selected_samples = list(expr_wide.columns) if sample_names is None else [
        sample_name for sample_name in sample_names if sample_name in expr_wide.columns
    ]
    if not selected_samples:
        return pd.DataFrame()
    return _compute_ssgsea_score_matrix(expr_wide[selected_samples], shortlist_sets, min_size=3)


def build_mc_draws_from_mdn_tables(
    mdn_tables: Dict[str, Any],
    sample_columns: Sequence[Any],
    *,
    n_draws: int,
    seed: int = MDN_DRAW_SEED,
) -> Optional[List[pd.DataFrame]]:
    """Draw Monte Carlo expression matrices for the given samples from stored MDN params."""
    if not all(mdn_tables.get(key) is not None for key in MDN_PARAM_KEYS):
        return None
    cols = [col for col in sample_columns if col in mdn_tables["p0_wide"].columns]
    if not cols:
        return None
    return mdn_monte_carlo_sample(
        mdn_tables["p0_wide"][cols],
        mdn_tables["pi_gamma_wide"][cols],
        mdn_tables["pi_normal_wide"][cols],
        mdn_tables["gamma_beta_wide"][cols],
        mdn_tables["normal_mean_wide"][cols],
        mdn_tables["normal_stdev_wide"][cols],
        M=n_draws,
        seed=seed,
    )


def median_shortlist_scores_from_draws(
    draws: Optional[List[pd.DataFrame]],
    sample_names: Sequence[Any],
    *,
    genes: Optional[Sequence[Any]] = None,
) -> pd.DataFrame:
    """Median-of-draws shortlist ssGSEA score matrix (sets x samples).

    The median (q50) across draws is the quantile-consistent
    full-distribution-aware companion to the raw prediction-mean scores. When
    ``genes`` is supplied the draws are restricted to that gene universe so the
    ssGSEA ranking matches a gene-restricted raw computation.
    """
    if not draws:
        return pd.DataFrame()
    shortlist_sets = load_shortlist_sets()
    if not shortlist_sets:
        return pd.DataFrame()
    wanted = {str(sample_name) for sample_name in sample_names}
    gene_index = pd.Index(genes) if genes is not None else None
    sub_draws: List[pd.DataFrame] = []
    for draw in draws:
        restricted = draw if gene_index is None else draw.loc[draw.index.intersection(gene_index)]
        restricted = restricted[[col for col in restricted.columns if str(col) in wanted]]
        if not restricted.empty:
            sub_draws.append(restricted)
    if not sub_draws:
        return pd.DataFrame()
    _, median_scores, _, _ = _aggregate_ssgsea_score_matrices(sub_draws, shortlist_sets, min_size=3)
    return median_scores if median_scores is not None else pd.DataFrame()


def compute_crpc_ra_shortlist_score_bundle(
    truth_wide: pd.DataFrame,
    pred_wide: pd.DataFrame,
    *,
    pred_draws: Optional[List[pd.DataFrame]] = None,
) -> Dict[str, Any]:
    """Compute the aligned CRPC-RA truth/pred shortlist score matrices once."""
    common_samples = truth_wide.columns.intersection(pred_wide.columns)
    return {
        "common_samples": common_samples,
        "truth_scores": _compute_shortlist_scores_for_matrix(truth_wide, common_samples),
        "pred_scores": _compute_shortlist_scores_for_matrix(pred_wide, common_samples),
        "pred_scores_median": median_shortlist_scores_from_draws(pred_draws, common_samples),
    }


def _extract_expression_or_score_series(
    expr_wide: pd.DataFrame,
    score_wide: Optional[pd.DataFrame],
    feature_name: str,
    sample_names: Sequence[Any],
) -> pd.Series:
    """Return one aligned gene-expression or score series."""
    sample_index = pd.Index([str(sample_name) for sample_name in sample_names])
    if feature_name in expr_wide.index:
        series = pd.to_numeric(expr_wide.loc[feature_name].reindex(sample_index), errors="coerce")
    elif score_wide is not None and feature_name in score_wide.index:
        series = pd.to_numeric(score_wide.loc[feature_name].reindex(sample_index), errors="coerce")
    else:
        return pd.Series(dtype=float)
    series.index = sample_index
    return series.astype(float)


_CRPC_RA_BOXPLOT_R_BRIDGE: Optional[Tuple[Any, Any, Any]] = None


def _load_crpc_ra_boxplot_r_bridge() -> Tuple[Any, Any, Any]:
    """Load and initialize the R bridge for CRPC-RA publication boxplots."""
    global _CRPC_RA_BOXPLOT_R_BRIDGE
    if _CRPC_RA_BOXPLOT_R_BRIDGE is not None:
        return _CRPC_RA_BOXPLOT_R_BRIDGE

    import rpy2.robjects as ro
    from rpy2.robjects import pandas2ri
    from rpy2.robjects.conversion import localconverter

    ro.r(
        """
                suppressPackageStartupMessages({
                    library(ggplot2)
                })

                render_crpc_boxplot_publication <- function(
                    df_plot,
                    y_var,
                    y_label,
                    out_pdf,
                    group_order,
                    label_vec,
                    color_vec,
                    fill_vec,
                    title_text,
                    bracket_df,
                    extra_text,
                    width_in,
                    height_in
                ) {
                    df_sub <- df_plot[!is.na(df_plot[[y_var]]), , drop = FALSE]
                    if (nrow(df_sub) < 3) {
                        p_empty <- ggplot() + theme_void()
                        grDevices::pdf(out_pdf, width = width_in, height = height_in, useDingbats = FALSE)
                        print(p_empty)
                        grDevices::dev.off()
                        return(invisible(NULL))
                    }

                    display_levels <- as.character(group_order)
                    df_sub$group_display <- factor(as.character(df_sub$group), levels = display_levels)
                    df_sub <- df_sub[!is.na(df_sub$group_display), , drop = FALSE]
                    df_sub$x_pos <- match(as.character(df_sub$group_display), display_levels)
                    if (nrow(df_sub) < 3) {
                        p_empty <- ggplot() + theme_void()
                        grDevices::pdf(out_pdf, width = width_in, height = height_in, useDingbats = FALSE)
                        print(p_empty)
                        grDevices::dev.off()
                        return(invisible(NULL))
                    }

                    display_colors <- stats::setNames(as.character(color_vec), as.character(label_vec))
                    display_fills <- stats::setNames(as.character(fill_vec), as.character(label_vec))

                    y_vals <- df_sub[[y_var]]
                    y_data_lo <- min(y_vals, na.rm = TRUE)
                    y_data_hi <- max(y_vals, na.rm = TRUE)
                    if (!all(is.finite(c(y_data_lo, y_data_hi))) || y_data_lo >= y_data_hi) {
                        y_data_lo <- -1
                        y_data_hi <- 1
                    }
                    y_span <- max(y_data_hi - y_data_lo, 0.5)

                    caption_lines <- character(0)
                    if (!is.null(extra_text) && nzchar(as.character(extra_text))) {
                        caption_lines <- c(caption_lines, as.character(extra_text))
                    }
                    if (!is.null(bracket_df) && nrow(bracket_df) > 0) {
                        bracket_df <- bracket_df[order(bracket_df$row), , drop = FALSE]
                        pval_lines <- character(0)
                        for (ii in seq_len(nrow(bracket_df))) {
                            g1 <- as.character(bracket_df$group1[ii])
                            g2 <- as.character(bracket_df$group2[ii])
                            lbl <- as.character(bracket_df$label[ii])
                            if (nzchar(g1) && nzchar(g2) && nzchar(lbl)) {
                                pval_lines <- c(pval_lines, paste0(g1, " vs ", g2, ": ", lbl))
                            }
                        }
                        if (length(pval_lines) > 0) {
                            caption_lines <- c(caption_lines, pval_lines)
                        }
                    }
                    if (length(caption_lines) > 0) {
                        # Wrap captions to the actual device width so text never clips on the right.
                        wrap_width <- max(16L, as.integer(floor((as.numeric(width_in) - 0.20) * 16.0)))
                        wrapped_lines <- unlist(lapply(caption_lines, function(line_text) {
                            strwrap(
                                as.character(line_text),
                                width = wrap_width,
                                simplify = FALSE,
                                exdent = 2
                            )[[1]]
                        }))
                        caption_text <- if (length(wrapped_lines) > 0) paste(wrapped_lines, collapse = "\n") else NULL
                    } else {
                        caption_text <- NULL
                    }
                    caption_line_count <- if (!is.null(caption_text) && nzchar(caption_text)) {
                        length(strsplit(caption_text, "\n", fixed = TRUE)[[1]])
                    } else {
                        0L
                    }
                    # Keep panel geometry unchanged and grow only the full device when caption text is long.
                    height_out <- as.numeric(height_in)
                    if (caption_line_count > 0L) {
                        height_out <- height_out + 0.10 + (as.numeric(caption_line_count) * 0.12)
                    }
                    x_side_gap <- 0.06
                    x_min <- 0.5 - x_side_gap
                    x_max <- length(display_levels) + 0.5 + x_side_gap

                    p <- ggplot(
                        df_sub,
                        aes(x = x_pos, y = .data[[y_var]], fill = group_display, color = group_display)
                    ) +
                        geom_boxplot(
                            width = 0.94,
                            outlier.shape = NA,
                            linewidth = 0.35,
                            alpha = 0.72
                        ) +
                        geom_jitter(
                            position = position_jitter(width = 0.045, seed = 42),
                            size = 1.35,
                            alpha = 0.78,
                            shape = 16
                        ) +
                        scale_fill_manual(values = display_fills) +
                        scale_color_manual(values = display_colors) +
                        scale_x_continuous(
                            breaks = seq_along(display_levels),
                            labels = display_levels,
                            limits = c(x_min, x_max),
                            expand = expansion(add = c(0, 0))
                        ) +
                        labs(
                            x = NULL,
                            y = y_label,
                            title = title_text,
                            caption = caption_text
                        ) +
                        theme_minimal(base_size = 7, base_family = "Helvetica") %+replace%
                        theme(
                            plot.title = element_text(size = 8, face = "bold", hjust = 0.5, margin = margin(b = 2)),
                            plot.caption = element_text(size = 5.5, face = "italic", hjust = 0, color = "black", margin = margin(t = 3)),
                            plot.caption.position = "plot",
                            axis.title.y = element_text(size = 6, face = "bold", angle = 90, margin = margin(r = 2)),
                            axis.text.x = element_text(size = 6, face = "bold", color = unname(display_colors[display_levels])),
                            axis.text.y = element_text(size = 6, face = "bold", color = "black"),
                            axis.line = element_line(color = "black", linewidth = 0.6),
                            axis.ticks = element_line(color = "black", linewidth = 0.5),
                            axis.ticks.length = unit(1.5, "pt"),
                            panel.grid.major = element_blank(),
                            panel.grid.minor = element_blank(),
                            legend.position = "none",
                            plot.margin = margin(2, 4, 2, 4),
                            aspect.ratio = 2
                        )

                    y_plot_lo <- y_data_lo - 0.06 * y_span
                    y_plot_hi <- y_data_hi + 0.06 * y_span
                    p <- p + scale_y_continuous(
                        limits = c(y_plot_lo, y_plot_hi),
                        expand = expansion(mult = c(0.02, 0.02))
                    )

                    grDevices::pdf(out_pdf, width = width_in, height = height_out, useDingbats = FALSE)
                    print(p)
                    grDevices::dev.off()
                    invisible(NULL)
                }
                """
    )
    _CRPC_RA_BOXPLOT_R_BRIDGE = (ro, pandas2ri, localconverter)
    return _CRPC_RA_BOXPLOT_R_BRIDGE


def _render_crpc_ra_boxplot_r(
    df_plot: pd.DataFrame,
    out_path: str,
    *,
    title: str,
    y_label: str,
    group_order: Sequence[str],
    group_colors: Dict[str, str],
    brackets: Sequence[Tuple[str, str, str]],
    extra_text: Optional[str] = None,
    width_in: float = 3.2,
    height_in: float = 3.2,
) -> None:
    """Render one publication boxplot in R/ggplot using the shared bridge."""
    if df_plot.empty:
        return
    ro, pandas2ri, localconverter = _load_crpc_ra_boxplot_r_bridge()
    converter = ro.default_converter + pandas2ri.converter

    labels = [str(label) for label in group_order]
    color_values = [str(group_colors[label]) for label in labels]
    fill_values = [_lighten_hex_color(str(group_colors[label]), factor=0.55) for label in labels]
    bracket_rows: List[Dict[str, Any]] = []
    for idx, (group_1, group_2, label) in enumerate(brackets, start=1):
        bracket_rows.append(
            {
                "group1": str(group_1),
                "group2": str(group_2),
                "label": str(label),
                "row": idx,
            }
        )
    bracket_df = pd.DataFrame(bracket_rows, columns=["group1", "group2", "label", "row"])
    extra_label = "" if extra_text is None else str(extra_text)

    local_df = df_plot.copy()
    local_df["group"] = local_df["group"].astype(str)
    local_df["value"] = pd.to_numeric(local_df["value"], errors="coerce")
    local_df = local_df.dropna(subset=["group", "value"])
    if local_df.empty:
        return

    with localconverter(converter):
        ro.globalenv["render_crpc_boxplot_publication"](
            ro.conversion.get_conversion().py2rpy(local_df),
            "value",
            y_label,
            f"{out_path}.pdf",
            ro.StrVector(labels),
            ro.StrVector(labels),
            ro.StrVector(color_values),
            ro.StrVector(fill_values),
            str(title),
            ro.conversion.get_conversion().py2rpy(bracket_df),
            extra_label,
            float(width_in),
            float(height_in),
        )


def _lighten_hex_color(hex_color: str, factor: float = 0.55) -> str:
    """Lighten a hex color toward white by the requested factor."""
    color = str(hex_color).strip().lstrip("#")
    if len(color) != 6:
        return f"#{color}" if color else "#D3D3D3"
    try:
        red = int(color[0:2], 16)
        green = int(color[2:4], 16)
        blue = int(color[4:6], 16)
    except ValueError:
        return f"#{color}"
    factor_clamped = min(max(float(factor), 0.0), 1.0)
    red_out = int(round(red + (255 - red) * factor_clamped))
    green_out = int(round(green + (255 - green) * factor_clamped))
    blue_out = int(round(blue + (255 - blue) * factor_clamped))
    return f"#{red_out:02X}{green_out:02X}{blue_out:02X}"


def _plot_crpc_ra_group_violin(
    group_df: pd.DataFrame,
    out_path: str,
    *,
    title: str,
    y_label: str,
) -> None:
    """Plot a two-group publication boxplot via R/ggplot."""
    from scipy.stats import mannwhitneyu

    if not {"group", "value"}.issubset(group_df.columns):
        return
    working = group_df.copy()
    working["group"] = working["group"].astype(str)
    working["value"] = pd.to_numeric(working["value"], errors="coerce")
    working = working.dropna(subset=["group", "value"])
    group_order = [
        group_name
        for group_name in ["Untreated", "Pluvicto-Treated"]
        if group_name in set(working["group"])
    ]
    if len(group_order) < 2:
        return

    grouped = [
        working.loc[working["group"] == group_name, "value"].astype(float).values
        for group_name in group_order
    ]
    if any(len(values) == 0 for values in grouped):
        return

    p_value = float(mannwhitneyu(grouped[0], grouped[1], alternative="two-sided").pvalue)
    bracket_label = "ns" if p_value >= 0.05 else format_pval(p_value)
    _render_crpc_ra_boxplot_r(
        working.loc[working["group"].isin(group_order), ["group", "value"]],
        out_path,
        title=title,
        y_label=y_label,
        group_order=group_order,
        group_colors={
            "Untreated": "#D3D3D3",
            "Pluvicto-Treated": "#2F4F4F",
        },
        brackets=[("Untreated", "Pluvicto-Treated", bracket_label)],
        width_in=1.45,
        height_in=1.65,
    )


def _paired_wilcoxon_label(values_a: np.ndarray, values_b: np.ndarray) -> str:
    if len(values_a) < 2 or len(values_b) < 2:
        return "n/a"
    p_value = exact_paired_wilcoxon_pvalue(values_a, values_b)
    return "ns" if p_value >= 0.05 else format_pval(p_value)


def _plot_crpc_ra_paired_violin(
    paired_df: pd.DataFrame,
    out_path: str,
    *,
    title: str,
    y_label: str,
) -> None:
    """Plot paired C1-versus-PT publication boxplots via R/ggplot."""
    if not {"patient_id", "visit", "value"}.issubset(paired_df.columns):
        return
    working = paired_df.copy()
    working["patient_id"] = working["patient_id"].astype(str)
    working["visit"] = working["visit"].astype(str)
    working["value"] = pd.to_numeric(working["value"], errors="coerce")
    working = working.dropna(subset=["patient_id", "visit", "value"])
    visit_order = ["C1", "Death"]
    wide = (
        working.pivot_table(index="patient_id", columns="visit", values="value", aggfunc="first")
        .reindex(columns=visit_order)
        .dropna()
    )
    if wide.empty:
        return

    c1_values = wide["C1"].astype(float).values
    pt_values = wide["Death"].astype(float).values
    plot_df = pd.DataFrame(
        {
            "group": (["C1"] * len(c1_values)) + (["PT"] * len(pt_values)),
            "value": np.concatenate([c1_values, pt_values]),
        }
    )
    bracket_label = _paired_wilcoxon_label(c1_values, pt_values)
    _render_crpc_ra_boxplot_r(
        plot_df,
        out_path,
        title=title,
        y_label=y_label,
        group_order=["C1", "PT"],
        group_colors={
            "C1": "#006D77",
            "PT": "#D31F11",
        },
        brackets=[("C1", "PT", bracket_label)],
        extra_text=f"Exact paired Wilcoxon; n = {len(wide)}",
        width_in=1.45,
        height_in=1.65,
    )


def _plot_crpc_ra_paired_with_arpc_nepc_box(
    paired_df: pd.DataFrame,
    arpc_values: pd.Series,
    nepc_values: pd.Series,
    out_path: str,
    *,
    title: str,
    y_label: str,
) -> None:
    """Plot paired C1/PT box plots plus pure-ARPC and pure-NEPC reference boxes."""
    from scipy.stats import mannwhitneyu

    if not {"patient_id", "visit", "value"}.issubset(paired_df.columns):
        return
    working = paired_df.copy()
    working["patient_id"] = working["patient_id"].astype(str)
    working["visit"] = working["visit"].astype(str)
    working["value"] = pd.to_numeric(working["value"], errors="coerce")
    working = working.dropna(subset=["patient_id", "visit", "value"])
    visit_order = ["C1", "Death"]
    wide = (
        working.pivot_table(index="patient_id", columns="visit", values="value", aggfunc="first")
        .reindex(columns=visit_order)
        .dropna()
    )
    arpc_series = pd.to_numeric(arpc_values, errors="coerce").dropna().astype(float)
    nepc_series = pd.to_numeric(nepc_values, errors="coerce").dropna().astype(float)
    if wide.empty or arpc_series.empty or nepc_series.empty:
        return

    c1_values = wide["C1"].astype(float).values
    pt_values = wide["Death"].astype(float).values
    arpc_only_values = arpc_series.values.astype(float)
    nepc_only_values = nepc_series.values.astype(float)

    def _pairwise_mwu_label(values_a: np.ndarray, values_b: np.ndarray) -> str:
        if len(values_a) < 2 or len(values_b) < 2:
            return "n/a"
        try:
            p_value = float(mannwhitneyu(values_a, values_b, alternative="two-sided").pvalue)
        except ValueError:
            return "n/a"
        if not np.isfinite(p_value):
            return "n/a"
        return "ns" if p_value >= 0.05 else format_pval(p_value)

    def _summary_line(label: str, values: np.ndarray) -> str:
        if values.size == 0:
            return f"{label}: median=NA, IQR=NA"
        quartiles = np.percentile(values, [25.0, 50.0, 75.0])
        q1, median, q3 = float(quartiles[0]), float(quartiles[1]), float(quartiles[2])
        return f"{label}: median={median:.3f}, IQR=[{q1:.3f}, {q3:.3f}]"

    p_c1_pt = _paired_wilcoxon_label(c1_values, pt_values)
    p_pt_arpc = _pairwise_mwu_label(pt_values, arpc_only_values)
    p_pt_nepc = _pairwise_mwu_label(pt_values, nepc_only_values)
    p_arpc_nepc = _pairwise_mwu_label(arpc_only_values, nepc_only_values)

    plot_df = pd.DataFrame(
        {
            "group": (
                (["C1"] * len(c1_values))
                + (["PT"] * len(pt_values))
                + (["ARPC"] * len(arpc_only_values))
                + (["NEPC"] * len(nepc_only_values))
            ),
            "value": np.concatenate([c1_values, pt_values, arpc_only_values, nepc_only_values]),
        }
    )
    palette = load_palette()
    _render_crpc_ra_boxplot_r(
        plot_df,
        out_path,
        title=title,
        y_label=y_label,
        group_order=["C1", "PT", "ARPC", "NEPC"],
        group_colors={
            "C1": "#006D77",
            "PT": "#D31F11",
            "ARPC": palette.get("ARPC", "#0077BB"),
            "NEPC": palette.get("NEPC", "#EE7733"),
        },
        brackets=[],
        extra_text=(
            f"n: pairs={len(wide)}, (PT)ARPC={len(arpc_series)}, (PT)NEPC={len(nepc_series)}\n"
            f"p: C1-PT {p_c1_pt} (exact paired Wilcoxon); other contrasts MWU\n"
            f"PT-ARPC {p_pt_arpc}; PT-NEPC {p_pt_nepc}; ARPC-NEPC {p_arpc_nepc}\n"
            f"{_summary_line('C1', c1_values)} | {_summary_line('PT', pt_values)} | "
            f"{_summary_line('ARPC', arpc_only_values)} | {_summary_line('NEPC', nepc_only_values)}"
        ),
        width_in=2.05,
        height_in=1.85,
    )


def _plot_crpc_ra_paired_with_reference_box(
    paired_df: pd.DataFrame,
    reference_values: pd.Series,
    out_path: str,
    *,
    title: str,
    y_label: str,
    reference_label: str,
    reference_annotation_label: str,
    reference_color: str,
) -> None:
    """Plot paired C1/PT plus reference publication boxplots via R/ggplot."""
    if not {"patient_id", "visit", "value"}.issubset(paired_df.columns):
        return
    working = paired_df.copy()
    working["patient_id"] = working["patient_id"].astype(str)
    working["visit"] = working["visit"].astype(str)
    working["value"] = pd.to_numeric(working["value"], errors="coerce")
    working = working.dropna(subset=["patient_id", "visit", "value"])
    visit_order = ["C1", "Death"]
    wide = (
        working.pivot_table(index="patient_id", columns="visit", values="value", aggfunc="first")
        .reindex(columns=visit_order)
        .dropna()
    )
    reference_series = pd.to_numeric(reference_values, errors="coerce").astype(float)
    reference_series.index = reference_series.index.astype(str)
    reference_series = reference_series.reindex(wide.index).dropna()
    wide = wide.reindex(reference_series.index)
    if wide.empty or reference_series.empty:
        return

    c1_values = wide["C1"].astype(float).values
    pt_values = wide["Death"].astype(float).values
    ref_values = reference_series.values.astype(float)

    # All pairwise exact Wilcoxon comparisons, ordered shortest-span first so the
    # bracket-stacking in R draws the widest span (C1 vs reference) on top.
    brackets: List[Tuple[str, str, str]] = [
        ("C1", "PT", _paired_wilcoxon_label(c1_values, pt_values)),
        ("PT", reference_label, _paired_wilcoxon_label(pt_values, ref_values)),
        ("C1", reference_label, _paired_wilcoxon_label(c1_values, ref_values)),
    ]

    plot_df = pd.DataFrame(
        {
            "group": (
                (["C1"] * len(c1_values))
                + (["PT"] * len(pt_values))
                + ([reference_label] * len(ref_values))
            ),
            "value": np.concatenate([c1_values, pt_values, ref_values]),
        }
    )
    _render_crpc_ra_boxplot_r(
        plot_df,
        out_path,
        title=title,
        y_label=y_label,
        group_order=["C1", "PT", reference_label],
        group_colors={
            "C1": "#006D77",
            "PT": "#D31F11",
            reference_label: reference_color,
        },
        brackets=brackets,
        extra_text=(
            "Exact paired Wilcoxon (nominal p)\n"
            f"n triplets = {len(wide)}; n {reference_annotation_label} = {len(reference_series)}"
        ),
        width_in=1.75,
        height_in=1.75,
    )


def _load_crpc_ra_pluvicto_overlap_bundle(
    *,
    minimum_tfx: float,
) -> Optional[Dict[str, Any]]:
    """Load the Pluvicto C1 overlap bundle used by CRPC-RA paired analyses."""
    pluvicto_path = require_relative_input_path(
        DISCOVERY_PROTEUS_PATHS.get("CRPC-Pluvicto"),
        description="Validation_Patient CRPC-Pluvicto overlap predictions",
    )
    full_data = load_holdout_predictions_proteus_full(str(pluvicto_path))
    pred_wide = full_data.get("pred_wide")
    if pred_wide is None or pred_wide.empty:
        print("    [skip] CRPC-RA Pluvicto overlap: no Pluvicto prediction matrix available")
        return None

    overlap_key = _load_crpc_ra_pluvicto_key()
    baseline_samples = select_pluvicto_baseline_samples(pred_wide.columns)
    pluvicto_patient_to_sample: Dict[str, str] = {}
    for sample_name in baseline_samples:
        patient_id = extract_pluvicto_patient_id(str(sample_name))
        if patient_id not in pluvicto_patient_to_sample:
            pluvicto_patient_to_sample[patient_id] = str(sample_name)
    baseline_sample_set = {str(sample_name) for sample_name in baseline_samples}

    patient_to_sample: Dict[str, str] = {}
    for _, row in overlap_key.iterrows():
        tan_id = str(row["TAN_ID"])
        pluvicto_overlap_id = str(row["Pluvicto_ID"])
        c1_sample = None
        if pluvicto_overlap_id in baseline_sample_set:
            c1_sample = pluvicto_overlap_id
        else:
            c1_sample = pluvicto_patient_to_sample.get(pluvicto_overlap_id)
        if c1_sample is not None:
            patient_to_sample[tan_id] = c1_sample
    if not patient_to_sample:
        print("    [skip] CRPC-RA Pluvicto overlap: no overlap C1 samples found")
        return None

    overlap_samples = list(patient_to_sample.values())
    pluvicto_subtypes = load_filtered_subtypes_for_reference(
        "CRPC-Pluvicto",
        overlap_samples,
        minimum_tfx=minimum_tfx,
        report_context="Validation_Patient CRPC-Pluvicto overlap",
    )
    if minimum_tfx > 0.0 and pluvicto_subtypes is not None:
        overlap_samples = [sample_name for sample_name in overlap_samples if sample_name in pluvicto_subtypes.index]
        allowed_overlap = set(overlap_samples)
        patient_to_sample = {
            tan_id: c1_sample
            for tan_id, c1_sample in patient_to_sample.items()
            if c1_sample in allowed_overlap
        }
    if not overlap_samples:
        print("    [skip] CRPC-RA Pluvicto overlap: no overlap C1 samples remain after key filtering")
        return None

    full_data = filter_prediction_bundle_to_samples(full_data, overlap_samples)
    analysis_data = prepare_proteus_analysis_bundle(full_data)
    if pluvicto_subtypes is not None:
        pluvicto_subtypes = pluvicto_subtypes.reindex(analysis_data["pred_wide"].columns)
        if len(set(patient_to_sample.values())) != len(patient_to_sample):
            raise ValueError("CRPC-RA / Pluvicto key maps multiple TAN patients to one C1 sample")
        crpc_subtypes = load_subtypes("CRPC-RA")
        if not crpc_subtypes.index.is_unique:
            raise ValueError("CRPC-RA phenotype labels have duplicate sample identifiers")
        if "subtype" not in crpc_subtypes.columns:
            raise ValueError("CRPC-RA phenotype labels are missing required 'subtype' column")
        crpc_sample_by_c1 = pd.Series(
            {c1_sample: f"CRPC-RA_{tan_id}" for tan_id, c1_sample in patient_to_sample.items()},
            name="crpc_ra_sample",
        ).reindex(pluvicto_subtypes.index)
        crpc_phenotypes = crpc_sample_by_c1.map(crpc_subtypes["subtype"]).astype("string")
        pluvicto_subtypes["crpc_ra_sample"] = crpc_sample_by_c1
        pluvicto_subtypes["crpc_ra_subtype"] = crpc_phenotypes
        # These phenotypes come from the matched TAN/death specimen, not a C1 biopsy.
        pluvicto_subtypes["subtype"] = crpc_phenotypes.str.split("/").str[0].str.strip()
        missing_phenotypes = crpc_sample_by_c1.loc[crpc_phenotypes.isna()].tolist()
        print(
            "    CRPC-RA / Pluvicto dominant phenotype: "
            f"{int(crpc_phenotypes.notna().sum())}/{len(crpc_phenotypes)} matched C1 samples labelled"
        )
        if missing_phenotypes:
            print(
                "      No CRPC phenotype label; retaining Pluvicto TFx without assigning a phenotype: "
                + ", ".join(missing_phenotypes)
            )
    return {
        "bundle": analysis_data,
        "pred_wide": analysis_data["pred_wide"],
        "subtypes_df": pluvicto_subtypes,
        "patient_to_sample": patient_to_sample,
    }


def run_crpc_ra_shortlist_score_scatters(
    truth_wide: pd.DataFrame,
    pred_wide: pd.DataFrame,
    cohort_out: str,
    *,
    subtypes_df: Optional[pd.DataFrame],
    score_bundle: Optional[Dict[str, Any]] = None,
    overwrite: bool,
) -> None:
    if score_bundle is None:
        score_bundle = compute_crpc_ra_shortlist_score_bundle(truth_wide, pred_wide)

    common_samples = pd.Index(score_bundle["common_samples"])
    if len(common_samples) < MIN_CORRELATION_N:
        return

    display_subtypes_df = crpc_ra_display_subtypes(subtypes_df)
    score_meta = pd.DataFrame(index=common_samples)
    if display_subtypes_df is not None:
        score_meta = display_subtypes_df.reindex(common_samples).copy()

    truth_scores = score_bundle["truth_scores"]
    raw_scores = score_bundle["pred_scores"]
    median_scores = score_bundle.get("pred_scores_median")
    if truth_scores.empty or raw_scores.empty:
        return

    scatter_out = ensure_dir(os.path.join(cohort_out, "ShortlistScores", "scatter_plots"))
    score_names = ("ARG.10", "NE.10", "CCP.31")
    for score_name in score_names:
        if score_name not in truth_scores.index or score_name not in raw_scores.index:
            continue
        display_name = CRPC_RA_SHORTLIST_DISPLAY.get(score_name, score_name)
        maybe(
            crosscohort_score_scatter,
            overwrite,
            truth_scores.loc[score_name],
            raw_scores.loc[score_name],
            score_meta,
            os.path.join(scatter_out, f"{score_name}_raw"),
            title=f"CRPC-RA — {display_name} ssGSEA (Truth vs Predicted Raw)",
            x_label=f"RNA-Seq {display_name} ssGSEA Score",
            y_label=f"Predicted {display_name} ssGSEA Score",
            color_column="subtype",
            legend_title="Subtype",
            show_identity_line=False,
            fit_line_color="#7A7A7A",
        )

        if (
            median_scores is not None
            and not median_scores.empty
            and score_name in median_scores.index
        ):
            maybe(
                crosscohort_score_scatter,
                overwrite,
                truth_scores.loc[score_name],
                median_scores.loc[score_name],
                score_meta,
                os.path.join(scatter_out, f"{score_name}_mcmedian"),
                title=f"CRPC-RA — {display_name} ssGSEA (Truth vs Predicted MC Median)",
                x_label=f"RNA-Seq {display_name} ssGSEA Score",
                y_label=f"Predicted {display_name} ssGSEA Score (MC median)",
                color_column="subtype",
                legend_title="Subtype",
                show_identity_line=False,
                fit_line_color="#7A7A7A",
            )

        truth_z = zscore_series(truth_scores.loc[score_name])
        pred_z = zscore_series(raw_scores.loc[score_name])
        maybe(
            crosscohort_score_scatter,
            overwrite,
            truth_z,
            pred_z,
            score_meta,
            os.path.join(scatter_out, f"{score_name}_zscore"),
            title=f"CRPC-RA — {display_name} ssGSEA (Truth vs Predicted Z-score)",
            x_label=f"RNA-Seq {display_name} ssGSEA Z-score",
            y_label=f"Predicted {display_name} ssGSEA Z-score",
            color_column="subtype",
            legend_title="Subtype",
            show_identity_line=False,
            fit_line_color="#7A7A7A",
            fixed_square_limit=3.0,
        )


def _crpc_ra_pure_phenotype_samples(
    subtypes_df: Optional[pd.DataFrame],
    sample_names: Sequence[str],
) -> List[str]:
    """Return CRPC-RA samples with a single, non-mixed subtype label."""
    if subtypes_df is None or "subtype" not in subtypes_df.columns:
        return []

    subtype_series = subtypes_df.reindex(sample_names)["subtype"]
    subtype_text = subtype_series.astype(str).str.strip()
    pure_mask = (
        subtype_series.notna()
        & subtype_text.ne("")
        & subtype_text.str.lower().ne("nan")
        & ~subtype_text.str.contains("/", regex=False)
        & subtype_text.str.upper().ne("MIXED")
    )
    return [sample_name for sample_name in sample_names if bool(pure_mask.get(sample_name, False))]


def run_crpc_ra_pure_phenotype_heatmap(
    truth_wide: pd.DataFrame,
    pred_wide: pd.DataFrame,
    cohort_out: str,
    *,
    subtypes_df: Optional[pd.DataFrame],
    overwrite: bool,
) -> None:
    """Write a CRPC-RA PC-Phenotyping heatmap restricted to pure phenotype samples."""
    resolved = STANDARD_GENE_SETS.get("PC-Phenotyping", "PC-Phenotyping")
    if not gene_list_available(resolved):
        return

    common_samples = truth_wide.columns.intersection(pred_wide.columns)
    pure_samples = _crpc_ra_pure_phenotype_samples(subtypes_df, [str(sample_name) for sample_name in common_samples])
    if len(pure_samples) < 2:
        return

    genes = get_gene_list(resolved)
    breaks = GENE_SET_BREAKS.get("PC-Phenotyping")
    truth_sort_genes = genes[:breaks[-1]] if breaks else None
    pure_subtypes = subtypes_df.loc[pure_samples].copy() if subtypes_df is not None else None
    if pure_subtypes is not None:
        pure_subtypes.to_csv(
            os.path.join(cohort_out, "PC-Phenotyping_pure_phenotype_samples.tsv"),
            sep="\t",
        )
    maybe(
        double_heatmap,
        overwrite,
        truth_wide[pure_samples],
        pred_wide[pure_samples],
        genes,
        os.path.join(cohort_out, "double_heatmap_PC-Phenotyping_pure_phenotype"),
        subtypes=pure_subtypes,
        breaks=breaks,
        truth_sort_genes=truth_sort_genes,
    )

    pure_nepc_arpc_samples: List[str] = []
    if pure_subtypes is not None and "subtype" in pure_subtypes.columns:
        nepc_arpc_mask = (
            pure_subtypes["subtype"]
            .astype(str)
            .str.strip()
            .str.upper()
            .isin({"NEPC", "ARPC"})
        )
        pure_nepc_arpc_samples = [
            str(sample_name)
            for sample_name in pure_subtypes.index[nepc_arpc_mask]
            if str(sample_name) in truth_wide.columns and str(sample_name) in pred_wide.columns
        ]

    if len(pure_nepc_arpc_samples) < 2:
        return

    pure_nepc_arpc_subtypes = (
        pure_subtypes.loc[pure_nepc_arpc_samples].copy()
        if pure_subtypes is not None
        else None
    )
    if pure_nepc_arpc_subtypes is not None:
        pure_nepc_arpc_subtypes.to_csv(
            os.path.join(cohort_out, "PC-Phenotyping_pure_nepc_arpc_samples.tsv"),
            sep="\t",
        )

    maybe(
        double_heatmap,
        overwrite,
        truth_wide[pure_nepc_arpc_samples],
        pred_wide[pure_nepc_arpc_samples],
        genes,
        os.path.join(cohort_out, "double_heatmap_PC-Phenotyping_pure_nepc_arpc"),
        subtypes=pure_nepc_arpc_subtypes,
        breaks=breaks,
        truth_sort_genes=truth_sort_genes,
    )


def _plot_crpc_ra_pluvicto_treatment_boxplot(
    gene_name: str,
    untreated_truth: np.ndarray,
    untreated_pred: np.ndarray,
    treated_truth: np.ndarray,
    treated_pred: np.ndarray,
    out_path: str,
    *,
    p_truth: float,
    p_pred: float,
    n_untreated_truth: int,
    n_untreated_pred: int,
    n_treated_truth: int,
    n_treated_pred: int,
) -> None:
    """Plot a four-box CRPC-RA comparison via R/ggplot."""
    plot_df = pd.DataFrame(
        {
            "group": (
                ["Untreated RNA-Seq"] * int(len(untreated_truth))
                + ["Untreated Predicted"] * int(len(untreated_pred))
                + ["Pluvicto-Treated RNA-Seq"] * int(len(treated_truth))
                + ["Pluvicto-Treated Predicted"] * int(len(treated_pred))
            ),
            "value": np.concatenate([untreated_truth, untreated_pred, treated_truth, treated_pred]).astype(float),
        }
    )
    group_order = [
        "Untreated RNA-Seq",
        "Untreated Predicted",
        "Pluvicto-Treated RNA-Seq",
        "Pluvicto-Treated Predicted",
    ]
    bracket_truth = "ns" if float(p_truth) >= 0.05 else format_pval(float(p_truth))
    bracket_pred = "ns" if float(p_pred) >= 0.05 else format_pval(float(p_pred))
    _render_crpc_ra_boxplot_r(
        plot_df,
        out_path,
        title=f"CRPC-RA Pluvicto vs Untreated - {gene_name}",
        y_label="Expression (log2CPM+1)",
        group_order=group_order,
        group_colors={
            "Untreated RNA-Seq": "#007191",
            "Untreated Predicted": "#F97C00",
            "Pluvicto-Treated RNA-Seq": "#007191",
            "Pluvicto-Treated Predicted": "#F97C00",
        },
        brackets=[
            ("Untreated RNA-Seq", "Pluvicto-Treated RNA-Seq", bracket_truth),
            ("Untreated Predicted", "Pluvicto-Treated Predicted", bracket_pred),
        ],
        extra_text=(
            f"Untreated RNA n={n_untreated_truth}, Pred n={n_untreated_pred}\n"
            f"Pluvicto-Treated RNA n={n_treated_truth}, Pred n={n_treated_pred}"
        ),
        width_in=1.75,
        height_in=1.75,
    )


def run_crpc_ra_pluvicto_vs_untreated_analysis(
    truth_wide: pd.DataFrame,
    pred_wide: pd.DataFrame,
    cohort_out: str,
    *,
    death_bundle: Dict[str, Any],
    subtypes_df: Optional[pd.DataFrame],
    death_subtypes_df: Optional[pd.DataFrame],
    all_crpc_ra_pred_wide: Optional[pd.DataFrame],
    all_crpc_ra_subtypes_df: Optional[pd.DataFrame],
    minimum_tfx: float,
    overwrite: bool,
) -> None:
    """Expand CRPC-RA Pluvicto outputs across untreated, paired, and limma views."""
    from scipy.stats import mannwhitneyu

    cohort_truth_wide = load_truth("CRPC-RA")
    reference_truth_samples = cohort_truth_wide.columns.astype(str).tolist()
    if minimum_tfx > 0.0:
        full_truth_subtypes = load_filtered_subtypes_for_reference(
            "CRPC-RA",
            cohort_truth_wide.columns,
            minimum_tfx=minimum_tfx,
            report_context="Validation_Patient CRPC-RA overlap truth",
        )
        if full_truth_subtypes is not None:
            reference_truth_samples = filter_wide_to_samples(cohort_truth_wide, full_truth_subtypes.index).columns.astype(str).tolist()

    # Treatment is a fact about the patient, not about the end-stage cfDNA library: every overlap
    # patient with tumor RNA-seq is treated, whatever the key's RNA flag or the library's tumor
    # fraction. The untreated group is the rest of the cohort's tumor-fraction-filtered reference.
    all_overlap_rows = _load_crpc_ra_pluvicto_key()
    overlap_patient_samples = [
        _canonical_crpc_ra_sample_name(patient_id, {}) for patient_id in all_overlap_rows["TAN_ID"].astype(str)
    ]
    treated_truth_samples = [sample_name for sample_name in overlap_patient_samples if sample_name in cohort_truth_wide.columns]
    untreated_truth_samples = [sample_name for sample_name in reference_truth_samples if sample_name not in set(overlap_patient_samples)]
    full_truth_wide = cohort_truth_wide[untreated_truth_samples + treated_truth_samples]
    full_truth_prefix_map = build_prefix_map(full_truth_wide.columns, "CRPC-RA")
    _report_overlap_rna_flag_discrepancies(treated_truth_samples)
    death_subtype_table = death_subtypes_df if death_subtypes_df is not None else subtypes_df

    pluvicto_overlap = _load_crpc_ra_pluvicto_overlap_bundle(
        minimum_tfx=minimum_tfx,
    )
    if pluvicto_overlap is None:
        return

    c1_pred = pluvicto_overlap["pred_wide"]
    c1_bundle = pluvicto_overlap["bundle"]
    c1_subtypes = pluvicto_overlap.get("subtypes_df")
    c1_patient_to_sample = pluvicto_overlap["patient_to_sample"]

    paired_target_patient_ids = _crpc_ra_pluvicto_paired_patient_ids()
    paired_target_samples = [
        _canonical_crpc_ra_sample_name(patient_id, full_truth_prefix_map)
        for patient_id in paired_target_patient_ids
    ]
    overlap_prediction_target_samples = list(pd.Index(paired_target_samples).unique())

    overlap_death_bundle = death_bundle
    overlap_pred_wide = overlap_death_bundle.get("pred_wide")
    if overlap_pred_wide is None or overlap_pred_wide.empty:
        print("    [skip] CRPC-RA overlap analyses: no CRPC-RA prediction matrix available")
        return
    missing_overlap_predictions = [
        sample_name for sample_name in overlap_prediction_target_samples if sample_name not in overlap_pred_wide.columns
    ]
    if missing_overlap_predictions:
        # The paired analysis follows every overlap patient, so their end-stage libraries are not filtered on tumor fraction.
        supplement_bundle, supplement_subtypes = _load_crpc_ra_overlap_prediction_supplement(
            missing_overlap_predictions,
            overlap_rows=all_overlap_rows,
            minimum_tfx=0.0,
            prefix_map=full_truth_prefix_map,
        )
        if supplement_bundle is not None:
            overlap_death_bundle = concatenate_prediction_bundles_by_columns(overlap_death_bundle, supplement_bundle)
            overlap_pred_wide = overlap_death_bundle.get("pred_wide")
            supplemented_samples = list(supplement_bundle["pred_wide"].columns)
            print(
                "    CRPC-RA overlap supplement: loaded "
                f"{len(supplemented_samples)} missing predictions from CRPC-RA-Full"
            )
            if supplement_subtypes is not None:
                death_subtype_table = (
                    supplement_subtypes
                    if death_subtype_table is None
                    else death_subtype_table.combine_first(supplement_subtypes)
                )
        missing_overlap_predictions = [
            sample_name for sample_name in missing_overlap_predictions if sample_name not in overlap_pred_wide.columns
        ]
    common_prediction_samples = full_truth_wide.columns.intersection(overlap_pred_wide.columns)
    if len(common_prediction_samples) == 0:
        print("    [skip] CRPC-RA Pluvicto-vs-Untreated: no overlapping truth/prediction samples")
        return

    missing_paired_predictions = [
        sample_name for sample_name in paired_target_samples if sample_name not in overlap_pred_wide.columns
    ]
    if missing_paired_predictions:
        print(
            "    CRPC-RA paired C1-death: missing death predictions after CRPC-RA-Full supplement; "
            "continuing with available paired patients: "
            + ", ".join(sorted(missing_paired_predictions))
        )

    treated_pred_samples = [sample_name for sample_name in treated_truth_samples if sample_name in common_prediction_samples]
    missing_rnaseq_predictions = [
        sample_name for sample_name in treated_truth_samples if sample_name not in treated_pred_samples
    ]
    untreated_pred_samples = [sample_name for sample_name in untreated_truth_samples if sample_name in common_prediction_samples]

    print(
        "    CRPC-RA Pluvicto-vs-Untreated: "
        f"{len(treated_truth_samples)} Pluvicto-treated vs {len(untreated_truth_samples)} untreated RNA-seq samples"
    )
    print(
        "    CRPC-RA Pluvicto-vs-Untreated predictions: "
        f"{len(treated_pred_samples)} treated and {len(untreated_pred_samples)} untreated samples with end-stage predictions"
    )
    if missing_rnaseq_predictions:
        print(
            "    CRPC-RA RNA-seq overlap: continuing truth-only treated-vs-untreated outputs without predictions for "
            + ", ".join(sorted(missing_rnaseq_predictions))
        )
    if len(treated_truth_samples) == 0 or len(untreated_truth_samples) == 0:
        print("    [skip] CRPC-RA Pluvicto-vs-Untreated: one comparison group is empty")
        return

    analysis_out = ensure_dir(os.path.join(cohort_out, "CRPC-RA_Pluvicto-vs-Untreated"))
    true_pred_out = ensure_dir(os.path.join(analysis_out, "treated-vs-untreated_true-vs-pred"))
    pd.DataFrame(
        {
            "sample": untreated_truth_samples + treated_truth_samples,
            "group": (["Untreated"] * len(untreated_truth_samples)) + (["Pluvicto-Treated"] * len(treated_truth_samples)),
        }
    ).to_csv(os.path.join(analysis_out, "sample_groups.tsv"), sep="\t", index=False)
    rows: List[Dict[str, Any]] = []
    for gene_name in _CRPC_RA_PLUVICTO_TREATMENT_GENES:
        truth_present = gene_name in full_truth_wide.index
        pred_present = gene_name in overlap_pred_wide.index
        if not truth_present or not pred_present:
            rows.append(
                {
                    "gene": gene_name,
                    "status": "missing_gene",
                    "in_truth": bool(truth_present),
                    "in_prediction": bool(pred_present),
                }
            )
            continue

        untreated_truth = pd.to_numeric(full_truth_wide.loc[gene_name, untreated_truth_samples], errors="coerce").dropna().to_numpy(dtype=float)
        treated_truth = pd.to_numeric(full_truth_wide.loc[gene_name, treated_truth_samples], errors="coerce").dropna().to_numpy(dtype=float)
        untreated_pred = pd.to_numeric(overlap_pred_wide.loc[gene_name, untreated_pred_samples], errors="coerce").dropna().to_numpy(dtype=float)
        treated_pred = pd.to_numeric(overlap_pred_wide.loc[gene_name, treated_pred_samples], errors="coerce").dropna().to_numpy(dtype=float)

        if min(len(untreated_truth), len(treated_truth), len(untreated_pred), len(treated_pred)) == 0:
            rows.append(
                {
                    "gene": gene_name,
                    "status": "insufficient_values",
                    "n_untreated_truth": int(len(untreated_truth)),
                    "n_treated_truth": int(len(treated_truth)),
                    "n_untreated_pred": int(len(untreated_pred)),
                    "n_treated_pred": int(len(treated_pred)),
                }
            )
            continue

        p_truth = float(mannwhitneyu(untreated_truth, treated_truth, alternative="two-sided").pvalue)
        p_pred = float(mannwhitneyu(untreated_pred, treated_pred, alternative="two-sided").pvalue)
        rows.append(
            {
                "gene": gene_name,
                "status": "ok",
                "n_untreated_truth": int(len(untreated_truth)),
                "n_treated_truth": int(len(treated_truth)),
                "n_untreated_pred": int(len(untreated_pred)),
                "n_treated_pred": int(len(treated_pred)),
                "median_untreated_truth": float(np.median(untreated_truth)),
                "median_treated_truth": float(np.median(treated_truth)),
                "median_untreated_pred": float(np.median(untreated_pred)),
                "median_treated_pred": float(np.median(treated_pred)),
                "mwu_p_truth": p_truth,
                "mwu_p_pred": p_pred,
            }
        )
        maybe(
            _plot_crpc_ra_pluvicto_treatment_boxplot,
            overwrite,
            gene_name,
            untreated_truth,
            untreated_pred,
            treated_truth,
            treated_pred,
            os.path.join(true_pred_out, gene_name),
            p_truth=p_truth,
            p_pred=p_pred,
            n_untreated_truth=len(untreated_truth_samples),
            n_untreated_pred=len(untreated_pred_samples),
            n_treated_truth=len(treated_truth_samples),
            n_treated_pred=len(treated_pred_samples),
        )

    stats_df = pd.DataFrame(rows)
    if not stats_df.empty:
        stats_df.to_csv(os.path.join(true_pred_out, "gene_boxplot_stats.tsv"), sep="\t", index=False)

    truth_scores = _compute_shortlist_scores_for_matrix(
        full_truth_wide,
        untreated_truth_samples + treated_truth_samples,
    )
    truth_only_out = ensure_dir(os.path.join(analysis_out, "treated-vs-untreated_rna-seq"))
    truth_feature_rows: List[Dict[str, Any]] = []
    for feature_name in _CRPC_RA_PLUVICTO_PAIRED_FEATURES:
        feature_series = _extract_expression_or_score_series(
            full_truth_wide,
            truth_scores,
            feature_name,
            untreated_truth_samples + treated_truth_samples,
        )
        if feature_series.empty:
            continue
        untreated_vals = feature_series.reindex(untreated_truth_samples).dropna().to_numpy(dtype=float)
        treated_vals = feature_series.reindex(treated_truth_samples).dropna().to_numpy(dtype=float)
        if min(len(untreated_vals), len(treated_vals)) == 0:
            continue
        truth_feature_rows.append(
            {
                "feature": feature_name,
                "n_untreated": int(len(untreated_vals)),
                "n_treated": int(len(treated_vals)),
                "median_untreated": float(np.median(untreated_vals)),
                "median_treated": float(np.median(treated_vals)),
                "mwu_p": float(mannwhitneyu(untreated_vals, treated_vals, alternative="two-sided").pvalue),
            }
        )
        group_rows = pd.DataFrame(
            {
                "group": (["Untreated"] * len(untreated_vals)) + (["Pluvicto-Treated"] * len(treated_vals)),
                "value": np.concatenate([untreated_vals, treated_vals]),
            }
        )
        ylabel = _crpc_ra_feature_y_label(feature_name, predicted=False)
        maybe(
            _plot_crpc_ra_group_violin,
            overwrite,
            group_rows,
            os.path.join(truth_only_out, analysis_safe_name(feature_name)),
            title=f"CRPC-RA RNA-Seq — {feature_name}: untreated vs Pluvicto-overlap",
            y_label=ylabel,
        )
    if truth_feature_rows:
        pd.DataFrame(truth_feature_rows).to_csv(
            os.path.join(truth_only_out, "truth_rna_seq_stats.tsv"),
            sep="\t",
            index=False,
        )

    death_pred_wide = overlap_death_bundle.get("pred_wide")
    if death_pred_wide is None or death_pred_wide.empty:
        print("    [skip] CRPC-RA paired C1-death: no CRPC-RA death prediction matrix available")
        return
    reference_pred_wide = (
        all_crpc_ra_pred_wide
        if all_crpc_ra_pred_wide is not None and not all_crpc_ra_pred_wide.empty
        else death_pred_wide
    )
    reference_subtype_table = (
        all_crpc_ra_subtypes_df
        if all_crpc_ra_subtypes_df is not None and not all_crpc_ra_subtypes_df.empty
        else death_subtype_table
    )
    predicted_death_samples = pd.Index(death_pred_wide.columns)
    if death_subtype_table is not None:
        predicted_death_samples = predicted_death_samples.union(pd.Index(death_subtype_table.index.astype(str)))
    death_prefix_map = build_prefix_map(predicted_death_samples, "CRPC-RA")
    paired_rows: List[Dict[str, Any]] = []
    expected_paired_patients = _crpc_ra_pluvicto_paired_patient_ids()
    for patient_id in expected_paired_patients:
        death_sample = death_prefix_map.get(patient_id)
        c1_sample = c1_patient_to_sample.get(patient_id)
        if death_sample is None or c1_sample is None:
            continue
        paired_rows.append(
            {
                "patient_id": patient_id,
                "death_sample": death_sample,
                "c1_sample": c1_sample,
                "death_tfx": float(pd.to_numeric(death_subtype_table.reindex([death_sample])["tfx"], errors="coerce").iloc[0])
                if death_subtype_table is not None and "tfx" in death_subtype_table.columns
                else np.nan,
                "c1_tfx": float(pd.to_numeric(c1_subtypes.reindex([c1_sample])["tfx"], errors="coerce").iloc[0])
                if c1_subtypes is not None and "tfx" in c1_subtypes.columns
                else np.nan,
                "dominant_phenotype": c1_subtypes.reindex([c1_sample])["subtype"].iloc[0]
                if c1_subtypes is not None and "subtype" in c1_subtypes.columns
                else np.nan,
                "crpc_ra_subtype": c1_subtypes.reindex([c1_sample])["crpc_ra_subtype"].iloc[0]
                if c1_subtypes is not None and "crpc_ra_subtype" in c1_subtypes.columns
                else np.nan,
            }
        )
    pair_df = pd.DataFrame(paired_rows)
    if pair_df.empty:
        print("    [skip] CRPC-RA paired C1-death: no matched Pluvicto/CRPC-RA overlap patients remained")
        return

    missing_paired_patients = [patient_id for patient_id in expected_paired_patients if patient_id not in pair_df["patient_id"].astype(str).tolist()]
    if missing_paired_patients:
        print(
            "    CRPC-RA paired C1-death: missing expected paired patients after prediction supplement; "
            "continuing with available matches: "
            + ", ".join(sorted(missing_paired_patients))
        )
    print(
        "    CRPC-RA paired C1-death: "
        f"{len(pair_df)} matched paired prediction patients"
    )

    pair_df = pair_df.set_index("patient_id")
    # Each specimen keeps its own tumor fraction and depth; the end-stage values never stand in for cycle 1.
    wgs_depth = load_wgs_depth()
    pair_df["death_depth"] = [wgs_depth.get(("CRPC-RA", f"CRPC-RA_{patient_id}"), np.nan) for patient_id in pair_df.index]
    pair_df["c1_depth"] = [wgs_depth.get(("CRPC-Pluvicto", str(sample_name)), np.nan) for sample_name in pair_df["c1_sample"]]
    pair_df["delta_tfx_death_minus_c1"] = pair_df["death_tfx"] - pair_df["c1_tfx"]
    pair_df["delta_depth_death_minus_c1"] = pair_df["death_depth"] - pair_df["c1_depth"]
    # How the two libraries of a pair were collected. Every cycle 1 library is a clinical draw and every
    # end-stage library an autopsy draw, so that difference cannot be separated from the visit itself.
    pair_df["c1_collection"] = "clinical blood draw, pretreatment"
    pair_df["death_collection"] = "rapid autopsy"
    if SPECIMEN_METADATA_PATH.exists():
        components = load_specimen_metadata()["component"]
        pair_df["death_blood_component"] = [components.get(str(sample_name), np.nan) for sample_name in pair_df["death_sample"]]
    else:
        warn_missing_input("CRPC-RA / Pluvicto pairs: blood component of the end-stage libraries", SPECIMEN_METADATA_PATH)
    pair_df.to_csv(os.path.join(analysis_out, "paired_patient_map.tsv"), sep="\t")
    clinical_correlation_scatter(
        pair_df["delta_tfx_death_minus_c1"], pair_df["delta_depth_death_minus_c1"],
        os.path.join(analysis_out, "paired_change_in_tumor_fraction_and_depth"),
        xlabel="Tumor fraction, end stage \u2212 cycle 1", ylabel="Sequencing depth, end stage \u2212 cycle 1 (\u00d7)",
        title=f"CRPC-RA / Pluvicto pairs (n = {len(pair_df)})",
    )

    # Which overlap patients are paired and why, then how the followed single-gene changes
    # move with the change in tumor fraction and in depth between the two libraries.
    write_table(pluvicto_pair_table(), Path(analysis_out) / "pair_audit.tsv")
    sensitivity_pairs = pd.DataFrame({
        "patient": pair_df.index.astype(str), "c1_sample": pair_df["c1_sample"].to_numpy(), "end_stage_sample": pair_df["death_sample"].to_numpy(),
        "delta_tfx": pair_df["delta_tfx_death_minus_c1"].to_numpy(), "delta_depth": pair_df["delta_depth_death_minus_c1"].to_numpy(),
    })
    followed_genes = [feature for feature in _CRPC_RA_PLUVICTO_PAIRED_FEATURES if "." not in feature]
    pair_values, pair_changes, pair_influence = paired_change_tables(c1_pred, death_pred_wide, sensitivity_pairs, followed_genes)
    write_table(pair_values, Path(analysis_out) / "paired_change_values.tsv")
    write_table(pair_changes, Path(analysis_out) / "paired_change_sensitivity.tsv")
    write_table(pair_influence, Path(analysis_out) / "paired_change_leave_one_pair_out.tsv")

    paired_out = ensure_dir(os.path.join(analysis_out, "paired_c1-death"))
    paired_truth_out = ensure_dir(os.path.join(analysis_out, "paired_c1-death-rna"))
    c1_scores = _compute_shortlist_scores_for_matrix(c1_pred, pair_df["c1_sample"].tolist())
    death_scores = _compute_shortlist_scores_for_matrix(death_pred_wide, pair_df["death_sample"].tolist())
    death_truth_scores = _compute_shortlist_scores_for_matrix(full_truth_wide, pair_df["death_sample"].tolist())
    pure_nepc_samples: List[str] = []
    pure_arpc_samples: List[str] = []
    if reference_subtype_table is not None and "subtype" in reference_subtype_table.columns:
        pure_nepc_samples = [
            str(sample_name)
            for sample_name in reference_subtype_table.index
            if str(sample_name) in reference_pred_wide.columns
            and str(reference_subtype_table.loc[sample_name, "subtype"]).strip().upper() == "NEPC"
        ]
        pure_arpc_samples = [
            str(sample_name)
            for sample_name in reference_subtype_table.index
            if str(sample_name) in reference_pred_wide.columns
            and str(reference_subtype_table.loc[sample_name, "subtype"]).strip().upper() == "ARPC"
        ]
    nepc_scores = _compute_shortlist_scores_for_matrix(reference_pred_wide, pure_nepc_samples) if pure_nepc_samples else pd.DataFrame()
    arpc_scores = _compute_shortlist_scores_for_matrix(reference_pred_wide, pure_arpc_samples) if pure_arpc_samples else pd.DataFrame()
    paired_value_rows: List[Dict[str, Any]] = []
    paired_summary_rows: List[Dict[str, Any]] = []
    paired_truth_value_rows: List[Dict[str, Any]] = []
    paired_truth_wide_rows: List[Dict[str, Any]] = []
    paired_truth_summary_rows: List[Dict[str, Any]] = []
    paired_feature_set = set(_CRPC_RA_PLUVICTO_PAIRED_FEATURES)
    paired_truth_feature_set = set(_CRPC_RA_PLUVICTO_PAIRED_RNA_FEATURES)
    all_paired_feature_names = dedupe_names_preserve_order(
        [*_CRPC_RA_PLUVICTO_PAIRED_FEATURES, *_CRPC_RA_PLUVICTO_PAIRED_RNA_FEATURES]
    )
    for feature_name in all_paired_feature_names:
        display_feature_name = _crpc_ra_feature_display_name(feature_name)
        c1_series = _extract_expression_or_score_series(
            c1_pred,
            c1_scores,
            feature_name,
            pair_df["c1_sample"].tolist(),
        )
        death_series = _extract_expression_or_score_series(
            death_pred_wide,
            death_scores,
            feature_name,
            pair_df["death_sample"].tolist(),
        )
        death_truth_series = _extract_expression_or_score_series(
            full_truth_wide,
            death_truth_scores,
            feature_name,
            pair_df["death_sample"].tolist(),
        )
        feature_rows: List[Dict[str, Any]] = []
        feature_truth_wide_rows: List[Dict[str, Any]] = []
        for patient_id, row in pair_df.iterrows():
            c1_value = float(pd.to_numeric(pd.Series([c1_series.get(str(row["c1_sample"]), np.nan)]), errors="coerce").iloc[0])
            death_value = float(pd.to_numeric(pd.Series([death_series.get(str(row["death_sample"]), np.nan)]), errors="coerce").iloc[0])
            death_truth_value = float(pd.to_numeric(pd.Series([death_truth_series.get(str(row["death_sample"]), np.nan)]), errors="coerce").iloc[0])
            if not np.isfinite(c1_value) or not np.isfinite(death_value):
                continue
            feature_rows.extend(
                [
                    {
                        "feature": feature_name,
                        "patient_id": patient_id,
                        "visit": "C1",
                        "sample": str(row["c1_sample"]),
                        "value": c1_value,
                    },
                    {
                        "feature": feature_name,
                        "patient_id": patient_id,
                        "visit": "Death",
                        "sample": str(row["death_sample"]),
                        "value": death_value,
                    },
                ]
            )
            if np.isfinite(death_truth_value):
                paired_truth_value_rows.extend(
                    [
                        {
                            "feature": feature_name,
                            "patient_id": patient_id,
                            "group": "C1 prediction",
                            "sample": str(row["c1_sample"]),
                            "value": c1_value,
                        },
                        {
                            "feature": feature_name,
                            "patient_id": patient_id,
                            "group": "PT prediction",
                            "sample": str(row["death_sample"]),
                            "value": death_value,
                        },
                        {
                            "feature": feature_name,
                            "patient_id": patient_id,
                            "group": "PT RNA",
                            "sample": str(row["death_sample"]),
                            "value": death_truth_value,
                        },
                    ]
                )
                feature_truth_wide_rows.append(
                    {
                        "feature": feature_name,
                        "patient_id": patient_id,
                        "c1_sample": str(row["c1_sample"]),
                        "pt_sample": str(row["death_sample"]),
                        "c1_prediction": c1_value,
                        "pt_prediction": death_value,
                        "pt_rna": death_truth_value,
                    }
                )
        if not feature_rows:
            continue
        feature_df = pd.DataFrame(feature_rows)
        wide_feature = feature_df.pivot_table(index="patient_id", columns="visit", values="value", aggfunc="first")
        predicted_ylabel = _crpc_ra_feature_y_label(feature_name, predicted=True)
        truth_comparison_ylabel = _crpc_ra_feature_y_label(feature_name, predicted=False)
        if feature_name in paired_feature_set:
            paired_value_rows.extend(feature_rows)
        if feature_name in paired_feature_set and {"C1", "Death"}.issubset(wide_feature.columns):
            deltas = pd.to_numeric(wide_feature["Death"], errors="coerce") - pd.to_numeric(wide_feature["C1"], errors="coerce")
            c1_values = wide_feature["C1"].astype(float).values
            death_values = wide_feature["Death"].astype(float).values
            paired_summary_rows.append(
                {
                    "feature": feature_name,
                    "n_pairs": int(len(wide_feature)),
                    "median_c1": float(np.median(wide_feature["C1"].astype(float).values)),
                    "median_death": float(np.median(wide_feature["Death"].astype(float).values)),
                    "median_delta_death_minus_c1": float(np.median(deltas.values.astype(float))),
                    "mean_delta_death_minus_c1": float(np.mean(deltas.values.astype(float))),
                    "wilcoxon_p_death_vs_c1": exact_paired_wilcoxon_pvalue(c1_values, death_values),
                }
            )
        if feature_name in paired_feature_set:
            maybe(
                _plot_crpc_ra_paired_violin,
                overwrite,
                feature_df,
                os.path.join(paired_out, analysis_safe_name(feature_name)),
                title=f"CRPC-RA / Pluvicto paired C1 vs PT — {display_feature_name}",
                y_label=predicted_ylabel,
            )
            if pure_nepc_samples and pure_arpc_samples:
                nepc_series = _extract_expression_or_score_series(
                    reference_pred_wide,
                    nepc_scores if not nepc_scores.empty else None,
                    feature_name,
                    pure_nepc_samples,
                )
                arpc_series = _extract_expression_or_score_series(
                    reference_pred_wide,
                    arpc_scores if not arpc_scores.empty else None,
                    feature_name,
                    pure_arpc_samples,
                )
                if "sample" in feature_df.columns:
                    c1_pt_samples = set(feature_df["sample"].astype(str).tolist())
                    arpc_series = arpc_series.loc[~arpc_series.index.astype(str).isin(c1_pt_samples)]
                if not nepc_series.empty and not arpc_series.empty:
                    maybe(
                        _plot_crpc_ra_paired_with_arpc_nepc_box,
                        overwrite,
                        feature_df,
                        arpc_series,
                        nepc_series,
                        os.path.join(paired_out, f"{analysis_safe_name(feature_name)}_pure_arpc_nepc"),
                        title=f"CRPC-RA / Pluvicto paired C1 vs PT + ARPC + NEPC — {display_feature_name}",
                        y_label=predicted_ylabel,
                    )
        if feature_name in paired_truth_feature_set and feature_truth_wide_rows:
            feature_truth_wide_df = pd.DataFrame(feature_truth_wide_rows)
            c1_prediction_values = feature_truth_wide_df["c1_prediction"].to_numpy(dtype=float)
            pt_prediction_values = feature_truth_wide_df["pt_prediction"].to_numpy(dtype=float)
            pt_rna_values = feature_truth_wide_df["pt_rna"].to_numpy(dtype=float)
            paired_truth_wide_rows.extend(feature_truth_wide_rows)
            paired_truth_summary_rows.append(
                {
                    "feature": feature_name,
                    "n_triplets": int(len(feature_truth_wide_df)),
                    "median_c1_prediction": float(np.median(feature_truth_wide_df["c1_prediction"].astype(float).values)),
                    "median_pt_prediction": float(np.median(feature_truth_wide_df["pt_prediction"].astype(float).values)),
                    "median_pt_rna": float(np.median(feature_truth_wide_df["pt_rna"].astype(float).values)),
                    "median_delta_pt_prediction_minus_c1": float(
                        np.median(
                            (feature_truth_wide_df["pt_prediction"] - feature_truth_wide_df["c1_prediction"]).astype(float).values
                        )
                    ),
                    "median_delta_pt_prediction_minus_rna": float(
                        np.median(
                            (feature_truth_wide_df["pt_prediction"] - feature_truth_wide_df["pt_rna"]).astype(float).values
                        )
                    ),
                    "mean_delta_pt_prediction_minus_rna": float(
                        np.mean(
                            (feature_truth_wide_df["pt_prediction"] - feature_truth_wide_df["pt_rna"]).astype(float).values
                        )
                    ),
                    "wilcoxon_p_pt_prediction_vs_c1": exact_paired_wilcoxon_pvalue(
                        c1_prediction_values, pt_prediction_values
                    ),
                    "wilcoxon_p_pt_rna_vs_pt_prediction": exact_paired_wilcoxon_pvalue(
                        pt_prediction_values, pt_rna_values
                    ),
                    "wilcoxon_p_pt_rna_vs_c1": exact_paired_wilcoxon_pvalue(
                        c1_prediction_values, pt_rna_values
                    ),
                }
            )
            maybe(
                _plot_crpc_ra_paired_with_reference_box,
                overwrite,
                feature_df,
                feature_truth_wide_df.set_index("patient_id")["pt_rna"],
                os.path.join(paired_truth_out, analysis_safe_name(feature_name)),
                title=f"CRPC-RA / Pluvicto paired C1 vs PT + matched PT-RNA — {display_feature_name}",
                y_label=truth_comparison_ylabel,
                reference_label="PT-RNA",
                reference_annotation_label="PT-RNA",
                reference_color="#F97C00",
            )
    if paired_value_rows:
        pd.DataFrame(paired_value_rows).to_csv(
            os.path.join(paired_out, "paired_feature_values.tsv"),
            sep="\t",
            index=False,
        )
    if paired_summary_rows:
        paired_summary_df = pd.DataFrame(paired_summary_rows)
        paired_summary_df["wilcoxon_q_death_vs_c1"] = benjamini_hochberg(
            paired_summary_df["wilcoxon_p_death_vs_c1"]
        )
        paired_summary_df.to_csv(
            os.path.join(paired_out, "paired_feature_summary.tsv"),
            sep="\t",
            index=False,
        )
    if paired_truth_value_rows:
        pd.DataFrame(paired_truth_value_rows).to_csv(
            os.path.join(paired_truth_out, "paired_feature_values.tsv"),
            sep="\t",
            index=False,
        )
    if paired_truth_wide_rows:
        pd.DataFrame(paired_truth_wide_rows).to_csv(
            os.path.join(paired_truth_out, "paired_feature_values_wide.tsv"),
            sep="\t",
            index=False,
        )
    if paired_truth_summary_rows:
        paired_truth_summary_df = pd.DataFrame(paired_truth_summary_rows)
        for contrast_name in (
            "pt_prediction_vs_c1",
            "pt_rna_vs_pt_prediction",
            "pt_rna_vs_c1",
        ):
            paired_truth_summary_df[f"wilcoxon_q_{contrast_name}"] = benjamini_hochberg(
                paired_truth_summary_df[f"wilcoxon_p_{contrast_name}"]
            )
        paired_truth_summary_df.to_csv(
            os.path.join(paired_truth_out, "paired_feature_summary.tsv"),
            sep="\t",
            index=False,
        )

    pharmacodynamics_out = ensure_dir(os.path.join(analysis_out, "Pluvicto_pharmacodynamics"))
    death_pair_bundle = filter_prediction_bundle_to_samples(overlap_death_bundle, pair_df["death_sample"].tolist())
    c1_pair_bundle = filter_prediction_bundle_to_samples(c1_bundle, pair_df["c1_sample"].tolist())
    combined_bundle = concatenate_prediction_bundles_by_columns(c1_pair_bundle, death_pair_bundle)
    combined_pred = combined_bundle.get("pred_wide")
    if combined_pred is None or combined_pred.empty:
        print("    [skip] CRPC-RA Pluvicto pharmacodynamics: no combined paired prediction matrix available")
        return

    combined_rows: List[Dict[str, Any]] = []
    for patient_id, row in pair_df.iterrows():
        combined_rows.extend(
            [
                {
                    "sample": str(row["c1_sample"]),
                    "patient_id": patient_id,
                    "visit": "C1",
                    "subtype": "C1",
                    "tfx": row.get("c1_tfx", np.nan),
                    "depth": row.get("c1_depth", np.nan),
                },
                {
                    "sample": str(row["death_sample"]),
                    "patient_id": patient_id,
                    "visit": "Death",
                    "subtype": "Death",
                    "tfx": row.get("death_tfx", np.nan),
                    "depth": row.get("death_depth", np.nan),
                },
            ]
        )
    combined_meta = pd.DataFrame(combined_rows).set_index("sample")
    combined_meta.to_csv(os.path.join(pharmacodynamics_out, "paired_sample_metadata.tsv"), sep="\t")
    # Both time points of every patient are kept and the patient is a blocking
    # term, so Death-C1 is a within-patient contrast. The group-only fit that
    # produced the submitted panel is rerun beside it to show what changes.
    run_weighted_limma_suite(
        combined_pred,
        combined_meta[["subtype", "patient_id"]],
        pharmacodynamics_out,
        overwrite,
        bundle=combined_bundle,
        contrast="Death-C1",
        block_column="patient_id",
    )
    submitted_out = ensure_dir(os.path.join(pharmacodynamics_out, "group_only_design_as_submitted"))
    run_weighted_limma_suite(
        combined_pred,
        combined_meta[["subtype"]],
        submitted_out,
        overwrite,
        bundle=combined_bundle,
        contrast="Death-C1",
    )
    compare_limma_designs(pharmacodynamics_out, submitted_out, contrast="Death-C1")
    # Tumor RNA of treated against untreated end-stage patients shares the treatment contrast with the
    # pairs and none of their collection differences, so it is the reference for the direction of change.
    tissue_change = None
    if treated_truth_samples and untreated_truth_samples:
        tissue_change = (
            full_truth_wide[treated_truth_samples].mean(axis=1) - full_truth_wide[untreated_truth_samples].mean(axis=1)
        )
    run_paired_variants(
        combined_pred, combined_meta, os.path.join(pharmacodynamics_out, "paired_variants"),
        contrast="Death-C1", block_column="patient_id", weights=precision_weights(combined_bundle),
        covariates=("tfx", "depth"), tissue_change=tissue_change, cache_dir=results_root() / "cache",
    )
    for gene_set_label, gene_set_name in (
        ("CancerSurfaceome", "CancerSurfaceome"),
        ("DruggableGenome_Tier1", "DruggableGenome_Tier1"),
    ):
        if not gene_list_available(gene_set_name):
            print(f"    [skip] CRPC-RA Pluvicto pharmacodynamics {gene_set_label}: gene list unavailable")
            continue
        gene_set_genes = get_gene_list(gene_set_name)
        gene_set_overlap = [
            gene_name
            for gene_name in dedupe_names_preserve_order(gene_set_genes)
            if gene_name in combined_pred.index
        ]
        print(
            f"    CRPC-RA Pluvicto pharmacodynamics {gene_set_label}: "
            f"{len(gene_set_overlap)}/{len(gene_set_genes)} genes overlap predictions"
        )
        if not gene_set_overlap:
            print(f"    [skip] CRPC-RA Pluvicto pharmacodynamics {gene_set_label}: no overlapping genes")
            continue
        gene_set_out = ensure_dir(os.path.join(pharmacodynamics_out, f"limma_{gene_set_label}"))
        run_weighted_limma_suite(
            combined_pred.loc[gene_set_overlap].copy(),
            combined_meta[["subtype", "patient_id"]],
            gene_set_out,
            overwrite,
            bundle=filter_prediction_bundle_to_genes(combined_bundle, gene_set_overlap),
            contrast="Death-C1",
            block_column="patient_id",
        )
