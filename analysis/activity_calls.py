"""Activity-odds-ratio threshold summaries shared by the benchmarking and validation groups."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from analysis.analysis_utils import (
    compute_activity_odds_ratio_off_curve,
    compute_activity_odds_ratio_on_curve,
    mdn_activity_odds_ratio_wide,
)
from analysis.pipeline_config import VALIDATION_PATIENT_CV_COHORTS
from analysis.plot_utils import active_confidence_threshold_plot, inactive_confidence_threshold_plot
from analysis.common import ACTIVE_CALL_TARGET_PPV, INACTIVE_CALL_TARGET_NPV, maybe

__all__ = [
    'ONOFF_THRESHOLD',
    'compute_activity_odds_ratio_summary_wide',
    'compute_patient_cv_activity_thresholds',
    'flatten_activity_odds_ratio_pairs',
    'model_activity_odds_ratio_block',
    'write_pooled_benchmark_threshold_artifacts',
]


def compute_activity_odds_ratio_summary_wide(
    truth_wide: pd.DataFrame,
    activity_odds_ratio_wide: Optional[pd.DataFrame],
    *,
    target_ppv: float = ACTIVE_CALL_TARGET_PPV,
    target_npv: float = INACTIVE_CALL_TARGET_NPV,
    threshold: float = 2.0,
    require_gene_crosses_threshold: bool = True,
) -> Optional[Dict[str, Any]]:
    """Compute pooled lower/upper AOR threshold summaries on overlapping truth pairs."""
    if activity_odds_ratio_wide is None or truth_wide.empty:
        return None

    flattened = flatten_activity_odds_ratio_pairs(
        truth_wide,
        activity_odds_ratio_wide,
        threshold=threshold,
        require_gene_crosses_threshold=require_gene_crosses_threshold,
    )
    if flattened is None:
        return None

    on_curve = compute_activity_odds_ratio_on_curve(
        flattened["truth_flat"],
        flattened["activity_odds_ratio_flat"],
        threshold=threshold,
        target_ppv=target_ppv,
    )
    off_curve = compute_activity_odds_ratio_off_curve(
        flattened["truth_flat"],
        flattened["activity_odds_ratio_flat"],
        threshold=threshold,
        target_npv=target_npv,
    )
    if len(on_curve.get("threshold", [])) == 0 or len(off_curve.get("threshold", [])) == 0:
        return None
    return {
        "on_curve": on_curve,
        "off_curve": off_curve,
        "upper_threshold": float(on_curve["selected_threshold"]),
        "lower_threshold": float(off_curve["selected_threshold"]),
        "n_threshold_genes": int(flattened["n_threshold_genes"]),
        "n_threshold_samples": int(flattened["n_threshold_samples"]),
    }


def flatten_activity_odds_ratio_pairs(
    truth_wide: pd.DataFrame,
    activity_odds_ratio_wide: Optional[pd.DataFrame],
    *,
    threshold: float = 2.0,
    require_gene_crosses_threshold: bool = True,
) -> Optional[Dict[str, Any]]:
    """Return finite pooled truth/AOR pairs after the shared gene-selection filter."""
    if activity_odds_ratio_wide is None or truth_wide.empty:
        return None

    common_genes = truth_wide.index.intersection(activity_odds_ratio_wide.index)
    common_samples = truth_wide.columns.intersection(activity_odds_ratio_wide.columns)
    if len(common_genes) == 0 or len(common_samples) == 0:
        return None

    if require_gene_crosses_threshold:
        truth_common = truth_wide.loc[common_genes, common_samples].astype(float)
        crosses = (truth_common.min(axis=1) < threshold) & (truth_common.max(axis=1) >= threshold)
        common_genes = truth_common.index[crosses.fillna(False)]
        if len(common_genes) == 0:
            return None

    truth_flat = truth_wide.loc[common_genes, common_samples].to_numpy(dtype=np.float64).ravel()
    aor_flat = activity_odds_ratio_wide.loc[common_genes, common_samples].to_numpy(dtype=np.float64).ravel()
    valid = np.isfinite(truth_flat) & np.isfinite(aor_flat)
    if int(valid.sum()) < 10:
        return None
    return {
        "truth_flat": truth_flat[valid],
        "activity_odds_ratio_flat": aor_flat[valid],
        "n_threshold_genes": int(len(common_genes)),
        "n_threshold_samples": int(len(common_samples)),
    }


def model_activity_odds_ratio_block(
    truth_wide: pd.DataFrame,
    pred_wide: pd.DataFrame,
    mdn_tables: Dict[str, Optional[pd.DataFrame]],
    candidate_genes: Sequence[str],
) -> Optional[Tuple[pd.DataFrame, pd.DataFrame]]:
    """Return aligned truth and AOR surfaces for one benchmarking model block."""
    required_keys = (
        "p0_wide",
        "pi_gamma_wide",
        "pi_normal_wide",
    )
    if not all(mdn_tables.get(key) is not None for key in required_keys):
        return None

    common_genes = [gene_name for gene_name in candidate_genes if gene_name in pred_wide.index]
    common_samples = [sample_name for sample_name in pred_wide.columns if sample_name in truth_wide.columns]
    if len(common_genes) < 5 or len(common_samples) < 3:
        return None

    mdn_genes = [
        gene_name
        for gene_name in common_genes
        if all(gene_name in mdn_tables[key].index for key in required_keys)
    ]
    mdn_samples = [
        sample_name
        for sample_name in common_samples
        if all(sample_name in mdn_tables[key].columns for key in required_keys)
    ]
    if len(mdn_genes) < 5 or len(mdn_samples) < 3:
        return None

    truth_active = truth_wide.loc[mdn_genes, mdn_samples]
    activity_odds_ratio = mdn_activity_odds_ratio_wide(
        mdn_tables["p0_wide"].loc[mdn_genes, mdn_samples],
        mdn_tables["pi_gamma_wide"].loc[mdn_genes, mdn_samples],
        mdn_tables["pi_normal_wide"].loc[mdn_genes, mdn_samples],
    )
    return truth_active, activity_odds_ratio


def write_pooled_benchmark_threshold_artifacts(
    pooled_pairs: Dict[str, Dict[str, List[np.ndarray]]],
    out_dir: str,
    overwrite: bool,
    model_order: Sequence[str],
) -> None:
    """Write one pooled active and inactive AOR threshold sweep for Benchmarking_Patient."""
    threshold_curves: Dict[str, Dict[str, Any]] = {}
    inactive_threshold_curves: Dict[str, Dict[str, Any]] = {}
    for model_name in model_order:
        pair_blocks = pooled_pairs.get(model_name)
        if pair_blocks is None:
            continue
        truth_blocks = pair_blocks.get("truth_flat") or []
        aor_blocks = pair_blocks.get("activity_odds_ratio_flat") or []
        if not truth_blocks or not aor_blocks:
            continue

        truth_flat = np.concatenate(truth_blocks)
        aor_flat = np.concatenate(aor_blocks)
        if truth_flat.size < 10 or aor_flat.size < 10:
            continue

        threshold_curves[model_name] = compute_activity_odds_ratio_on_curve(
            truth_flat,
            aor_flat,
            threshold=ONOFF_THRESHOLD,
            target_ppv=ACTIVE_CALL_TARGET_PPV,
        )
        inactive_threshold_curves[model_name] = compute_activity_odds_ratio_off_curve(
            truth_flat,
            aor_flat,
            threshold=ONOFF_THRESHOLD,
            target_npv=INACTIVE_CALL_TARGET_NPV,
        )

    if threshold_curves:
        curve_rows: List[Dict[str, Any]] = []
        summary_rows: List[Dict[str, Any]] = []
        for model_name in model_order:
            curve = threshold_curves.get(model_name)
            pair_blocks = pooled_pairs.get(model_name)
            if curve is None or pair_blocks is None:
                continue
            n_pairs = int(sum(len(block) for block in pair_blocks.get("truth_flat", [])))
            for threshold_value, coverage_value, ppv_value, fdr_value, n_predicted_on in zip(
                curve["threshold"],
                curve["coverage"],
                curve["ppv"],
                curve["fdr"],
                curve["n_predicted_on"],
            ):
                curve_rows.append(
                    {
                        "model": model_name,
                        "activity_odds_ratio_threshold": float(threshold_value),
                        "coverage": float(coverage_value),
                        "ppv": float(ppv_value),
                        "fdr": float(fdr_value),
                        "n_predicted_on": int(n_predicted_on),
                        "n_pairs": n_pairs,
                    }
                )
            summary_rows.append(
                {
                    "model": model_name,
                    "target_ppv": float(curve["target_ppv"]),
                    "target_met": bool(curve["target_met"]),
                    "selected_activity_odds_ratio_threshold": float(curve["selected_threshold"]),
                    "selected_coverage": float(curve["selected_coverage"]),
                    "selected_ppv": float(curve["selected_ppv"]),
                    "selected_fdr": float(curve["selected_fdr"]),
                    "selected_n_predicted_on": int(curve["selected_n_predicted_on"]),
                    "n_total": int(curve["n_total"]),
                    "n_true_on": int(curve["n_true_on"]),
                    "n_pairs": n_pairs,
                }
            )

        pd.DataFrame(curve_rows).to_csv(
            os.path.join(out_dir, "ActiveConfidenceCurve.tsv"),
            sep="\t",
            index=False,
        )
        pd.DataFrame(summary_rows).to_csv(
            os.path.join(out_dir, "ActiveConfidenceThreshold.tsv"),
            sep="\t",
            index=False,
        )
        maybe(
            active_confidence_threshold_plot,
            overwrite,
            threshold_curves,
            os.path.join(out_dir, "ActiveConfidenceThreshold"),
            title="Benchmarking Patient (SUBSET) — Active Threshold (AOR)",
            model_order=list(model_order),
        )

    if inactive_threshold_curves:
        curve_rows = []
        summary_rows = []
        for model_name in model_order:
            curve = inactive_threshold_curves.get(model_name)
            pair_blocks = pooled_pairs.get(model_name)
            if curve is None or pair_blocks is None:
                continue
            n_pairs = int(sum(len(block) for block in pair_blocks.get("truth_flat", [])))
            for threshold_value, coverage_value, npv_value, for_value, n_predicted_off in zip(
                curve["threshold"],
                curve["coverage"],
                curve["npv"],
                curve["for"],
                curve["n_predicted_off"],
            ):
                curve_rows.append(
                    {
                        "model": model_name,
                        "activity_odds_ratio_threshold": float(threshold_value),
                        "coverage": float(coverage_value),
                        "npv": float(npv_value),
                        "for": float(for_value),
                        "n_predicted_off": int(n_predicted_off),
                        "n_pairs": n_pairs,
                    }
                )
            summary_rows.append(
                {
                    "model": model_name,
                    "target_npv": float(curve["target_npv"]),
                    "target_met": bool(curve["target_met"]),
                    "selected_activity_odds_ratio_threshold": float(curve["selected_threshold"]),
                    "selected_coverage": float(curve["selected_coverage"]),
                    "selected_npv": float(curve["selected_npv"]),
                    "selected_for": float(curve["selected_for"]),
                    "selected_n_predicted_off": int(curve["selected_n_predicted_off"]),
                    "n_total": int(curve["n_total"]),
                    "n_true_off": int(curve["n_true_off"]),
                    "n_pairs": n_pairs,
                }
            )

        pd.DataFrame(curve_rows).to_csv(
            os.path.join(out_dir, "InactiveConfidenceCurve.tsv"),
            sep="\t",
            index=False,
        )
        pd.DataFrame(summary_rows).to_csv(
            os.path.join(out_dir, "InactiveConfidenceThreshold.tsv"),
            sep="\t",
            index=False,
        )
        maybe(
            inactive_confidence_threshold_plot,
            overwrite,
            inactive_threshold_curves,
            os.path.join(out_dir, "InactiveConfidenceThreshold"),
            title="Benchmarking Patient (SUBSET) — Inactive Threshold (AOR)",
            model_order=list(model_order),
        )


def compute_patient_cv_activity_thresholds(
    cv_full: Dict[str, Any],
    cohort_map: Dict[str, str],
    *,
    target_ppv: float = ACTIVE_CALL_TARGET_PPV,
    target_npv: float = INACTIVE_CALL_TARGET_NPV,
    threshold: float = 2.0,
) -> Optional[Dict[str, Any]]:
    """Compute the shared UB/LB AOR thresholds from pooled patient CV OOF data."""
    truth_wide = cv_full.get("truth_wide")
    activity_odds_ratio_wide = cv_full.get("activity_odds_ratio_wide")
    if truth_wide is None or activity_odds_ratio_wide is None:
        return None

    keep_samples = [
        sample_name
        for sample_name in truth_wide.columns
        if cohort_map.get(str(sample_name)) in VALIDATION_PATIENT_CV_COHORTS
    ]
    if not keep_samples:
        return None

    truth_patient = truth_wide.loc[:, keep_samples]
    aor_patient = activity_odds_ratio_wide.loc[:, [sample for sample in keep_samples if sample in activity_odds_ratio_wide.columns]]
    return compute_activity_odds_ratio_summary_wide(
        truth_patient,
        aor_patient,
        target_ppv=target_ppv,
        target_npv=target_npv,
        threshold=threshold,
    )


# ---------------------------------------------------------------------------
# ROC on/off gene calling helpers
# ---------------------------------------------------------------------------

ONOFF_THRESHOLD = 2.0  # log2(CPM+1) threshold for on/off calling
