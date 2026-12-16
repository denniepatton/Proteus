"""PAM50 intrinsic-subtype scoring of predicted expression (genefu)."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from analysis.analysis_utils import ensure_dir, MIN_CORRELATION_N, pam50_classify_genefu
from analysis.enrichment_utils import prepare_expression_matrix_for_scores as _prepare_expression_matrix_for_scores
from analysis.plot_utils import confusion_matrix_heatmap, roc_gene_calling
from analysis.common import (
    analysis_safe_name,
    compute_score_roc_curve,
    CROSSCOHORT_DRAW_ORDER,
    maybe,
    print_sample_name_list,
    report_sample_drops,
    zscore_series,
)
from analysis.crpc_ra import crosscohort_score_scatter
from analysis.oof_diagnostics import truth_pred_correlation_values

__all__ = ['run_pam50_analysis']


# ---------------------------------------------------------------------------
# Discovery_Patient: PAM50 intrinsic-subtype classification helpers
# ---------------------------------------------------------------------------


def _normalize_pam50_reference_label(label: Any) -> Optional[str]:
    """Normalize external PAM50-like labels to the genefu display convention."""
    if pd.isna(label):
        return None
    label_str = str(label)
    if label_str == "Her2":
        return "HER2"
    return label_str


def _select_pam50_result(
    pam50_results: Dict[str, pd.DataFrame],
) -> Optional[Tuple[str, pd.DataFrame]]:
    """Select the single active genefu PAM50 result table."""
    for variant_name, variant_df in pam50_results.items():
        if variant_df is not None and not variant_df.empty and "sample" in variant_df.columns:
            return variant_name, variant_df
    return None


def _pam50_primary_score_columns(score_columns: Sequence[str]) -> List[str]:
    """Choose the primary continuous PAM50 score family for downstream comparison."""
    score_columns = [column for column in score_columns if not str(column).endswith("_Normal")]
    corr_cols = sorted(column for column in score_columns if column.startswith("corr_"))
    if corr_cols:
        return corr_cols
    return sorted(column for column in score_columns if column.startswith("proba_"))


def _filter_pam50_normal(pred_indexed: pd.DataFrame, *, context: str) -> pd.DataFrame:
    """Report genefu Normal calls without dropping patients from saved score tables."""
    if "predicted_subtype" not in pred_indexed.columns:
        return pred_indexed
    normal_mask = pred_indexed["predicted_subtype"].astype(str).str.casefold() == "normal"
    n_normal = int(normal_mask.sum())
    if n_normal:
        print(f"    PAM50 {context}: flagged {n_normal} Normal calls; excluding them only from subtype-based comparisons")
        print_sample_name_list(
            pred_indexed.index[normal_mask].tolist(),
            prefix="      Normal-call samples: ",
        )
    return pred_indexed.copy()


def _plot_pam50_score_scatter(
    truth_scores: pd.DataFrame,
    pred_scores: pd.DataFrame,
    out_path: str,
    *,
    title: str,
    sample_meta: Optional[pd.DataFrame] = None,
    color_column: str = "cohort",
    legend_title: str = "Cohort",
    fixed_square_limit: Optional[float] = None,
) -> None:
    """Plot one truth-vs-predicted PAM50 score scatter per subtype score."""

    score_columns = [column for column in truth_scores.columns if column in pred_scores.columns]
    if not score_columns:
        return

    for column in score_columns:
        truth_values = pd.to_numeric(truth_scores[column], errors="coerce")
        pred_values = pd.to_numeric(pred_scores[column], errors="coerce")
        subtype_name = column.split("_", 1)[1] if "_" in column else column
        shared = truth_values.index.intersection(pred_values.index)
        if sample_meta is not None:
            shared = shared.intersection(sample_meta.index)
        if len(shared) < MIN_CORRELATION_N:
            continue

        crosscohort_score_scatter(
            truth_values.loc[shared],
            pred_values.loc[shared],
            sample_meta.loc[shared] if sample_meta is not None else pd.DataFrame(index=shared),
            f"{out_path}_{analysis_safe_name(subtype_name)}",
            title=f"{title}: {subtype_name}",
            x_label="Truth PAM50 score",
            y_label="Predicted PAM50 score",
            color_column=color_column,
            legend_title=legend_title,
            show_identity_line=False,
            fit_line_color="#000000",
            fixed_square_limit=fixed_square_limit,
        )


_PAM50_ROC_SUBTYPES: Tuple[str, ...] = ("Basal", "LumA", "LumB")


def _pam50_score_roc_by_cohort(
    truth_scores: pd.DataFrame,
    pred_scores: pd.DataFrame,
    sample_meta: pd.DataFrame,
    pam50_root: str,
    overwrite: bool,
    *,
    cohort_label: str,
    variant_name: str,
) -> None:
    """One-vs-rest PAM50 ROC per cohort.

    Truth labels come from the dominant RNA-Seq PAM50 score among the
    Basal/LumA/LumB family; the predicted PAM50 score for each subtype is the
    continuous classifier ranked against a Subtype-vs-rest binary truth.
    """
    if sample_meta is None or "cohort" not in sample_meta.columns:
        return

    subtype_to_column: Dict[str, str] = {}
    for column in truth_scores.columns:
        if column not in pred_scores.columns:
            continue
        subtype_name = column.split("_", 1)[1] if "_" in column else column
        if subtype_name in _PAM50_ROC_SUBTYPES:
            subtype_to_column[subtype_name] = column
    restricted_subtypes = [name for name in _PAM50_ROC_SUBTYPES if name in subtype_to_column]
    if len(restricted_subtypes) < 2:
        print(f"    [skip] PAM50 ROC {cohort_label}: fewer than 2 of Basal/LumA/LumB scores present")
        return
    restricted_columns = [subtype_to_column[name] for name in restricted_subtypes]

    # Dominant RNA-Seq subtype restricted to the Basal/LumA/LumB score family.
    truth_restricted = truth_scores[restricted_columns].apply(pd.to_numeric, errors="coerce")
    truth_restricted = truth_restricted.dropna(how="all")
    if truth_restricted.empty:
        print(f"    [skip] PAM50 ROC {cohort_label}: no finite truth scores")
        return
    column_to_subtype = {subtype_to_column[name]: name for name in restricted_subtypes}
    dominant_truth = truth_restricted.idxmax(axis=1).map(column_to_subtype)

    roc_out = ensure_dir(os.path.join(pam50_root, "PAM50_ROC"))
    cohort_order = [cohort for cohort in CROSSCOHORT_DRAW_ORDER]
    input_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []
    for subtype_name in restricted_subtypes:
        score_column = subtype_to_column[subtype_name]
        curves: Dict[str, Tuple] = {}
        for cohort in cohort_order:
            cohort_samples = sample_meta.index[sample_meta["cohort"].astype(str) == cohort]
            shared = [
                sample for sample in cohort_samples
                if sample in dominant_truth.index and sample in pred_scores.index
            ]
            labels: List[int] = []
            scores: List[float] = []
            for sample in shared:
                pred_val = pd.to_numeric(
                    pd.Series([pred_scores.loc[sample, score_column]]), errors="coerce"
                ).iloc[0]
                if not np.isfinite(pred_val):
                    continue
                is_subtype = int(str(dominant_truth.loc[sample]) == subtype_name)
                labels.append(is_subtype)
                scores.append(float(pred_val))
                input_rows.append(
                    {
                        "subtype": subtype_name,
                        "cohort": cohort,
                        "sample": str(sample),
                        "dominant_truth_subtype": str(dominant_truth.loc[sample]),
                        "is_subtype": is_subtype,
                        "predicted_score": float(pred_val),
                    }
                )
            curve = compute_score_roc_curve(labels, scores)
            if curve is not None:
                curves[cohort] = curve
                summary_rows.append(
                    {
                        "subtype": subtype_name,
                        "cohort": cohort,
                        "auc": float(curve[2]),
                        "n_samples": int(curve[3]),
                        "n_positive": int(np.sum(labels)),
                    }
                )
            else:
                print(f"    [warn] Skipping PAM50 {subtype_name} ROC for {cohort}: insufficient class balance")
        if curves:
            maybe(
                roc_gene_calling,
                overwrite,
                curves,
                os.path.join(roc_out, f"pam50_roc_{analysis_safe_name(subtype_name)}"),
                title=f"PAM50 ROC — {subtype_name} vs rest ({cohort_label}, {variant_name})",
                model_order=cohort_order,
            )

    if input_rows:
        pd.DataFrame(input_rows).to_csv(
            os.path.join(roc_out, "pam50_roc_inputs.tsv"), sep="\t", index=False
        )
    if summary_rows:
        pd.DataFrame(summary_rows).to_csv(
            os.path.join(roc_out, "pam50_roc_auc_summary.tsv"), sep="\t", index=False
        )


def run_pam50_analysis(
    pred_wide: pd.DataFrame,
    out_dir: str,
    overwrite: bool,
    *,
    cohort_label: str,
    tag: str = "",
    truth_wide: Optional[pd.DataFrame] = None,
    reference_subtypes: Optional[pd.Series] = None,
    reference_label: Optional[str] = None,
    emit_truth_vs_pred_confusion: bool = True,
    emit_score_roc: bool = False,
    sample_meta: Optional[pd.DataFrame] = None,
) -> None:
    """Run PAM50 classification and score comparisons for a cohort."""
    pred_for_scores = _prepare_expression_matrix_for_scores(
        pred_wide,
        context=f"PAM50 predicted {cohort_label}",
    )
    if pred_for_scores.empty:
        print(f"    [skip] PAM50 {cohort_label}: no scored genes available")
        return

    pam50_results = pam50_classify_genefu(pred_for_scores)

    selected_pred = _select_pam50_result(pam50_results)
    if selected_pred is None:
        print(f"    [skip] PAM50 {cohort_label}: genefu returned no classifications")
        return

    variant_name, pred_classified = selected_pred
    variant_safe = analysis_safe_name(variant_name)
    variant_out = ensure_dir(os.path.join(out_dir, f"PAM50{tag}", variant_safe))

    pred_indexed = pred_classified.drop_duplicates(subset="sample").set_index("sample")
    pred_indexed = pred_indexed.reindex(pred_for_scores.columns)
    pred_indexed.index.name = "sample"
    missing_classification_samples = pred_indexed.index[pred_indexed["predicted_subtype"].isna()].astype(str).tolist()
    pred_indexed = _filter_pam50_normal(pred_indexed, context=cohort_label)
    reason_by_sample = {
        sample_name: "no genefu classification"
        for sample_name in missing_classification_samples
    }
    report_sample_drops(
        f"PAM50 {cohort_label} predicted classification",
        pred_for_scores.columns.tolist(),
        pred_indexed.index.tolist(),
        reason_by_sample=reason_by_sample,
    )
    pred_indexed.reset_index().to_csv(
        os.path.join(variant_out, "pam50_classification_predicted.tsv"),
        sep="\t",
        index=False,
    )

    pred_score_columns = _pam50_primary_score_columns(pred_indexed.columns)
    if pred_score_columns:
        pred_indexed[pred_score_columns].to_csv(
            os.path.join(variant_out, "pam50_scores_predicted.tsv"),
            sep="\t",
        )

    print(
        f"    PAM50 {variant_name}: saved predicted classifications for {int(pred_indexed['predicted_subtype'].notna().sum())} samples"
    )

    if truth_wide is not None:
        truth_for_scores = _prepare_expression_matrix_for_scores(
            truth_wide,
            context=f"PAM50 truth {cohort_label}",
        )
        if truth_for_scores.empty:
            print(f"    [skip] PAM50 {cohort_label}: truth matrix has no scored genes")
            return

        selected_truth = _select_pam50_result(pam50_classify_genefu(truth_for_scores))
        if selected_truth is None:
            print(f"    [skip] PAM50 {cohort_label}: truth genefu classification failed")
            return

        _, truth_classified = selected_truth
        truth_indexed = truth_classified.drop_duplicates(subset="sample").set_index("sample")
        matched_samples = [sample for sample in truth_indexed.index if sample in pred_indexed.index]
        if not matched_samples:
            print(f"    [skip] PAM50 {cohort_label}: no overlapping truth/predicted classifications")
            return

        truth_common = truth_indexed.reindex(matched_samples)
        pred_common = pred_indexed.reindex(matched_samples)
        truth_common.index.name = "sample"
        truth_common.reset_index().to_csv(
            os.path.join(variant_out, "pam50_classification_truth.tsv"),
            sep="\t",
            index=False,
        )

        shared_score_columns = _pam50_primary_score_columns(
            [column for column in truth_common.columns if column in pred_common.columns]
        )
        if shared_score_columns:
            truth_scores = truth_common[shared_score_columns].apply(pd.to_numeric, errors="coerce")
            pred_scores = pred_common[shared_score_columns].apply(pd.to_numeric, errors="coerce")
            truth_scores.to_csv(os.path.join(variant_out, "pam50_scores_truth.tsv"), sep="\t")

            score_rows: List[Dict[str, Any]] = []
            flat_truth: List[np.ndarray] = []
            flat_pred: List[np.ndarray] = []
            score_type = shared_score_columns[0].split("_", 1)[0]
            for column in shared_score_columns:
                truth_values = truth_scores[column]
                pred_values = pred_scores[column]
                valid = truth_values.notna() & pred_values.notna()
                row: Dict[str, Any] = {
                    "score_type": score_type,
                    "score_column": column,
                    "subtype": column.split("_", 1)[1] if "_" in column else column,
                    "n_samples": int(valid.sum()),
                    "pearson_r": np.nan,
                    "pearson_p": np.nan,
                    "spearman_rho": np.nan,
                    "spearman_p": np.nan,
                    "mae": np.nan,
                }
                if int(valid.sum()) >= MIN_CORRELATION_N:
                    truth_valid = truth_values.loc[valid]
                    pred_valid = pred_values.loc[valid]
                    _, row["pearson_r"], row["pearson_p"], row["spearman_rho"], row["spearman_p"] = truth_pred_correlation_values(
                        truth_valid.values,
                        pred_valid.values,
                    )
                    row["mae"] = float((truth_valid - pred_valid).abs().mean())
                    flat_truth.append(truth_valid.to_numpy(dtype=float))
                    flat_pred.append(pred_valid.to_numpy(dtype=float))
                score_rows.append(row)

            if flat_truth and flat_pred:
                flat_truth_values = np.concatenate(flat_truth)
                flat_pred_values = np.concatenate(flat_pred)
                if flat_truth_values.size >= MIN_CORRELATION_N and flat_pred_values.size >= MIN_CORRELATION_N:
                    _, all_pearson_r, all_pearson_p, all_spearman_rho, all_spearman_p = truth_pred_correlation_values(
                        flat_truth_values,
                        flat_pred_values,
                    )
                    score_rows.append({
                        "score_type": score_type,
                        "score_column": "all_scores",
                        "subtype": "All",
                        "n_samples": int(flat_truth_values.size),
                        "pearson_r": all_pearson_r,
                        "pearson_p": all_pearson_p,
                        "spearman_rho": all_spearman_rho,
                        "spearman_p": all_spearman_p,
                        "mae": float(np.mean(np.abs(flat_truth_values - flat_pred_values))),
                    })

            pd.DataFrame(score_rows).to_csv(
                os.path.join(variant_out, "pam50_score_correlations.tsv"),
                sep="\t",
                index=False,
            )
            maybe(
                _plot_pam50_score_scatter,
                overwrite,
                truth_scores,
                pred_scores,
                os.path.join(variant_out, "pam50_score_scatter_truth_vs_pred_raw"),
                title=f"PAM50 truth vs predicted scores (raw) — {cohort_label} ({variant_name})",
                sample_meta=sample_meta,
            )
            truth_scores_z = truth_scores.apply(zscore_series, axis=0)
            pred_scores_z = pred_scores.apply(zscore_series, axis=0)
            maybe(
                _plot_pam50_score_scatter,
                overwrite,
                truth_scores_z,
                pred_scores_z,
                os.path.join(variant_out, "pam50_score_scatter_truth_vs_pred_zscore"),
                title=f"PAM50 truth vs predicted scores (z-score) — {cohort_label} ({variant_name})",
                sample_meta=sample_meta,
                fixed_square_limit=3.0,
            )

            if emit_score_roc:
                _pam50_score_roc_by_cohort(
                    truth_scores,
                    pred_scores,
                    sample_meta if sample_meta is not None else pd.DataFrame(),
                    os.path.join(out_dir, f"PAM50{tag}"),
                    overwrite,
                    cohort_label=cohort_label,
                    variant_name=variant_name,
                )

        if not emit_truth_vs_pred_confusion:
            print(f"    PAM50 {cohort_label}: saved pooled truth-vs-predicted subtype score comparisons")
            return

        comparison_df = pd.DataFrame({
            "sample": matched_samples,
            "truth_subtype": truth_common["predicted_subtype"].values,
            "predicted_subtype": pred_common["predicted_subtype"].values,
        }).dropna()
        comparison_df = comparison_df.loc[
            (comparison_df["truth_subtype"].astype(str).str.casefold() != "normal")
            & (comparison_df["predicted_subtype"].astype(str).str.casefold() != "normal")
        ]
        if comparison_df.empty:
            print(f"    [skip] PAM50 {cohort_label}: no truth/pred subtype pairs to compare")
            return

        comparison_df["match"] = comparison_df["truth_subtype"] == comparison_df["predicted_subtype"]
        comparison_df.to_csv(
            os.path.join(variant_out, "pam50_classification_truth_vs_pred.tsv"),
            sep="\t",
            index=False,
        )
        pd.DataFrame([
            {
                "comparison": "truth_vs_predicted",
                "n_samples": int(len(comparison_df)),
                "accuracy": float(comparison_df["match"].mean()),
            }
        ]).to_csv(
            os.path.join(variant_out, "pam50_classification_summary.tsv"),
            sep="\t",
            index=False,
        )

        class_order = [
            subtype for subtype in sorted(set(comparison_df["truth_subtype"]) | set(comparison_df["predicted_subtype"]))
            if str(subtype).casefold() != "normal"
        ]
        maybe(
            confusion_matrix_heatmap,
            overwrite,
            comparison_df["truth_subtype"].values,
            comparison_df["predicted_subtype"].values,
            os.path.join(variant_out, "pam50_confusion_matrix_truth_vs_pred"),
            class_order=class_order,
            title=f"PAM50 truth vs predicted — {cohort_label} ({variant_name})",
        )
        print(
            f"    PAM50 {cohort_label}: {int(comparison_df['match'].sum())}/{len(comparison_df)} truth-vs-pred subtype matches"
        )
        return

    if reference_subtypes is None:
        return

    reference_name = reference_label or "Reference subtype"
    reference_series = reference_subtypes.map(_normalize_pam50_reference_label)
    matched_reference_samples = [sample for sample in pred_indexed.index if sample in reference_series.index]
    if not matched_reference_samples:
        print(f"    [skip] PAM50 {cohort_label}: no {reference_name.lower()} labels overlap predictions")
        return

    reference_common = reference_series.reindex(matched_reference_samples)
    pred_reference = pred_indexed.reindex(matched_reference_samples)
    comparison_df = pd.DataFrame({
        "sample": matched_reference_samples,
        "reference_subtype": reference_common.values,
        "predicted_subtype": pred_reference["predicted_subtype"].values,
    }).dropna()
    comparison_df = comparison_df.loc[
        (comparison_df["reference_subtype"].astype(str).str.casefold() != "normal")
        & (comparison_df["predicted_subtype"].astype(str).str.casefold() != "normal")
    ]
    if comparison_df.empty:
        print(f"    [skip] PAM50 {cohort_label}: no {reference_name.lower()} subtype pairs to compare")
        return

    comparison_df["match"] = comparison_df["reference_subtype"] == comparison_df["predicted_subtype"]
    comparison_df.to_csv(
        os.path.join(variant_out, "pam50_classification_reference_vs_pred.tsv"),
        sep="\t",
        index=False,
    )
    pd.DataFrame([
        {
            "comparison": "reference_vs_predicted",
            "reference_label": reference_name,
            "n_samples": int(len(comparison_df)),
            "accuracy": float(comparison_df["match"].mean()),
        }
    ]).to_csv(
        os.path.join(variant_out, "pam50_classification_summary.tsv"),
        sep="\t",
        index=False,
    )

    class_order = [
        subtype for subtype in sorted(set(comparison_df["reference_subtype"]) | set(comparison_df["predicted_subtype"]))
        if str(subtype).casefold() != "normal"
    ]
    maybe(
        confusion_matrix_heatmap,
        overwrite,
        comparison_df["reference_subtype"].values,
        comparison_df["predicted_subtype"].values,
        os.path.join(variant_out, "pam50_confusion_matrix_reference_vs_pred"),
        class_order=class_order,
        title=f"PAM50 {reference_name} vs predicted — {cohort_label} ({variant_name})",
    )
    print(
        f"    PAM50 {cohort_label}: {int(comparison_df['match'].sum())}/{len(comparison_df)} {reference_name.lower()} subtype matches"
    )
