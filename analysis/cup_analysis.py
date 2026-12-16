"""CUP validation on frozen TDS predictions: matched RNA, activity calls, programs and IHC markers.

Nothing is fitted here. Matched-RNA agreement, activity ROC with operating
points, and the IHC markers (AUROC of the activity odds ratio, AOR by IHC
status, and the RNA / prediction / IHC correlation heatmap) are written beside
the audit tables.
"""

from __future__ import annotations

from math import comb
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import fisher_exact, rankdata, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from analysis.analysis_utils import (
    MIN_CORRELATION_N,
    _ONOFF_THRESHOLD_DEFAULT,
    benjamini_hochberg,
    compute_gene_variance,
    compute_onoff_confusion,
    compute_subset_metrics,
    gene_level_metrics,
    get_gene_list,
    load_holdout_predictions_proteus_full,
    load_truth,
    sample_level_metrics,
)
from analysis.enrichment_utils import (
    compute_ssgsea_score_matrix,
    prepare_expression_matrix_for_scores,
)
from analysis import estimands as est
from analysis.common import RunSettings
from analysis.ihc import ihc_heatmap
from analysis.plot_utils import (
    binary_status_boxplot,
    interval_forest,
    roc_gene_calling,
    sample_scatter,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
_PREDICTION_PATH = PROJECT_ROOT / "results_holdout/BioDVN/CUP/predictions_tumor.tsv"
_PATIENT_PATH = PROJECT_ROOT / "reference/CUPS_patient_TFx.tsv"
_MARKER_PATH = PROJECT_ROOT / "reference/CUPS_protein_markers.tsv"
_BOOTSTRAP_REPLICATES = 2000
_SEED = 42
_TFX_COLUMNS = ("tfx_primary_fraction", "tfx_fig6d_ctdna_fraction")
_ACTIVITY_METRICS = (
    "auroc", "auprc", "ppv", "npv", "sensitivity", "specificity", "coverage",
)

# Symbol equivalents of the existing shortlist, including its PART1 mapping.
_REFERENCE_PROGRAMS: dict[str, list[str]] = {
    "ARG.10": ["KLK3", "FKBP5", "KLK2", "NKX3-1", "TMPRSS2", "PMEPA1", "ALDH1A3", "PLPP1", "PART1", "STEAP4"],
    "NE.10": ["SYP", "CHGA", "CHGB", "NKX2-1", "ENO2", "ELAVL4", "SCG3", "PCSK1", "SCN3A", "CHRNB2"],
}

# Frozen before association analysis. These are overlapping phenotype panels,
# not validated tissue classifiers; the pancreatobiliary panel is nonspecific.
_EXPLORATORY_PROGRAMS: dict[str, list[str]] = {
    "Prostate lineage": ["NKX3-1", "HOXB13", "KLK2", "KLK3", "ACPP", "FOLH1"],
    "Lung epithelial": ["NKX2-1", "NAPSA", "SFTPA1", "SFTPA2", "SFTPB", "SFTPC", "SCGB1A1"],
    "Intestinal": ["CDX1", "CDX2", "SATB2", "KRT20", "GPA33", "VIL1", "FABP1", "TFF3"],
    "Gastric": ["TFF1", "TFF2", "GKN1", "GKN2", "MUC5AC", "MUC6", "CLDN18"],
    "Pancreatobiliary-like": ["KRT7", "KRT19", "SOX9", "MUC1", "S100P", "KRT17", "SFN"],
    "Urothelial": ["UPK1A", "UPK1B", "UPK2", "UPK3A", "GATA3", "FOXA1", "PPARG"],
    "Immune": ["PTPRC", "CD3D", "CD3E", "CD79A", "MS4A1", "LST1", "TYROBP"],
    "Stromal": ["COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "FAP", "PDGFRA"],
}


def _require_columns(table: pd.DataFrame, columns: set[str], context: str) -> None:
    missing = sorted(columns.difference(table.columns))
    if missing:
        raise ValueError(f"CUP {context}: missing required columns {missing}")


def _require_unique(table: pd.DataFrame, columns: list[str], context: str) -> None:
    duplicates = table.duplicated(columns, keep=False)
    if duplicates.any():
        examples = table.loc[duplicates, columns].head(5).to_dict("records")
        raise ValueError(f"CUP {context}: duplicate observations {examples}")


def _boolean_column(values: pd.Series, context: str) -> pd.Series:
    parsed = values.astype(str).str.lower().map({"true": True, "false": False})
    if parsed.isna().any():
        raise ValueError(f"CUP {context}: expected explicit true/false values")
    return parsed.astype(bool)


def _write_table(table: pd.DataFrame, out_dir: Path, name: str, *, index: bool = False) -> None:
    table.to_csv(out_dir / f"{name}.tsv", sep="\t", index=index, na_rep="NA")


def _read_reference_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Patient mapping (indexed by cfDNA sample) and protein-marker observations, validated for internal consistency."""
    reference = pd.read_csv(_PATIENT_PATH, sep="\t", dtype={"subject_id": str})
    _require_columns(reference, {
        "cfdna_sample_id", "cfdna_prj_id", "cup_id", "subject_id", "mapping_status",
        "matched_rna_available", "rna_prj_id", "rna_sample_id", "rna_bam",
        "post_sequencing_favoured_diagnosis", *_TFX_COLUMNS,
    }, "patient mapping")
    if reference[["cfdna_sample_id", "cfdna_prj_id"]].isna().any().any():
        raise ValueError("CUP patient mapping contains missing cfDNA identifiers")
    _require_unique(reference, ["cfdna_sample_id"], "cfDNA mapping")
    _require_unique(reference, ["cfdna_prj_id"], "PRJ mapping")
    if not reference["mapping_status"].isin(["confirmed_public_EGA", "unresolved"]).all():
        raise ValueError("CUP mapping_status must be confirmed_public_EGA or unresolved")
    reference["matched_rna_available"] = _boolean_column(reference["matched_rna_available"], "matched_rna_available")
    confirmed = reference["mapping_status"].eq("confirmed_public_EGA")
    if reference.loc[confirmed, ["cup_id", "subject_id"]].isna().any().any():
        raise ValueError("CUP confirmed mappings require CUP and subject identifiers")
    _require_unique(reference.loc[confirmed], ["cup_id"], "clinical patient mapping")
    _require_unique(reference.loc[confirmed], ["subject_id"], "clinical subject mapping")
    for column in _TFX_COLUMNS:
        reference[column] = pd.to_numeric(reference[column], errors="raise")
        values = reference[column].dropna()
        if not np.isfinite(values).all() or not values.between(0, 1).all():
            raise ValueError(f"CUP {column} must contain fractions in [0, 1] or NA")
    reference["clinical_join_eligible"] = confirmed
    for _, row in reference.iterrows():
        if row["cfdna_sample_id"] != f"202405_ctwgs_{row['cfdna_prj_id']}_tumor":
            raise ValueError(f"CUP inconsistent explicit cfDNA PRJ/sample mapping for {row['cfdna_sample_id']}")
    reference = reference.set_index("cfdna_sample_id")
    reference.index.name = "cfdna_sample_id"

    markers = pd.read_csv(_MARKER_PATH, sep="\t", dtype={"subject_id": str})
    _require_columns(markers, {
        "cfdna_sample_id", "cfdna_prj_id", "cup_id", "subject_id", "mapping_status",
        "marker", "gene_symbols", "assay_type", "expression_analysis_class",
        "status", "binary_positive", "source_conflict", "source_refs",
    }, "protein markers")
    if markers["cfdna_sample_id"].isna().any():
        raise ValueError("CUP marker rows require explicit cfDNA sample identifiers")
    unknown_samples = sorted(set(markers["cfdna_sample_id"]).difference(reference.index))
    if unknown_samples:
        raise ValueError(f"CUP marker samples absent from the patient mapping: {unknown_samples}")
    if markers["mapping_status"].ne(markers["cfdna_sample_id"].map(reference["mapping_status"])).any():
        raise ValueError("CUP marker mapping_status conflicts with the patient mapping")
    if (markers["marker"].notna() & markers["expression_analysis_class"].eq("unmapped_sample")).any():
        raise ValueError("CUP unmapped-sample placeholders cannot contain observed marker calls")
    _require_unique(markers, ["cfdna_sample_id", "marker"], "observed marker calls")
    markers["binary_positive"] = pd.to_numeric(markers["binary_positive"], errors="raise")
    if not markers["binary_positive"].dropna().isin([0, 1]).all():
        raise ValueError("CUP marker binary_positive must be 0, 1, or NA")
    markers["source_conflict"] = _boolean_column(markers["source_conflict"], "source_conflict")
    return reference, markers


def _rna_column(row: pd.Series, sample_id: str, truth_columns: pd.Index) -> str | None:
    """RNA label column of one patient: named by the cfDNA sample, the RNA sample or the RNA BAM."""
    candidates = [name for name in (sample_id, row["rna_sample_id"], row["rna_bam"]) if isinstance(name, str)]
    found = [name for name in dict.fromkeys(candidates) if name in truth_columns]
    if len(found) > 1:
        raise ValueError(f"CUP {sample_id}: more than one RNA column matches the mapping: {found}")
    return found[0] if found else None


def _load_inputs(out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Predictions, AOR, matched RNA truth, patient mapping and markers, joined on the keys actually present.

    The populations are derived, never asserted: every identifier seen in the
    reference table, the predictions or the marker table is listed in
    ``patient_join_audit.tsv`` with what it has and why it is or is not
    evaluable. Returned tables hold predicted samples only; RNA evaluation
    uses confirmed mappings that have both an RNA column and a prediction.
    """
    # The shared loader's pivot enforces unique sample-gene observations.
    bundle = load_holdout_predictions_proteus_full(str(_PREDICTION_PATH))
    prediction = bundle["pred_wide"].apply(pd.to_numeric, errors="raise")
    if prediction.index.hasnans or prediction.columns.hasnans:
        raise ValueError("CUP predictions contain missing sample or gene identifiers")
    aor = bundle["activity_odds_ratio_wide"]
    if not isinstance(aor, pd.DataFrame):
        raise ValueError("CUP requires frozen MDN mixture weights for AOR")
    aor = aor.reindex(index=prediction.index, columns=prediction.columns)
    for surface_name, table in (("expression", prediction), ("AOR", aor)):
        available = np.isfinite(table.to_numpy(dtype=float))
        print(
            f"    CUP {surface_name}: {int(available.sum()):,}/{available.size:,} finite values; "
            f"{int((~available).sum()):,} unavailable cells excluded by analysis-specific filtering"
        )

    reference, markers = _read_reference_tables()
    unmapped_predictions = sorted(set(prediction.columns).difference(reference.index))
    if unmapped_predictions:
        raise ValueError(f"CUP predictions without a row in {_PATIENT_PATH.name}: {unmapped_predictions}")
    truth_all = load_truth("CUP")
    if not truth_all.index.is_unique or not truth_all.columns.is_unique:
        raise ValueError("CUP RNA truth requires unique genes and sample columns")

    single_gene = markers["expression_analysis_class"].eq("single_gene") & markers["binary_positive"].notna() & ~markers["source_conflict"]
    audit = reference.copy()
    audit["predicted"] = audit.index.isin(prediction.columns)
    audit["rna_column"] = [
        _rna_column(row, sample_id, truth_all.columns) if row["clinical_join_eligible"] else None
        for sample_id, row in audit.iterrows()
    ]
    audit["n_marker_calls"] = markers.loc[markers["marker"].notna()].groupby("cfdna_sample_id").size().reindex(audit.index, fill_value=0)
    audit["n_single_gene_ihc_calls"] = markers.loc[single_gene].groupby("cfdna_sample_id").size().reindex(audit.index, fill_value=0)
    audit["clinically_linked"] = audit["predicted"] & audit["clinical_join_eligible"]
    audit["rna_evaluable"] = audit["clinically_linked"] & audit["rna_column"].notna()
    audit["ihc_evaluable"] = audit["clinically_linked"] & audit["n_single_gene_ihc_calls"].gt(0)
    reasons = []
    for _, row in audit.iterrows():
        notes = []
        if not row["predicted"]:
            notes.append("no Proteus prediction")
        if not row["clinical_join_eligible"]:
            notes.append("cfDNA sample has no confirmed patient mapping")
        elif row["rna_column"] is None:
            notes.append("no matched tumor RNA column" if not row["matched_rna_available"] else "RNA flagged available but no column in the RNA labels")
        elif not row["matched_rna_available"]:
            notes.append("RNA column present although the mapping flags no matched RNA")
        if row["n_single_gene_ihc_calls"] == 0:
            notes.append("no single-gene binary IHC call")
        reasons.append("; ".join(notes) if notes else "RNA and IHC evaluable")
    audit["audit_note"] = reasons
    _write_table(audit, out_dir, "patient_join_audit", index=True)
    counts = {
        "in_reference": len(audit), "predicted": int(audit["predicted"].sum()), "clinically_linked": int(audit["clinically_linked"].sum()),
        "rna_evaluable": int(audit["rna_evaluable"].sum()), "ihc_evaluable": int(audit["ihc_evaluable"].sum()),
        "rna_and_ihc_evaluable": int((audit["rna_evaluable"] & audit["ihc_evaluable"]).sum()),
        "ihc_only": int((audit["ihc_evaluable"] & ~audit["rna_evaluable"]).sum()),
        "observed_marker_calls": int(markers["marker"].notna().sum()), "distinct_markers": int(markers["marker"].nunique()),
    }
    _write_table(pd.DataFrame([counts]), out_dir, "population_counts")
    print("    CUP populations: " + ", ".join(f"{name}={value}" for name, value in counts.items()))
    for sample_id, row in audit.loc[~(audit["rna_evaluable"] & audit["ihc_evaluable"])].iterrows():
        print(f"      {sample_id}: {row['audit_note']}")

    # Label selection adopts the key's axis name; the joins below need the reference key name.
    patients = audit.loc[prediction.columns].rename_axis(audit.index.name)
    clinical = patients.loc[patients["clinical_join_eligible"]]
    if clinical[_TFX_COLUMNS[0]].isna().any():
        raise ValueError("CUP confirmed patients require primary cfDNA TFx")
    matched = clinical.loc[clinical["rna_evaluable"]]
    truth = truth_all.loc[:, matched["rna_column"]].apply(pd.to_numeric, errors="raise")
    truth.columns = matched.index
    truth_values = truth.to_numpy(dtype=float)
    if (truth_values[np.isfinite(truth_values)] < 0).any():
        raise ValueError("CUP finite RNA truth must remain nonnegative log2(CPM+1)")

    marker_audit = markers.merge(
        clinical.reset_index()[["cfdna_sample_id", "cfdna_prj_id", "cup_id", "subject_id"]],
        on="cfdna_sample_id", how="left", suffixes=("", "_mapping"),
        validate="many_to_one", indicator=True,
    )
    joined = marker_audit["_merge"].eq("both")
    for column in ("cfdna_prj_id", "cup_id", "subject_id"):
        mismatch = joined & marker_audit[column].ne(marker_audit[f"{column}_mapping"])
        if mismatch.any():
            raise ValueError(f"CUP marker {column} conflicts with the explicit patient mapping")
    marker_audit["clinical_join_eligible"] = joined
    marker_audit["observed_marker_call"] = markers["marker"].notna().to_numpy()
    predicted_marker = marker_audit["cfdna_sample_id"].isin(prediction.columns)
    marker_audit["join_status"] = np.where(joined, "confirmed", np.where(predicted_marker, "unresolved_excluded", "not_predicted_excluded"))
    _write_table(marker_audit.drop(columns="_merge"), out_dir, "marker_join_audit")
    markers = marker_audit.loc[joined, markers.columns].copy()
    single = markers.loc[markers["expression_analysis_class"].eq("single_gene")]
    if single["gene_symbols"].isna().any() or single["gene_symbols"].str.contains(";").any():
        raise ValueError("CUP single_gene marker rows must map to exactly one named gene")
    _require_unique(single, ["cup_id", "gene_symbols"], "IHC patient-gene observations")
    return prediction, aor, truth, patients, markers


def _matched_expression(
    prediction: pd.DataFrame, truth: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    genes = truth.index.intersection(prediction.index)
    if len(genes) < MIN_CORRELATION_N:
        raise ValueError("CUP has too few shared genes for expression evaluation")
    truth = truth.loc[genes].where(np.isfinite(truth.loc[genes]))
    prediction = prediction.loc[genes, truth.columns]
    prediction = prediction.where(np.isfinite(prediction) & np.isfinite(truth))
    pair_counts = (np.isfinite(truth) & np.isfinite(prediction)).sum(axis=0)
    insufficient = pair_counts.loc[pair_counts < MIN_CORRELATION_N]
    if not insufficient.empty:
        raise ValueError(
            f"CUP matched expression requires at least {MIN_CORRELATION_N} finite pairs per patient: "
            f"{insufficient.to_dict()}"
        )
    return prediction, truth


def _expression_analysis(
    prediction: pd.DataFrame, truth: pd.DataFrame, patients: pd.DataFrame, out_dir: Path,
) -> None:
    truth_variance = compute_gene_variance(truth.where(np.isfinite(truth)))
    prediction, truth = _matched_expression(prediction, truth)
    finite_pairs = np.isfinite(truth) & np.isfinite(prediction)
    metrics = sample_level_metrics(truth, prediction)
    metrics["n_genes"] = finite_pairs.sum(axis=0)
    metrics["n_genes_shared"] = len(truth.index)
    metrics["n_genes_excluded"] = len(truth.index) - metrics["n_genes"]
    metrics = metrics.drop(columns="n").join(patients.loc[truth.columns])
    _write_table(metrics, out_dir, "matched_expression_metrics", index=True)
    for sample in truth.columns:
        sample_scatter(
            truth[sample], prediction[sample], str(patients.at[sample, "cup_id"]),
            str(out_dir / f"expression_{patients.at[sample, 'cup_id']}"),
            tfx=float(patients.at[sample, _TFX_COLUMNS[0]]), point_style="hexbin",
            is_holdout=True,
        )

    full = compute_subset_metrics(truth, prediction, var_map=truth_variance)
    if not np.isfinite(full["gvw_rho"]):
        print("    CUP GVW-rho undefined (reported as NA): insufficient variable gene pairs")
    _write_table(pd.DataFrame([{
        "n_patients": len(truth.columns), "gvw_rho": full["gvw_rho"],
    }]), out_dir, "gvw_rho")

    # The same summaries with patients resampled (each patient keeps its whole gene profile).
    design = est.cluster_design(patients.loc[truth.columns, "cup_id"].to_numpy(), np.full(len(truth.columns), "CUP"))
    truth_values, prediction_values = truth.to_numpy(dtype=float), prediction.to_numpy(dtype=float)

    def cohort_agreement(draw: np.ndarray) -> dict[str, float]:
        columns = est.draw_columns(design, draw)
        return {"gvw_rho": est.gvw_spearman(truth_values[:, columns], prediction_values[:, columns])}

    errors = est.sample_errors(truth_values, prediction_values)
    summary = pd.concat([
        est.paired_cluster_bootstrap(cohort_agreement, design, _BOOTSTRAP_REPLICATES, _SEED),
        est.bootstrap_unit_means({
            "sample_rho": est.unit_means(est.sample_spearman(truth_values, prediction_values)[0], design),
            "sample_mae": est.unit_means(errors["mae"], design),
        }, design, _BOOTSTRAP_REPLICATES, _SEED),
    ], ignore_index=True)
    _write_table(summary, out_dir, "matched_RNA_summary")


def _fixed_calls(truth: np.ndarray, aor: np.ndarray) -> dict[str, Any]:
    result = compute_onoff_confusion(
        truth, aor, activity_odds_ratio_flat=aor,
        lower_threshold=-est.aor_bound(), upper_threshold=est.aor_bound(),
    )
    negatives = result["tn"] + result["fp"]
    result["specificity"] = result["tn"] / negatives if negatives > 0 else np.nan
    return result


def _discrimination(labels: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    two_classes = np.unique(labels).size == 2
    return {
        "auroc": float(roc_auc_score(labels, scores)) if two_classes else np.nan,
        "auprc": float(average_precision_score(labels, scores)) if two_classes else np.nan,
        "discrimination_status": (
            "two_classes" if two_classes else "single_class_descriptive" if len(labels) else "no_evaluable_pairs"
        ),
        "prevalence": float(np.mean(labels)) if len(labels) else np.nan,
    }


def _patient_bootstrap_summary(per_patient: pd.DataFrame) -> pd.DataFrame:
    """Percentile intervals for the equal-patient mean, not pooled gene metrics."""
    rng = np.random.default_rng(_SEED)
    n_patients = len(per_patient)
    sample_indices = rng.integers(0, n_patients, size=(_BOOTSTRAP_REPLICATES, n_patients))
    rows = []
    for metric, column in per_patient.reindex(columns=_ACTIVITY_METRICS).items():
        values = column.to_numpy(dtype=float)
        sampled = values[sample_indices]
        counts = np.isfinite(sampled).sum(axis=1)
        defined = counts > 0
        bootstrap_means = np.nansum(sampled[defined], axis=1) / counts[defined]
        eligible = values[np.isfinite(values)]
        rows.append({
            "metric": metric, "estimand": "equal_patient_mean_among_defined",
            "estimate": float(eligible.mean()) if len(eligible) else np.nan,
            "ci_lower_95": float(np.percentile(bootstrap_means, 2.5)) if defined.any() else np.nan,
            "ci_upper_95": float(np.percentile(bootstrap_means, 97.5)) if defined.any() else np.nan,
            "n_patients": n_patients, "n_patients_defined": len(eligible),
            "n_bootstrap_defined": int(defined.sum()),
            "status": "defined" if len(eligible) else "undefined_denominator_or_class",
        })
    return pd.DataFrame(rows)


def _performance_tfx(
    metrics: pd.DataFrame, patients: pd.DataFrame, out_dir: Path,
) -> None:
    associations = []
    for panel, panel_metrics in metrics.groupby("panel", sort=False):
        indexed = panel_metrics.set_index("sample").reindex(columns=_ACTIVITY_METRICS)
        for metric in _ACTIVITY_METRICS:
            for tfx_column in _TFX_COLUMNS:
                pairs = pd.concat([
                    patients.loc[indexed.index, tfx_column].rename("tfx"),
                    indexed[metric].rename("metric"),
                ], axis=1).dropna()
                variable = (
                    len(pairs) >= MIN_CORRELATION_N
                    and pairs["tfx"].nunique() > 1 and pairs["metric"].nunique() > 1
                )
                associations.append({
                    "panel": panel, "metric": metric, "tfx_estimate": tfx_column,
                    "n_patients": len(pairs),
                    "spearman_rho": float(spearmanr(pairs["tfx"], pairs["metric"]).statistic) if variable else np.nan,
                    "status": "descriptive" if variable else "insufficient_or_constant",
                })
    _write_table(pd.DataFrame(associations), out_dir, "activity_TFx_descriptive_associations")


def _activity_analysis(
    prediction: pd.DataFrame, aor: pd.DataFrame, truth: pd.DataFrame,
    patients: pd.DataFrame, out_dir: Path,
) -> None:
    prediction, truth = _matched_expression(prediction, truth)
    panels = {
        "AllGenes": list(truth.index),
        "CancerSurfaceome": get_gene_list("CancerSurfaceome"),
        "DruggableGenome_Tier1": get_gene_list("DruggableGenome_Tier1"),
    }
    patient_rows, pooled_rows, interval_tables, panel_audits, operating_rows = [], [], [], [], []
    for panel, candidates in panels.items():
        genes = truth.index.intersection(pd.Index(candidates).drop_duplicates())
        panel_audits.append({
            "panel": panel, "n_requested": len(set(candidates)), "n_shared": len(genes),
            "missing_genes": ";".join(sorted(set(candidates).difference(genes))),
        })
        if len(genes) < MIN_CORRELATION_N:
            raise ValueError(f"CUP {panel}: insufficient shared genes ({len(genes)})")
        pooled_truth, pooled_aor, pooled_expression = [], [], []
        for sample in truth.columns:
            observed = truth.loc[genes, sample].to_numpy(dtype=float)
            scores = aor.loc[genes, sample].to_numpy(dtype=float)
            expression = prediction.loc[genes, sample].to_numpy(dtype=float)
            finite = np.isfinite(observed) & np.isfinite(scores) & np.isfinite(expression)
            if not finite.any():
                print(f"    CUP {panel}, {patients.at[sample, 'cup_id']}: no evaluable score/truth pairs")
            observed = observed[finite]
            labels = observed >= _ONOFF_THRESHOLD_DEFAULT
            scores = scores[finite]
            expression = expression[finite]
            patient_rows.append({
                "panel": panel, "sample": sample, "cup_id": patients.at[sample, "cup_id"],
                "n_genes": len(labels), "n_truth_active": int(labels.sum()),
                "n_genes_shared": len(genes), "n_genes_excluded": int((~finite).sum()),
                **{column: patients.at[sample, column] for column in _TFX_COLUMNS},
                **_discrimination(labels, scores), **_fixed_calls(observed, scores),
                **{f"expression_{key}": value for key, value in _discrimination(labels, expression).items()},
            })
            pooled_truth.append(observed)
            pooled_aor.append(scores)
            pooled_expression.append(expression)
        observed = np.concatenate(pooled_truth)
        labels = observed >= _ONOFF_THRESHOLD_DEFAULT
        scores = np.concatenate(pooled_aor)
        expression = np.concatenate(pooled_expression)
        pooled_rows.append({
            "panel": panel, "estimand": "pooled_gene_patient_pairs", "n_patients": len(truth.columns),
            "n_patients_evaluable": sum(len(block) > 0 for block in pooled_truth),
            "n_pairs_shared": len(genes) * len(truth.columns),
            "n_pairs_excluded": len(genes) * len(truth.columns) - len(labels),
            **_discrimination(labels, scores), **_fixed_calls(observed, scores),
            **{f"expression_{key}": value for key, value in _discrimination(labels, expression).items()},
        })
        roc_curves = {}
        for score_name, continuous in (("Proteus AOR", scores), ("Proteus expression", expression)):
            if np.unique(labels).size == 2:
                false_positive_rate, true_positive_rate, _ = roc_curve(labels, continuous)
                roc_curves[score_name] = (
                    false_positive_rate, true_positive_rate,
                    float(roc_auc_score(labels, continuous)), len(labels),
                )
        if roc_curves:
            roc_gene_calling(
                roc_curves, str(out_dir / f"activity_ROC_{panel}"),
                title=f"CUP {panel}: RNA truth >= {_ONOFF_THRESHOLD_DEFAULT:g}",
                model_order=list(roc_curves),
            )
        if panel != "AllGenes":
            evaluable = np.ones(labels.shape, dtype=bool)
            for rule, (active, inactive) in (
                ("ungated: predicted expression >= 2", est.threshold_calls(expression, _ONOFF_THRESHOLD_DEFAULT)),
                (f"gated: AOR > {est.aor_bound():g} active, < -{est.aor_bound():g} inactive", est.aor_calls(scores)),
            ):
                operating_rows.append({"panel": panel, "rule": rule, **est.call_metrics(labels, active, inactive, evaluable)})
            _roc_with_operating_points(roc_curves, [row for row in operating_rows if row["panel"] == panel], out_dir / f"activity_ROC_operating_points_{panel}", panel)
        per_patient = pd.DataFrame([row for row in patient_rows if row["panel"] == panel])
        intervals = _patient_bootstrap_summary(per_patient)
        intervals.insert(0, "panel", panel)
        interval_tables.append(intervals)
    patient_metrics = pd.DataFrame(patient_rows)
    _write_table(patient_metrics, out_dir, "activity_per_patient")
    _write_table(pd.DataFrame(pooled_rows), out_dir, "activity_pooled")
    _write_table(pd.concat(interval_tables, ignore_index=True), out_dir, "activity_patient_bootstrap")
    _write_table(pd.DataFrame(panel_audits), out_dir, "activity_gene_panel_audit")
    _write_table(pd.DataFrame(operating_rows), out_dir, "activity_operating_points")
    _performance_tfx(patient_metrics, patients, out_dir)


def _roc_with_operating_points(roc_curves: dict[str, tuple], operating_rows: list[dict[str, Any]], name: Path, panel: str) -> None:
    """Continuous activity ROC curves with the fixed-rule operating points marked.

    The gated point is computed on retained calls only, so it need not lie on
    a curve that ranks every gene-patient pair; its retained share is printed.
    """
    fig, ax = plt.subplots(figsize=(6.4, 6.4))
    ax.plot([0, 1], [0, 1], ls="--", color="#BBBBBB", lw=1.2)
    for (score_name, curve), colour in zip(roc_curves.items(), ("#1F78B4", "#8F8F8F")):
        ax.plot(curve[0], curve[1], color=colour, lw=2.0, label=f"{score_name} (AUC={curve[2]:.3f}, n={curve[3]:,})")
    for row, marker in zip(operating_rows, ("o", "D")):
        if np.isfinite(row["sensitivity"]) and np.isfinite(row["specificity"]):
            ax.scatter(
                1 - row["specificity"], row["sensitivity"], marker=marker, s=70, color="#D31F11", edgecolor="black", zorder=3,
                label=f"{row['rule']} (retained {row['n_retained']:,}/{row['n_evaluable']:,})",
            )
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_box_aspect(1)
    ax.set_title(f"CUP {panel}: RNA truth >= {_ONOFF_THRESHOLD_DEFAULT:g}", fontsize=12, fontweight="bold")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8, frameon=False)
    ax.grid(True, alpha=0.2)
    fig.savefig(f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def _program_heatmap(scores: pd.DataFrame, patients: pd.DataFrame, name: Path, title: str) -> None:
    labels = []
    for sample in scores.columns:
        row = patients.loc[sample]
        if bool(row["clinical_join_eligible"]):
            labels.append(
                f"{row['cup_id']} | {row['post_sequencing_favoured_diagnosis']} | "
                f"TFx={row[_TFX_COLUMNS[0]]:.3f} | RNA={'yes' if row['matched_rna_available'] else 'no'}"
            )
        else:
            labels.append(f"{sample} | unresolved: no clinical join")
    displayed = scores.T.copy()
    displayed.index = labels
    fig, ax = plt.subplots(figsize=(12, max(4, len(labels) * 0.35)))
    ax.set_facecolor("lightgray")
    sns.heatmap(
        displayed, ax=ax, cmap="vlag", center=0, vmin=-3, vmax=3,
        xticklabels=True, yticklabels=True,
        cbar_kws={"label": "Within-program z (predicted-cohort reference; colors saturate at +/-3)"},
    )
    ax.set_title(title + "\nExploratory phenotype programs, not tissue probabilities")
    ax.set_ylabel("")
    ax.set_xlabel("")
    ax.tick_params(axis="y", labelsize=7)
    ax.tick_params(axis="x", labelsize=8, rotation=45)
    fig.tight_layout()
    fig.savefig(name, bbox_inches="tight")
    plt.close(fig)


def _program_analysis(
    prediction: pd.DataFrame, truth: pd.DataFrame,
    patients: pd.DataFrame, programs: dict[str, list[str]], out_dir: Path,
) -> None:
    predicted = prepare_expression_matrix_for_scores(
        prediction.where(np.isfinite(prediction)), context="CUP predictions",
    )
    measured = prepare_expression_matrix_for_scores(
        truth.where(np.isfinite(truth)), context="CUP measured RNA",
    )
    shared = predicted.index.intersection(measured.index)
    universe = prediction.index.union(truth.index)
    _write_table(pd.DataFrame({
        "gene": universe, "in_predictions": universe.isin(prediction.index),
        "in_RNA": universe.isin(truth.index), "eligible_for_joint_ssgsea": universe.isin(shared),
        "n_finite_prediction_samples": np.isfinite(prediction).sum(axis=1).reindex(universe, fill_value=0).to_numpy(),
        "n_finite_RNA_samples": np.isfinite(truth).sum(axis=1).reindex(universe, fill_value=0).to_numpy(),
    }), out_dir, "program_gene_universe")
    print(
        f"    CUP ssGSEA: {len(shared):,} common complete gene rows retained "
        f"from {len(universe):,} genes using shared score preparation"
    )
    membership = []
    scorable_programs = {}
    for program, genes in programs.items():
        available = [gene for gene in genes if gene in shared]
        for gene in genes:
            membership.append({
                "program": program, "gene": gene, "present_in_joint_universe": gene in shared,
                "n_requested": len(genes), "n_available": len(available),
                "coverage": len(available) / len(genes),
                "score_status": "scorable" if len(available) >= 3 else "insufficient_gene_coverage",
                "definition": "existing_ARG_NE_shortlist_gene_symbols" if program in _REFERENCE_PROGRAMS else "fixed_exploratory",
            })
        if len(available) < 3:
            print(f"    CUP {program}: {len(available)}/3 required members; scores reported as NA")
        else:
            scorable_programs[program] = genes
        if len(available) != len(genes):
            print(f"    CUP signature coverage: {program}: {len(available)}/{len(genes)}; see audit")
    _write_table(pd.DataFrame(membership), out_dir, "program_signature_audit")
    if not scorable_programs:
        raise ValueError("CUP has no scorable fixed programs after shared gene filtering; see signature audit")
    # A single run keeps GSEApy NES normalization identical for both modalities.
    predicted_columns = {sample: f"prediction::{sample}" for sample in prediction.columns}
    measured_columns = {sample: f"RNA::{sample}" for sample in truth.columns}
    combined = pd.concat([
        predicted.loc[shared].rename(columns=predicted_columns),
        measured.loc[shared].rename(columns=measured_columns),
    ], axis=1)
    scores = compute_ssgsea_score_matrix(combined, scorable_programs, min_size=3)
    scores = scores.reindex(index=list(scorable_programs), columns=combined.columns)
    if not np.isfinite(scores.to_numpy(dtype=float)).all():
        raise ValueError("CUP ssGSEA did not produce finite scores for the scorable programs")
    scores = scores.reindex(index=list(programs))
    predicted_scores = scores.loc[:, list(predicted_columns.values())].copy()
    predicted_scores.columns = prediction.columns
    measured_scores = scores.loc[:, list(measured_columns.values())].copy()
    measured_scores.columns = truth.columns
    center = predicted_scores.mean(axis=1)
    scale = predicted_scores.std(axis=1, ddof=0)
    scale = scale.where(scale > 0)
    predicted_z = predicted_scores.sub(center, axis=0).div(scale, axis=0)
    measured_z = measured_scores.sub(center, axis=0).div(scale, axis=0)
    _write_table(pd.DataFrame({
        "predicted_reference_mean": center, "predicted_reference_SD": scale,
        "status": np.where(
            ~scale.index.isin(scorable_programs), "insufficient_gene_coverage",
            np.where(scale.notna(), "defined", "constant_program"),
        ),
    }), out_dir, "program_standardization", index=True)
    constant = scale.isna() & scale.index.isin(scorable_programs)
    if constant.any():
        print(f"    CUP constant programs (z undefined): {scale.index[constant].tolist()}")
    for name, table in (
        ("program_predicted_NES", predicted_scores), ("program_measured_RNA_NES", measured_scores),
        ("program_predicted_z", predicted_z), ("program_measured_RNA_z", measured_z),
    ):
        _write_table(table, out_dir, name, index=True)
    _program_heatmap(predicted_z, patients, out_dir / "program_predicted_heatmap.pdf",
                     f"CUP predicted programs: all {prediction.shape[1]} predicted samples")
    _program_heatmap(measured_z, patients, out_dir / "program_measured_RNA_heatmap.pdf",
                     f"CUP measured RNA programs: {truth.shape[1]} RNA-matched patients")
    agreement = gene_level_metrics(measured_z, predicted_z.loc[:, truth.columns])
    agreement = agreement.rename(columns={"n": "n_patients", "rmse": "rmse_z", "mae": "mae_z"})
    agreement["n_valid_pairs"] = (np.isfinite(measured_z) & np.isfinite(predicted_z[truth.columns])).sum(axis=1)
    _write_table(agreement, out_dir, "program_across_patient_agreement", index=True)


def _exact_label_permutation(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """Two-sided difference in average ranks under fixed-count patient labels."""
    labels = np.asarray(labels, dtype=bool)
    n_positive = int(labels.sum())
    n_patients = len(labels)
    doubled_ranks = np.rint(2 * rankdata(scores, method="average")).astype(int)
    observed_sum = int(doubled_ranks[labels].sum())
    expected_sum = n_positive * (n_patients + 1)
    observed_distance = abs(observed_sum - expected_sum)
    # Count fixed-size rank subsets exactly, retaining multiplicity under ties.
    counts: list[dict[int, int]] = [{0: 1}] + [{} for _ in range(n_positive)]
    for patient_index, rank in enumerate(doubled_ranks):
        for selected in range(min(n_positive, patient_index + 1), 0, -1):
            for rank_sum, multiplicity in counts[selected - 1].items():
                updated = rank_sum + int(rank)
                counts[selected][updated] = counts[selected].get(updated, 0) + multiplicity
    n_permutations = comb(n_patients, n_positive)
    if sum(counts[n_positive].values()) != n_permutations:
        raise ValueError("CUP exact marker permutation counts violate fixed-label invariant")
    extreme = sum(
        multiplicity for rank_sum, multiplicity in counts[n_positive].items()
        if abs(rank_sum - expected_sum) >= observed_distance
    )
    ranks = doubled_ranks.astype(float) / 2
    rank_difference = float(ranks[labels].mean() - ranks[~labels].mean())
    return rank_difference, float(extreme / n_permutations)


def _marker_analysis(
    prediction: pd.DataFrame, aor: pd.DataFrame, markers: pd.DataFrame,
    patients: pd.DataFrame, out_dir: Path,
) -> None:
    observations = markers.copy()
    observations["tfx_primary_fraction"] = observations["cfdna_sample_id"].map(patients[_TFX_COLUMNS[0]])
    observations["predicted_expression"] = np.nan
    observations["AOR_log2_odds"] = np.nan
    observations["expression_available"] = False
    observations["aor_available"] = False
    observations["evaluation_status"] = "exploratory_category_not_single_gene"
    for index, row in observations.iterrows():
        gene = row["gene_symbols"]
        sample = row["cfdna_sample_id"]
        if pd.notna(gene) and ";" not in gene and gene in prediction.index:
            observations.at[index, "predicted_expression"] = prediction.at[gene, sample]
            observations.at[index, "AOR_log2_odds"] = aor.at[gene, sample]
            observations.at[index, "expression_available"] = np.isfinite(prediction.at[gene, sample])
            observations.at[index, "aor_available"] = np.isfinite(aor.at[gene, sample])
        if row["expression_analysis_class"] == "single_gene":
            if row["source_conflict"]:
                status = "source_conflict_excluded"
            elif pd.isna(row["binary_positive"]):
                status = "no_binary_call_descriptive"
            elif gene not in prediction.index:
                status = "gene_unavailable"
            elif not (observations.at[index, "expression_available"] or observations.at[index, "aor_available"]):
                status = "scores_unavailable"
            else:
                status = "eligible"
            observations.at[index, "evaluation_status"] = status
    _write_table(observations, out_dir, "marker_observations")
    exploratory = observations.loc[observations["expression_analysis_class"].ne("single_gene")]
    _write_table(exploratory, out_dir, "marker_exploratory_categories")
    summary_rows, fisher_rows, forest_rows = [], [], []
    single_gene = observations.loc[observations["expression_analysis_class"].eq("single_gene")]
    for marker, all_rows in single_gene.groupby("marker", sort=True):
        eligible = all_rows.loc[all_rows["evaluation_status"].eq("eligible")]
        aor_rows = eligible.loc[eligible["aor_available"]]
        labels = aor_rows["binary_positive"].to_numpy(dtype=int).astype(bool)
        n_positive, n_negative = int(labels.sum()), int((~labels).sum())
        aor_values = aor_rows["AOR_log2_odds"].to_numpy(dtype=float)
        active_call, inactive_call = est.aor_calls(aor_values)
        retained = int((active_call | inactive_call).sum())
        forest_row = {
            "marker": marker, "gene": all_rows["gene_symbols"].iloc[0], "estimate": np.nan, "ci_low": np.nan, "ci_high": np.nan,
            "n_positive": n_positive, "n_negative": n_negative, "n_retained_calls": retained,
            "retained_fraction": retained / len(aor_rows) if len(aor_rows) else np.nan,
            "n_draws_attempted": 0, "n_draws_valid": 0, "seed": _SEED,
            "status": "descriptive only: fewer than 3 patients in one IHC class",
        }
        forest_rows.append(forest_row)
        if min(n_positive, n_negative) < 3:
            print(f"    CUP {marker}: AOR/IHC positive n={n_positive}, negative n={n_negative}; listed without inference (require 3 each)")
            continue
        design = est.cluster_design(aor_rows["cup_id"].to_numpy(), np.full(len(aor_rows), "CUP"))

        def marker_auroc(draw: np.ndarray, labels: np.ndarray = labels, aor_values: np.ndarray = aor_values, design: est.ClusterDesign = design) -> dict[str, float]:
            columns = est.draw_columns(design, draw)
            return {"auroc": est.auroc(labels[columns], aor_values[columns])[0]}

        interval = est.paired_cluster_bootstrap(marker_auroc, design, _BOOTSTRAP_REPLICATES, _SEED).iloc[0]
        forest_row.update(
            estimate=interval["estimate"], ci_low=interval["ci_low"], ci_high=interval["ci_high"],
            n_draws_attempted=int(interval["n_draws_attempted"]), n_draws_valid=int(interval["n_draws_valid"]),
            status="tested: at least 3 patients per IHC class",
        )
        calls = compute_onoff_confusion(
            labels.astype(float), aor_values, activity_odds_ratio_flat=aor_values,
            lower_threshold=-est.aor_bound(), upper_threshold=est.aor_bound(), threshold=0.5,
        )
        base = {
            "marker": marker, "gene": all_rows["gene_symbols"].iloc[0],
            "n_observed": len(all_rows), "n_evaluable": len(aor_rows),
            "n_positive": n_positive, "n_negative": n_negative,
            "coverage": calls["coverage"], "n_indet": calls["n_indet"],
            "expression_secondary_permutation_p": np.nan,
        }
        for column, prefix in (("AOR_log2_odds", "aor"), ("predicted_expression", "expression_secondary")):
            score_rows = eligible.loc[np.isfinite(eligible[column])]
            score_labels = score_rows["binary_positive"].to_numpy(dtype=int).astype(bool)
            scores = score_rows[column].to_numpy(dtype=float)
            positive_count = int(score_labels.sum())
            negative_count = int((~score_labels).sum())
            base[f"{prefix}_n_evaluable"] = len(score_rows)
            base[f"{prefix}_n_positive"] = positive_count
            base[f"{prefix}_n_negative"] = negative_count
            if min(positive_count, negative_count) < 3:
                print(f"    CUP skipping {marker} {prefix}: positive n={positive_count}, negative n={negative_count}; require 3 each")
                continue
            effect, p_value = _exact_label_permutation(score_labels, scores)
            base[f"{prefix}_auroc"] = float(roc_auc_score(score_labels, scores))
            base[f"{prefix}_rank_difference"] = effect
            base[f"{prefix}_permutation_p"] = p_value
            negative, positive = score_rows.loc[~score_labels], score_rows.loc[score_labels]
            binary_status_boxplot(
                negative[column].to_numpy(dtype=float), positive[column].to_numpy(dtype=float),
                str(out_dir / f"marker_{marker.replace('/', '_').replace(' ', '_')}_{prefix}"),
                xlabel="Observed IHC", ylabel="AOR (log2 odds)" if prefix == "aor" else "Predicted log2(CPM+1)",
                label_0=f"Negative (n={negative_count})", label_1=f"Positive (n={positive_count})",
                title=f"{marker}: patient-level", pval=p_value,
                tfx_0=negative[_TFX_COLUMNS[0]].tolist(), tfx_1=positive[_TFX_COLUMNS[0]].tolist(),
                patient_labels_0=negative["cup_id"].tolist(), patient_labels_1=positive["cup_id"].tolist(),
            )
        contingency = np.array([[calls["tp"], calls["fn"]], [calls["fp"], calls["tn"]]], dtype=int)
        if (contingency.sum(axis=0) >= 3).all() and (contingency.sum(axis=1) >= 3).all():
            fisher = fisher_exact(contingency, alternative="two-sided")
            fisher_rows.append({
                "marker": marker, "gene": base["gene"], **calls,
                "fisher_odds_ratio": float(fisher.statistic), "fisher_p": float(fisher.pvalue),
            })
        else:
            print(f"    CUP skipping {marker} Fisher test: require 3 per retained IHC and AOR-call group")
        summary_rows.append(base)
    forest = pd.DataFrame(forest_rows)
    if not forest.empty:
        forest = forest.sort_values(["estimate", "marker"], ascending=[False, True], na_position="last")
        forest["label"] = forest["marker"] + " (" + forest["gene"].astype(str) + ")"
        forest["annotation"] = [
            f"{row.n_positive}+ / {row.n_negative}\u2212   retained {row.n_retained_calls}/{row.n_positive + row.n_negative}"
            for row in forest.itertuples()
        ]
        interval_forest(
            forest, str(out_dir / "marker_AUROC"), label="label", annotation="annotation", xlim=(0.0, 1.0),
            xlabel="AUROC of AOR for IHC status (95% CI, patients resampled)", title="CUP: IHC-positive vs negative by marker",
        )
    if not summary_rows:
        print("    CUP marker inference: no marker has 3 evaluable patients per IHC group; availability is listed in marker_AUROC.tsv")
        return
    summary = pd.DataFrame(summary_rows)
    summary["aor_permutation_q_BH"] = benjamini_hochberg(summary["aor_permutation_p"])
    summary["expression_secondary_q_BH"] = benjamini_hochberg(summary["expression_secondary_permutation_p"])
    _write_table(summary, out_dir, "marker_discrimination")
    if fisher_rows:
        _write_table(pd.DataFrame(fisher_rows), out_dir, "marker_fixed_AOR_IHC_Fisher_secondary")


def _marker_correlations(prediction: pd.DataFrame, truth: pd.DataFrame, markers: pd.DataFrame, out_dir: Path) -> None:
    """Spearman agreement of tumor RNA, predicted expression and binary IHC status for each single-gene marker.

    The layout of the CRPC-RA and BLCA-RA IHC heatmaps. IHC status is 0 or 1,
    so its correlations are rank-biserial; a cell needs at least
    ``MIN_CORRELATION_N`` patients and, against IHC, both statuses. RNA is
    available for the matched patients only.
    """
    calls = markers.loc[
        markers["expression_analysis_class"].eq("single_gene") & markers["binary_positive"].notna() & ~markers["source_conflict"].astype(bool)
    ]
    rows = []
    for (marker, gene), group in calls.groupby(["marker", "gene_symbols"], sort=True):
        if gene not in prediction.index:
            continue
        status = group.set_index("cfdna_sample_id")["binary_positive"].astype(float)
        predicted = prediction.loc[gene].reindex(status.index)
        rna = truth.loc[gene].reindex(status.index) if gene in truth.index else pd.Series(np.nan, index=status.index)
        matched_rna = truth.loc[gene] if gene in truth.index else pd.Series(dtype=float)

        def rho(first: pd.Series, second: pd.Series, binary: bool) -> tuple[float, int]:
            paired = np.isfinite(first.to_numpy(dtype=float)) & np.isfinite(second.to_numpy(dtype=float))
            values = second[paired]
            if paired.sum() < MIN_CORRELATION_N or first[paired].nunique() < 2 or values.nunique() < 2 or (binary and values.nunique() != 2):
                return float("nan"), int(paired.sum())
            return float(spearmanr(first[paired], values).statistic), int(paired.sum())

        rho_truth_ihc, n_truth_ihc = rho(rna, status, True)
        rho_pred_ihc, n_pred_ihc = rho(predicted, status, True)
        rho_truth_pred, n_truth_pred = rho(matched_rna, prediction.loc[gene].reindex(matched_rna.index), False)
        rows.append({
            "protein": marker, "gene": gene, "rho_truth_ihc": rho_truth_ihc, "n_truth_ihc": n_truth_ihc, "rho_pred_ihc": rho_pred_ihc,
            "n_pred_ihc": n_pred_ihc, "rho_truth_pred": rho_truth_pred, "n_truth_pred": n_truth_pred,
            "n_ihc_positive": int(status.sum()), "n_ihc_negative": int((status == 0).sum()),
        })
    table = pd.DataFrame(rows)
    _write_table(table, out_dir, "marker_correlations")
    shown = table.loc[table[["rho_truth_ihc", "rho_pred_ihc", "rho_truth_pred"]].notna().any(axis=1)] if not table.empty else table
    if not shown.empty:
        ihc_heatmap(shown, str(out_dir / "marker_correlation_heatmap"), title="CUP: tumor RNA, prediction and IHC status")


def run_cup_analysis(settings: RunSettings) -> None:
    """Run the fixed CUP analysis (Validation_Patient/CUP): the cohort has tumor RNA and IHC for part of its patients."""
    out_dir = settings.section_dir("Validation_Patient/CUP")
    print("\n  -- CUP: frozen TDS predictions; populations derived from the mapping keys --")
    print("    CUP ignores minimum-TFx and ambiguous-gene filtering")
    programs = {**_REFERENCE_PROGRAMS, **_EXPLORATORY_PROGRAMS}
    prediction, aor, truth, patients, markers = _load_inputs(out_dir)
    _write_table(prediction, out_dir, "frozen_predicted_expression_all_predicted", index=True)
    _write_table(aor, out_dir, "frozen_AOR_all_predicted", index=True)
    expression_available = np.isfinite(prediction)
    aor_available = np.isfinite(aor)
    expression_counts = expression_available.sum(axis=0)
    aor_counts = aor_available.sum(axis=0)
    expression_summary = pd.DataFrame({
        "n_genes": expression_counts,
        "n_unavailable_expression": len(prediction.index) - expression_counts,
        "n_AOR_genes": aor_counts,
        "n_unavailable_AOR": len(aor.index) - aor_counts,
        "mean_predicted_expression": prediction.where(expression_available).mean(),
        "median_predicted_expression": prediction.where(expression_available).median(),
        "fraction_predicted_expression_ge2": (
            (prediction.ge(_ONOFF_THRESHOLD_DEFAULT) & expression_available).sum()
            / expression_counts.where(expression_counts > 0)
        ),
        "fraction_AOR_on": (aor.gt(est.aor_bound()) & aor_available).sum() / aor_counts.where(aor_counts > 0),
        "fraction_AOR_off": (aor.lt(-est.aor_bound()) & aor_available).sum() / aor_counts.where(aor_counts > 0),
        "fraction_AOR_abstain": (aor.abs().le(est.aor_bound()) & aor_available).sum() / aor_counts.where(aor_counts > 0),
    })
    _write_table(expression_summary, out_dir, "unannotated_expression_summary_all_predicted", index=True)
    _expression_analysis(prediction, truth, patients, out_dir)
    _activity_analysis(prediction, aor, truth, patients, out_dir)
    _program_analysis(prediction, truth, patients, programs, out_dir)
    _marker_analysis(prediction, aor, markers, patients, out_dir)
    _marker_correlations(prediction, truth, markers, out_dir)
    print(f"    CUP complete: {out_dir}")


def input_paths() -> list[Path]:
    """Files the CUP analysis reads."""
    return [_PREDICTION_PATH, _PATIENT_PATH, _MARKER_PATH, PROJECT_ROOT / "labels" / "CUP_Log2CPMplus1.tsv"]


__all__ = ["run_cup_analysis", "input_paths"]
