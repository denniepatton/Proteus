"""CRPC-Pluvicto: pathway scores at cycle 1, overall-survival models and clinical correlations."""

from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from analysis.analysis_utils import (
    compute_cox_multivariate,
    compute_cox_univariate,
    compute_geneset_score,
    compute_logrank_p,
    ensure_dir,
    extract_pluvicto_patient_id,
    gene_list_available,
    get_gene_list,
    load_pluvicto_clinical,
    load_pluvicto_outcomes,
    PROJECT_ROOT,
    STANDARD_GENE_SETS,
)
from analysis.enrichment_utils import (
    aggregate_ssgsea_score_matrices as _aggregate_ssgsea_score_matrices,
    compute_ssgsea_score_matrix as _compute_ssgsea_score_matrix,
    load_gmt as _load_gmt,
)
from analysis.plot_utils import clinical_correlation_scatter, kaplan_meier_plot
from analysis.common import (
    analysis_safe_name,
    warn_missing_input,
    load_filtered_subtypes_for_reference,
    maybe,
    maybe_forest_plots,
    require_existing_path,
)
from analysis.differential_expression import GSEA_HALLMARK_GMT, load_shortlist_sets

__all__ = [
    'run_pluvicto_clinical_correlations',
    'run_pluvicto_shortlist_scores',
    'run_pluvicto_shortlist_scores_mc',
    'run_pluvicto_ssgsea',
    'run_pluvicto_ssgsea_mc',
    'run_pluvicto_survival',
    'select_pluvicto_baseline_samples',
]


# Baseline imaging / laboratory values and ctDNA-Q. Neither table is in the
# repository; the analyses that need them report themselves as blocked.
_PLUVICTO_CLINICAL_PATH = PROJECT_ROOT / "reference" / "CRPC-Pluvicto_baseline-clinical.csv"
# Hallmark pathways whose Kaplan-Meier panels are shown in the manuscript.
_PLUVICTO_KM_PATHWAYS = ("HALLMARK_G2M_CHECKPOINT", "HALLMARK_SPERMATOGENESIS")
_PLUVICTO_CTDNA_Q_PATH = PROJECT_ROOT / "reference" / "all_samples_TFx_ctDNAq.csv"


# ---------------------------------------------------------------------------
# Discovery_Patient: CRPC-Pluvicto ssGSEA + survival + clinical
# ---------------------------------------------------------------------------

def run_pluvicto_ssgsea(
    pred: pd.DataFrame,
    model_out: str,
    overwrite: bool,
    tag: str = "",
) -> Optional[pd.DataFrame]:
    """Run ssGSEA (Hallmark) on per-sample Pluvicto predictions.

    Parameters
    ----------
    tag : str
        Suffix appended to output filenames.

    Returns a pathway-score DataFrame (pathways x samples) or None.
    """
    require_existing_path(GSEA_HALLMARK_GMT, description="Hallmark GMT")

    if os.path.basename(os.path.normpath(model_out)) == "ssGSEA" and not tag:
        ssgsea_out = ensure_dir(os.path.join(model_out, "Hallmark"))
    else:
        ssgsea_out = ensure_dir(os.path.join(model_out, f"ssGSEA{tag}"))
    scores_tsv = os.path.join(ssgsea_out, f"ssgsea_hallmark_scores{tag}.tsv")

    if overwrite or not os.path.exists(scores_tsv):
        hallmark_sets = _load_gmt(GSEA_HALLMARK_GMT, description="Hallmark GMT")
        print(f"    ssGSEA Hallmark: {len(hallmark_sets)} gene sets, "
              f"{pred.shape[1]} samples")
        scores = _compute_ssgsea_score_matrix(pred, hallmark_sets, min_size=10)
        if scores.empty:
            print("    [skip] ssGSEA Hallmark: no genes available after NaN filtering")
            return None
        scores.to_csv(scores_tsv, sep="\t")
        print("    ssGSEA score matrix saved")
    else:
        scores = pd.read_csv(scores_tsv, sep="\t", index_col=0)

    # Summary: top/bottom 5 pathways by mean NES
    mean_nes = scores.mean(axis=1).sort_values()
    n_show = min(5, len(mean_nes))
    print(f"    Top {n_show} enriched: "
          + ", ".join(mean_nes.tail(n_show).index.tolist()))
    print(f"    Bottom {n_show} depleted: "
          + ", ".join(mean_nes.head(n_show).index.tolist()))

    return scores


def run_pluvicto_ssgsea_mc(
    draws: List[pd.DataFrame],
    model_out: str,
    overwrite: bool,
) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    """Run ssGSEA on MC draws and save median-of-draws scores plus q5/q95 intervals."""
    require_existing_path(GSEA_HALLMARK_GMT, description="Hallmark GMT")

    ssgsea_out = ensure_dir(os.path.join(model_out, "ssGSEA_score_intervals"))
    median_tsv = os.path.join(ssgsea_out, "ssgsea_hallmark_scores_mcmedian.tsv")
    ci_lo_tsv = os.path.join(ssgsea_out, "ssgsea_hallmark_score_ci_q5.tsv")
    ci_hi_tsv = os.path.join(ssgsea_out, "ssgsea_hallmark_score_ci_q95.tsv")

    if (
        not overwrite
        and os.path.exists(median_tsv)
        and os.path.exists(ci_lo_tsv)
        and os.path.exists(ci_hi_tsv)
    ):
        return (
            pd.read_csv(median_tsv, sep="\t", index_col=0),
            pd.read_csv(ci_lo_tsv, sep="\t", index_col=0),
            pd.read_csv(ci_hi_tsv, sep="\t", index_col=0),
        )

    hallmark_sets = _load_gmt(GSEA_HALLMARK_GMT, description="Hallmark GMT")
    M = len(draws)
    print(f"    ssGSEA MC: {M} draws × {len(hallmark_sets)} gene sets")

    all_scores: List[pd.DataFrame] = []
    for i, draw in enumerate(draws):
        scores = _compute_ssgsea_score_matrix(draw, hallmark_sets, min_size=10)
        if scores.empty:
            continue
        all_scores.append(scores)
        if (i + 1) % 10 == 0:
            print(f"      ssGSEA MC draw {i + 1}/{M} complete")

    if not all_scores:
        print("    [skip] ssGSEA MC: no genes available after NaN filtering")
        return None, None, None

    # Stack and compute statistics
    stacked = np.stack([s.values for s in all_scores], axis=0)  # (M, P, S)
    median_scores = pd.DataFrame(
        np.percentile(stacked, 50.0, axis=0),
        index=all_scores[0].index, columns=all_scores[0].columns)
    ci_lo = pd.DataFrame(
        np.percentile(stacked, 5.0, axis=0),
        index=all_scores[0].index, columns=all_scores[0].columns)
    ci_hi = pd.DataFrame(
        np.percentile(stacked, 95.0, axis=0),
        index=all_scores[0].index, columns=all_scores[0].columns)

    median_scores.to_csv(median_tsv, sep="\t")
    ci_lo.to_csv(ci_lo_tsv, sep="\t")
    ci_hi.to_csv(ci_hi_tsv, sep="\t")
    print("    MC ssGSEA median scores + intervals saved")

    return median_scores, ci_lo, ci_hi


def run_pluvicto_shortlist_scores(
    pred: pd.DataFrame,
    model_out: str,
    overwrite: bool,
    tag: str = "",
) -> Optional[pd.DataFrame]:
    """Compute ARG.10 / NE.10 / CCP.31 ssGSEA score matrices for Pluvicto."""
    shortlist_sets = load_shortlist_sets()
    if not shortlist_sets:
        raise ValueError("Shortlist GMT loaded successfully but no shortlist gene sets were available")

    shortlist_out = ensure_dir(os.path.join(model_out, f"ShortlistScores{tag}"))
    scores_tsv = os.path.join(shortlist_out, f"shortlist_scores{tag}.tsv")

    if overwrite or not os.path.exists(scores_tsv):
        scores = _compute_ssgsea_score_matrix(pred, shortlist_sets, min_size=3)
        if scores.empty:
            print(f"    [skip] Shortlist scores{tag}: no genes present in predictions")
            return None
        scores.to_csv(scores_tsv, sep="\t")
        print("    Shortlist scores saved")
    else:
        scores = pd.read_csv(scores_tsv, sep="\t", index_col=0)

    mean_scores = scores.mean(axis=1).sort_values(ascending=False)
    print(
        "    Shortlist mean scores: "
        + ", ".join(f"{name}={mean_scores[name]:.3f}" for name in mean_scores.index)
    )
    return scores


def run_pluvicto_shortlist_scores_mc(
    draws: List[pd.DataFrame],
    model_out: str,
    overwrite: bool,
) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    """Aggregate mean-of-draws shortlist scores plus q5/q95 intervals for Pluvicto."""
    shortlist_sets = load_shortlist_sets()
    if not shortlist_sets:
        print("    [skip] Shortlist MC: no shortlist sets available")
        return None, None, None

    shortlist_out = ensure_dir(os.path.join(model_out, "ShortlistScoreIntervals"))
    median_tsv = os.path.join(shortlist_out, "shortlist_scores_mcmedian.tsv")
    ci_lo_tsv = os.path.join(shortlist_out, "shortlist_score_ci_q5.tsv")
    ci_hi_tsv = os.path.join(shortlist_out, "shortlist_score_ci_q95.tsv")

    if (
        not overwrite
        and os.path.exists(median_tsv)
        and os.path.exists(ci_lo_tsv)
        and os.path.exists(ci_hi_tsv)
    ):
        return (
            pd.read_csv(median_tsv, sep="\t", index_col=0),
            pd.read_csv(ci_lo_tsv, sep="\t", index_col=0),
            pd.read_csv(ci_hi_tsv, sep="\t", index_col=0),
        )

    _, median_scores, ci_lo, ci_hi = _aggregate_ssgsea_score_matrices(
        draws, shortlist_sets, min_size=3)
    if median_scores is None or ci_lo is None or ci_hi is None:
        print("    [skip] Shortlist MC: no genes present in predictions")
        return None, None, None

    median_scores.to_csv(median_tsv, sep="\t")
    ci_lo.to_csv(ci_lo_tsv, sep="\t")
    ci_hi.to_csv(ci_hi_tsv, sep="\t")
    print("    MC shortlist median scores + intervals saved")
    return median_scores, ci_lo, ci_hi


def _load_all_samples_tfx_ctdnaq() -> pd.DataFrame:
    """Load the all-sample TFx/ctDNA-Q reference table indexed by sample identifier."""
    path = require_existing_path(_PLUVICTO_CTDNA_Q_PATH, description="all-sample TFx/ctDNA-Q table")
    table = pd.read_csv(path)
    required_columns = {"Identifier", "Sample_ID", "Cycle", "ctdna-q"}
    missing_columns = sorted(required_columns.difference(table.columns))
    if missing_columns:
        raise ValueError(
            "all_samples_TFx_ctDNAq.csv is missing required columns: "
            + ", ".join(missing_columns)
        )
    duplicated = table.loc[table["Identifier"].astype(str).duplicated(), "Identifier"].astype(str).tolist()
    if duplicated:
        raise ValueError(
            "all_samples_TFx_ctDNAq.csv contains duplicate Identifier values: "
            + ", ".join(sorted(set(duplicated)))
        )
    table = table.copy()
    table["Identifier"] = table["Identifier"].astype(str)
    table["Sample_ID"] = table["Sample_ID"].astype(str)
    table["Cycle"] = table["Cycle"].astype(str)
    table["ctdna-q"] = pd.to_numeric(table["ctdna-q"], errors="coerce")
    return table.set_index("Identifier", drop=False)


def _pluvicto_ctdna_q_series(sample_names: Sequence[Any]) -> pd.Series:
    """Return ctDNA-Q values for Pluvicto samples, preferring exact Identifier matches."""
    ctdna_table = _load_all_samples_tfx_ctdnaq()
    values: Dict[str, float] = {}
    for sample_name_any in sample_names:
        sample_name = str(sample_name_any)
        value = np.nan
        if sample_name in ctdna_table.index:
            value = pd.to_numeric(pd.Series([ctdna_table.loc[sample_name, "ctdna-q"]]), errors="coerce").iloc[0]
        else:
            patient_id = extract_pluvicto_patient_id(sample_name)
            fallback_rows = ctdna_table.loc[
                (ctdna_table["Sample_ID"] == patient_id)
                & (ctdna_table["Cycle"].str.upper() == "C1")
            ]
            if len(fallback_rows) == 1:
                value = pd.to_numeric(fallback_rows["ctdna-q"], errors="coerce").iloc[0]
        values[sample_name] = float(value) if np.isfinite(value) else np.nan
    return pd.Series(values, dtype=float)


def select_pluvicto_baseline_samples(
    sample_names: Sequence[Any],
) -> List[str]:
    """Select the baseline (C1) Pluvicto samples for discovery analysis."""
    return [str(sample_name) for sample_name in sample_names if str(sample_name).endswith("C1")]


def _summarize_cox_ph_diagnostics(
    cox_table: Optional[pd.DataFrame],
    label: str,
    *,
    ph_column: str,
) -> None:
    """Print a compact proportional-hazards diagnostic summary for a Cox result table."""
    if cox_table is None or cox_table.empty or ph_column not in cox_table.columns:
        return

    ph_p = pd.to_numeric(cox_table[ph_column], errors="coerce")
    valid = ph_p.notna()
    if not bool(valid.any()):
        return

    n_flagged = int((ph_p[valid] < 0.05).sum())
    print(
        f"    Cox PH diagnostics ({label}): {n_flagged}/{int(valid.sum())} fits with {ph_column} < 0.05"
    )


def _plot_pluvicto_significant_multivariate_kms(
    cox_mv: Optional[pd.DataFrame],
    covariates: pd.DataFrame,
    time_s: pd.Series,
    event_s: pd.Series,
    survival_out: str,
    output_stem: str,
    overwrite: bool,
    tag: str,
    always: Sequence[str] = (),
) -> None:
    """Write exploratory KM plots for multivariate Pluvicto survival hits.

    These curves are intentionally a visualization layer only: selection comes
    from the TFx-adjusted Cox screen, then each displayed feature is median-split
    for a readable KM summary. The Cox model remains the inferential analysis.
    Features named in *always* are drawn whatever the screen returns, so a
    panel shown in the manuscript does not depend on a significance filter.
    The patients, groups and events behind every curve are written beside
    the number the matching Cox model was fitted on.
    """
    if cox_mv is None or cox_mv.empty:
        return

    mv_valid = cox_mv.dropna(subset=["variable", "HR", "p"])
    if mv_valid.empty:
        return

    # Prefer FDR-significant hits, but fall back to nominal multivariate hits so
    # the exploratory KM outputs are still emitted when the cohort is small.
    q_values = pd.to_numeric(mv_valid.get("q_value"), errors="coerce")
    selected = mv_valid.loc[q_values < 0.10].copy() if q_values is not None else mv_valid.iloc[0:0].copy()
    if selected.empty:
        selected = mv_valid.loc[pd.to_numeric(mv_valid["p"], errors="coerce") < 0.05].copy()

    sort_q = pd.to_numeric(selected.get("q_value"), errors="coerce")
    sort_p = pd.to_numeric(selected["p"], errors="coerce")
    selected = selected.assign(_sort_q=sort_q.fillna(np.inf), _sort_p=sort_p.fillna(np.inf))
    selected = selected.sort_values(["_sort_q", "_sort_p", "variable"]).head(6).assign(selected_by="TFx-adjusted Cox screen")
    prespecified = mv_valid.loc[mv_valid["variable"].isin(list(always)) & ~mv_valid["variable"].isin(selected["variable"])]
    selected = pd.concat([selected, prespecified.assign(selected_by="prespecified panel")])
    if selected.empty:
        return

    denominators: List[Dict[str, Any]] = []
    for _, row in selected.iterrows():
        feature_name = str(row["variable"])
        if feature_name not in covariates.columns:
            continue

        feature_series = pd.to_numeric(covariates[feature_name], errors="coerce")
        shared_index = feature_series.index.intersection(time_s.index).intersection(event_s.index)
        feature_series = feature_series.loc[shared_index]
        time_shared = pd.to_numeric(time_s.loc[shared_index], errors="coerce")
        event_shared = pd.to_numeric(event_s.loc[shared_index], errors="coerce")
        valid_mask = feature_series.notna() & time_shared.notna() & event_shared.notna()
        if int(valid_mask.sum()) < 10:
            continue

        feature_series = feature_series.loc[valid_mask]
        time_shared = time_shared.loc[valid_mask].astype(float)
        event_shared = event_shared.loc[valid_mask].astype(int)

        split_value = float(np.median(feature_series.values.astype(float)))
        low_mask = feature_series <= split_value
        high_mask = feature_series > split_value
        if not bool(low_mask.any()) or not bool(high_mask.any()):
            continue

        logrank_p = compute_logrank_p(
            time_shared.loc[low_mask],
            event_shared.loc[low_mask],
            time_shared.loc[high_mask],
            event_shared.loc[high_mask],
        )
        out_path = os.path.join(
            survival_out,
            f"km_{output_stem}_{analysis_safe_name(feature_name)}{tag}",
        )
        maybe(
            kaplan_meier_plot,
            overwrite,
            time_shared.loc[low_mask].values.astype(float),
            event_shared.loc[low_mask].values.astype(int),
            time_shared.loc[high_mask].values.astype(float),
            event_shared.loc[high_mask].values.astype(int),
            out_path,
            label_lo=f"{feature_name} <= median",
            label_hi=f"{feature_name} > median",
            title=f"Kaplan-Meier — {feature_name}{tag}",
            logrank_p=logrank_p,
        )
        denominators.append({
            "variable": feature_name, "selected_by": row["selected_by"],
            "n_km": int(valid_mask.sum()), "n_km_low": int(low_mask.sum()), "n_km_high": int(high_mask.sum()),
            "events_km": int(event_shared.sum()), "n_cox": int(row["n"]),
            "km_and_cox_use_the_same_patients": int(row["n"]) == int(valid_mask.sum()), "logrank_p": logrank_p,
        })
    if denominators:
        pd.DataFrame(denominators).to_csv(
            os.path.join(survival_out, f"km_{output_stem}_denominators{tag}.tsv"), sep="\t", index=False,
        )


def _run_pluvicto_score_survival(
    score_df: Optional[pd.DataFrame],
    score_label: str,
    output_stem: str,
    survival_out: str,
    time_v: pd.Series,
    event_v: pd.Series,
    samples_v: List[str],
    pids_v: List[str],
    tfx_series_v: Optional[pd.Series],
    overwrite: bool,
    tag: str,
    always_km: Sequence[str] = (),
) -> None:
    """Run Cox PH summaries and plots for one Pluvicto score family."""
    if score_df is None or score_df.empty:
        print(f"    [skip] {score_label}: score matrix unavailable")
        return

    available_pairs = [
        (sample, pid)
        for sample, pid in zip(samples_v, pids_v)
        if sample in score_df.columns
    ]
    if len(available_pairs) < 10:
        print(f"    [skip] {score_label}: only {len(available_pairs)} matched samples")
        return

    matched_samples = [sample for sample, _ in available_pairs]
    matched_pids = [pid for _, pid in available_pairs]
    covariates = score_df[matched_samples].T
    covariates.index = matched_pids

    time_s = time_v.loc[matched_pids]
    event_s = event_v.loc[matched_pids]
    cox_scores = compute_cox_univariate(time_s, event_s, covariates)
    cox_scores.to_csv(
        os.path.join(survival_out, f"cox_{output_stem}_results{tag}.tsv"),
        sep="\t", index=False,
    )
    _summarize_cox_ph_diagnostics(cox_scores, f"{score_label} univariate", ph_column="ph_p")

    cox_sig = cox_scores.dropna(subset=["HR"])
    if cox_sig.empty:
        print(f"    [skip] {score_label}: no finite Cox estimates")
        return

    cox_scores_mv = None
    show_rows_mv = None
    if tfx_series_v is not None:
        # Restore the pre-limma behavior the user asked to preserve: Pluvicto
        # survival keeps a TFx-adjusted Cox branch even though limma no longer
        # uses TFx as a modeled covariate.
        tfx_series = pd.to_numeric(tfx_series_v.reindex(matched_pids), errors="coerce")
        cox_scores_mv = compute_cox_multivariate(
            time_s,
            event_s,
            covariates,
            tfx_series,
            adjust_name="TFx",
        )
        cox_scores_mv.to_csv(
            os.path.join(survival_out, f"cox_{output_stem}_results_mv{tag}.tsv"),
            sep="\t",
            index=False,
        )
        _summarize_cox_ph_diagnostics(
            cox_scores_mv,
            f"{score_label} TFx-adjusted",
            ph_column="ph_global_p",
        )

    cox_sig = cox_sig.sort_values("HR")
    n_show = min(10, len(cox_sig))
    show_rows = pd.concat([cox_sig.head(n_show), cox_sig.tail(n_show)])
    show_rows = show_rows.drop_duplicates(subset=["variable"])
    if cox_scores_mv is not None:
        cox_scores_mv_valid = cox_scores_mv.dropna(subset=["variable", "HR"])
        if not cox_scores_mv_valid.empty:
            show_rows_mv = (
                cox_scores_mv_valid.set_index("variable")
                .reindex(show_rows["variable"])
                .dropna(subset=["HR"])
                .reset_index()
            )

    maybe_forest_plots(
        overwrite,
        show_rows,
        os.path.join(survival_out, f"forest_{output_stem}{tag}"),
        hr_table_mv=show_rows_mv,
        title=f"Cox PH — {score_label}{tag}",
    )
    _plot_pluvicto_significant_multivariate_kms(
        cox_scores_mv,
        covariates,
        time_s,
        event_s,
        survival_out,
        output_stem,
        overwrite,
        tag,
        always=always_km,
    )


def run_pluvicto_survival(
    pred: pd.DataFrame,
    ssgsea_scores: Optional[pd.DataFrame],
    shortlist_scores: Optional[pd.DataFrame],
    model_out: str,
    overwrite: bool,
    minimum_tfx: float = 0.0,
    tag: str = "",
) -> None:
    """Forest plots and KM curves for Pluvicto survival analysis."""
    outcomes = load_pluvicto_outcomes()

    # Match prediction samples to outcomes via patient ID
    pid_map = {s: extract_pluvicto_patient_id(s) for s in pred.columns}
    matched_pids = {pid for pid in pid_map.values() if pid in outcomes.index}
    if len(matched_pids) < 10:
        print(f"    [skip] Pluvicto survival: only {len(matched_pids)} matched")
        return
    # Use one sample per patient (first encountered)
    pid_to_sample: Dict[str, str] = {}
    for s, pid in pid_map.items():
        if pid in matched_pids and pid not in pid_to_sample:
            pid_to_sample[pid] = s
    pids = sorted(pid_to_sample.keys())
    samples = [pid_to_sample[p] for p in pids]

    time = outcomes.loc[pids, "survival_days"]
    event = outcomes.loc[pids, "Death"]
    valid = time.notna() & event.notna()
    pids_v = [p for p, v in zip(pids, valid) if v]
    samples_v = [pid_to_sample[p] for p in pids_v]
    time_v = time.loc[pids_v].astype(float)
    event_v = event.loc[pids_v].astype(int)
    print(f"    Pluvicto survival: {len(pids_v)} patients with events "
          f"({int(event_v.sum())} deaths)")

    pluvicto_subtypes = load_filtered_subtypes_for_reference(
        "CRPC-Pluvicto",
        samples_v,
        minimum_tfx=minimum_tfx,
        report_context="Discovery_Patient CRPC-Pluvicto survival",
    )
    tfx_series_v: Optional[pd.Series] = None
    if pluvicto_subtypes is not None and "tfx" in pluvicto_subtypes.columns:
        # Convert the per-sample subtype table back to the patient IDs used by
        # the survival models so TFx adjustment stays aligned with the chosen
        # baseline sample for each patient.
        tfx_by_pid: Dict[str, float] = {}
        for sample_name in samples_v:
            if sample_name not in pluvicto_subtypes.index:
                continue
            tfx_value = pd.to_numeric(
                pd.Series([pluvicto_subtypes.loc[sample_name, "tfx"]]),
                errors="coerce",
            ).iloc[0]
            patient_id = extract_pluvicto_patient_id(sample_name)
            tfx_by_pid[patient_id] = float(tfx_value) if np.isfinite(tfx_value) else np.nan
        tfx_series_v = pd.Series(tfx_by_pid).reindex(pids_v)

    survival_out = ensure_dir(os.path.join(model_out, f"survival{tag}"))

    _run_pluvicto_score_survival(
        ssgsea_scores,
        "Hallmark pathway scores",
        "pathway",
        survival_out,
        time_v,
        event_v,
        samples_v,
        pids_v,
        tfx_series_v,
        overwrite,
        tag,
        always_km=_PLUVICTO_KM_PATHWAYS,
    )
    _run_pluvicto_score_survival(
        shortlist_scores,
        "ARG.10 / NE.10 / CCP.31 shortlist scores",
        "shortlist",
        survival_out,
        time_v,
        event_v,
        samples_v,
        pids_v,
        tfx_series_v,
        overwrite,
        tag,
    )

    # --- Forest plot 2: clinical / imaging variables ---
    if not _PLUVICTO_CLINICAL_PATH.exists():
        warn_missing_input("Pluvicto clinical / imaging Cox models", _PLUVICTO_CLINICAL_PATH)
        return
    clinical = load_pluvicto_clinical()
    imaging_cols = [
        "PSMA-PET_SUVmax", "PSMA-PET_SUVmean",
        "PSMA-PET_PSMAexpression", "PSMA-PET_Volume",
        "FDG_SUVmax", "FDG_SUVmean", "FDG_TLG", "FDG_Volume",
    ]
    extra_cols = ["Baseline_PSA"]
    clin_cols = [c for c in imaging_cols + extra_cols if c in clinical.columns]
    clin_pids = [p for p in pids_v if p in clinical.index]
    if len(clin_pids) >= 10 and clin_cols:
        clin_covs = clinical.loc[clin_pids, clin_cols]
        time_c = time_v.loc[clin_pids]
        event_c = event_v.loc[clin_pids]

        cox_clin = compute_cox_univariate(time_c, event_c, clin_covs)
        cox_clin.to_csv(
            os.path.join(survival_out, f"cox_clinical_results{tag}.tsv"),
            sep="\t", index=False)
        _summarize_cox_ph_diagnostics(cox_clin, "clinical univariate", ph_column="ph_p")

        cox_clin_mv = None
        cox_clin_mv_valid = None
        if tfx_series_v is not None:
            tfx_clin = pd.to_numeric(tfx_series_v.reindex(clin_pids), errors="coerce")
            cox_clin_mv = compute_cox_multivariate(
                time_c,
                event_c,
                clin_covs,
                tfx_clin,
                adjust_name="TFx",
            )
            cox_clin_mv.to_csv(
                os.path.join(survival_out, f"cox_clinical_results_mv{tag}.tsv"),
                sep="\t",
                index=False,
            )
            _summarize_cox_ph_diagnostics(
                cox_clin_mv,
                "clinical TFx-adjusted",
                ph_column="ph_global_p",
            )
            cox_clin_mv_valid = cox_clin_mv.dropna(subset=["variable", "HR"])

        cox_clin_valid = cox_clin.dropna(subset=["HR"])
        if not cox_clin_valid.empty:
            maybe_forest_plots(
                overwrite,
                cox_clin_valid,
                os.path.join(survival_out, f"forest_clinical{tag}"),
                hr_table_mv=cox_clin_mv_valid,
                title=f"Cox PH — clinical & imaging variables{tag}",
            )
        _plot_pluvicto_significant_multivariate_kms(
            cox_clin_mv,
            clin_covs,
            time_c,
            event_c,
            survival_out,
            "clinical",
            overwrite,
            tag,
        )


def run_pluvicto_clinical_correlations(
    pred: pd.DataFrame,
    model_out: str,
    overwrite: bool,
    *,
    shortlist_scores: Optional[pd.DataFrame] = None,
    hallmark_scores: Optional[pd.DataFrame] = None,
    subtypes_df: Optional[pd.DataFrame] = None,
    cohort_label: str = "CRPC-Pluvicto",
    tag: str = "",
) -> None:
    """Scatter plots: FOLH1 vs PSMA-PET, scores vs imaging/TFx/ctDNA-Q."""
    missing_inputs = [path for path in (_PLUVICTO_CLINICAL_PATH, _PLUVICTO_CTDNA_Q_PATH) if not path.exists()]
    if missing_inputs:
        for path in missing_inputs:
            warn_missing_input("Pluvicto clinical correlations", path)
        return
    clinical = load_pluvicto_clinical()

    # Match prediction samples to clinical data via patient ID
    pid_map = {s: extract_pluvicto_patient_id(s) for s in pred.columns}
    pid_to_sample: Dict[str, str] = {}
    for s, pid in pid_map.items():
        if pid in clinical.index and pid not in pid_to_sample:
            pid_to_sample[pid] = s
    pids = sorted(pid_to_sample.keys())
    samples = [pid_to_sample[p] for p in pids]
    if len(pids) < 5:
        print(f"    [skip] Pluvicto clinical correlations: "
              f"only {len(pids)} matched")
        return
    print(f"    Pluvicto clinical correlations: {len(pids)} patients matched")

    corr_dir = "clinical_correlations" if not tag else f"clinical_correlations{tag}"
    corr_out = ensure_dir(os.path.join(model_out, corr_dir))
    sample_meta = pd.DataFrame(index=pids)
    sample_meta["cohort"] = cohort_label
    sample_meta["status"] = "discovery"
    if subtypes_df is not None and "tfx" in subtypes_df.columns:
        tfx_by_pid: Dict[str, float] = {}
        for sample_name in samples:
            if sample_name not in subtypes_df.index:
                continue
            tfx_value = pd.to_numeric(pd.Series([subtypes_df.loc[sample_name, "tfx"]]), errors="coerce").iloc[0]
            tfx_by_pid[extract_pluvicto_patient_id(sample_name)] = float(tfx_value) if np.isfinite(tfx_value) else np.nan
        sample_meta["tfx"] = pd.Series(tfx_by_pid).reindex(pids)
    ctdna_q_by_sample = _pluvicto_ctdna_q_series(samples)
    ctdna_q_by_pid = {
        extract_pluvicto_patient_id(sample_name): float(ctdna_q)
        for sample_name, ctdna_q in ctdna_q_by_sample.items()
        if np.isfinite(ctdna_q)
    }
    sample_meta["ctdna_q"] = pd.Series(ctdna_q_by_pid).reindex(pids)

    # --- FOLH1 vs PSMA-PET ---
    if "FOLH1" in pred.index:
        folh1_vals = pred.loc["FOLH1", samples].values.astype(float)
        folh1_series = pd.Series(folh1_vals, index=pids)
        for psma_col in ["PSMA-PET_SUVmax", "PSMA-PET_SUVmean",
                         "PSMA-PET_PSMAexpression", "PSMA-PET_Volume"]:
            if psma_col not in clinical.columns:
                continue
            clin_vals = pd.to_numeric(clinical.loc[pids, psma_col], errors="coerce")
            valid = folh1_series.notna() & clin_vals.notna()
            if valid.sum() < 5:
                continue
            log10_y = psma_col.endswith("_Volume") or psma_col.endswith("_TLG")
            maybe(
                clinical_correlation_scatter, overwrite,
                folh1_series[valid], clin_vals[valid],
                os.path.join(corr_out, f"FOLH1_vs_{psma_col}"),
                xlabel="FOLH1 predicted expression (log₂CPM+1)",
                ylabel=f"log10({psma_col})" if log10_y else psma_col,
                title=f"FOLH1 vs {psma_col}",
                sample_meta=sample_meta.loc[valid.index],
                y_log10=log10_y,
            )
    else:
        print("    [skip] FOLH1 not in predictions")

    # --- CCP31 and pathway scores vs TFx / ctDNA-Q; CCP31 vs FDG ---
    ccp31_series: Optional[pd.Series] = None
    ccp31_xlabel = "CCP31 score"
    if shortlist_scores is not None and "CCP.31" in shortlist_scores.index:
        ccp31_series = pd.to_numeric(shortlist_scores.loc["CCP.31"].reindex(samples), errors="coerce")
        ccp31_series.index = pids
        ccp31_xlabel = "CCP31 ssGSEA score"
    else:
        ccp31_name = STANDARD_GENE_SETS.get("CCP31", "CCP31")
        if gene_list_available(ccp31_name):
            ccp31_genes = get_gene_list(ccp31_name)
            ccp31_score = compute_geneset_score(pred[samples], ccp31_genes)
            ccp31_series = pd.Series(ccp31_score.values, index=pids)
            ccp31_xlabel = "CCP31 score (mean log₂CPM+1)"

    score_series: List[Tuple[str, str, pd.Series, str]] = []
    if ccp31_series is not None:
        score_series.append(("CCP31", "CCP31", ccp31_series, ccp31_xlabel))

    if hallmark_scores is not None:
        for hallmark_term, display_name in (
            ("HALLMARK_INFLAMMATORY_RESPONSE", "Hallmark inflammatory response"),
            ("HALLMARK_INTERFERON_GAMMA_RESPONSE", "Hallmark interferon gamma response"),
        ):
            if hallmark_term not in hallmark_scores.index:
                print(f"    [skip] {display_name}: Hallmark score not available")
                continue
            hallmark_series = pd.to_numeric(hallmark_scores.loc[hallmark_term].reindex(samples), errors="coerce")
            hallmark_series.index = pids
            score_series.append(
                (
                    hallmark_term,
                    display_name,
                    hallmark_series,
                    f"{display_name} ssGSEA NES",
                )
            )

    comparators: List[Tuple[str, str, str, pd.Series]] = []
    if "tfx" in sample_meta.columns:
        comparators.append(("TFx", "TFx", "TFx", pd.to_numeric(sample_meta["tfx"], errors="coerce")))
    comparators.append(("ctDNA_Q", "ctDNA-Q", "ctDNA-Q", pd.to_numeric(sample_meta["ctdna_q"], errors="coerce")))

    for score_key, score_display, values, ylabel in score_series:
        for comparator_key, comparator_display, xlabel, comparator_values in comparators:
            valid = values.notna() & comparator_values.notna()
            if int(valid.sum()) < 5:
                print(
                    f"    [skip] {score_display} vs {comparator_display}: fewer than 5 samples with both values"
                )
                continue
            maybe(
                clinical_correlation_scatter,
                overwrite,
                comparator_values[valid],
                values[valid],
                os.path.join(corr_out, f"{analysis_safe_name(score_key)}_vs_{comparator_key}"),
                xlabel=f"log10({xlabel})" if comparator_key == "ctDNA_Q" else xlabel,
                ylabel=ylabel,
                title=f"{score_display} vs {comparator_display}",
                sample_meta=sample_meta.loc[valid.index],
                x_log10=comparator_key == "ctDNA_Q",
            )

    if ccp31_series is not None:
        for fdg_col in ["FDG_SUVmax", "FDG_SUVmean", "FDG_TLG", "FDG_Volume"]:
            if fdg_col not in clinical.columns:
                continue
            clin_vals = pd.to_numeric(clinical.loc[pids, fdg_col], errors="coerce")
            valid = ccp31_series.notna() & clin_vals.notna()
            if valid.sum() < 5:
                continue
            log10_y = fdg_col.endswith("_Volume") or fdg_col.endswith("_TLG")
            maybe(
                clinical_correlation_scatter, overwrite,
                ccp31_series[valid], clin_vals[valid],
                os.path.join(corr_out, f"CCP31_vs_{fdg_col}"),
                xlabel=ccp31_xlabel,
                ylabel=f"log10({fdg_col})" if log10_y else fdg_col,
                title=f"CCP31 vs {fdg_col}",
                sample_meta=sample_meta.loc[valid.index],
                y_log10=log10_y,
            )
    else:
        print("    [skip] CCP31 gene set not available")
