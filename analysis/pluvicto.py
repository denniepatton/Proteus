"""CRPC-Pluvicto: signature scores at cycle 1 and their overall-survival models."""

from __future__ import annotations

import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from analysis.analysis_utils import (
    compute_cox_multivariate,
    compute_cox_univariate,
    compute_logrank_p,
    ensure_dir,
    extract_pluvicto_patient_id,
    load_pluvicto_outcomes,
)
from analysis.program_scores import HALLMARK_MIN_SIZE, SHORTLIST_MIN_SIZE, ranking_universe, score_expression, write_score_tables
from analysis.enrichment_utils import (
    load_gmt as _load_gmt,
)
from analysis.plot_utils import kaplan_meier_plot
from analysis.common import (
    analysis_safe_name,
    load_filtered_subtypes_for_reference,
    maybe,
    maybe_forest_plots,
)
from analysis.differential_expression import GSEA_HALLMARK_GMT, load_shortlist_sets

__all__ = [
    'score_pluvicto_programs',
    'run_pluvicto_survival',
    'select_pluvicto_baseline_samples',
]


# Hallmark pathways whose Kaplan-Meier panels are shown in the manuscript.
_PLUVICTO_KM_PATHWAYS = ("HALLMARK_G2M_CHECKPOINT", "HALLMARK_SPERMATOGENESIS")


# ---------------------------------------------------------------------------
# Discovery_Patient: CRPC-Pluvicto ssGSEA + survival
# ---------------------------------------------------------------------------

def score_pluvicto_programs(pred: pd.DataFrame, model_out: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Hallmark and shortlist ssGSEA enrichment scores of the cycle 1 predictions: (Hallmark, shortlist).

    There is no RNA for this cohort, so the ranking universe is every gene
    predicted for all of its samples. Tables go to
    ``ProgramScores/{Hallmark,Shortlist}/``.
    """
    universe = ranking_universe(pred)
    scored = []
    for family, gene_sets, min_size in (
        ("Hallmark", _load_gmt(GSEA_HALLMARK_GMT, description="Hallmark GMT"), HALLMARK_MIN_SIZE),
        ("Shortlist", load_shortlist_sets(), SHORTLIST_MIN_SIZE),
    ):
        print(f"    {family} scores: {len(gene_sets)} signatures, {pred.shape[1]} samples, {len(universe):,} genes")
        scores = score_expression(pred, gene_sets, universe, min_size)
        write_score_tables(Path(model_out) / "ProgramScores" / family, scores)
        scored.append(scores)
    return scored[0], scored[1]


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
            f"km_{output_stem}_{analysis_safe_name(feature_name)}",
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
            title=f"Kaplan-Meier — {feature_name}",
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
            os.path.join(survival_out, f"km_{output_stem}_denominators.tsv"), sep="\t", index=False,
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
        os.path.join(survival_out, f"cox_{output_stem}_results.tsv"),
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
            os.path.join(survival_out, f"cox_{output_stem}_results_mv.tsv"),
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
        os.path.join(survival_out, f"forest_{output_stem}"),
        hr_table_mv=show_rows_mv,
        title=f"Cox PH — {score_label}",
    )
    _plot_pluvicto_significant_multivariate_kms(
        cox_scores_mv,
        covariates,
        time_s,
        event_s,
        survival_out,
        output_stem,
        overwrite,
        always=always_km,
    )


def run_pluvicto_survival(
    pred: pd.DataFrame,
    ssgsea_scores: Optional[pd.DataFrame],
    shortlist_scores: Optional[pd.DataFrame],
    model_out: str,
    overwrite: bool,
    minimum_tfx: float = 0.0,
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

    survival_out = ensure_dir(os.path.join(model_out, "survival"))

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
    )
