"""The TDS model against production models that never saw a cohort (Validation_Patient/LeaveCohortOut)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from analysis import estimands as est
from analysis import plot_utils as plots
from analysis.analysis_utils import read_long_matrices
from analysis.cohorts import PROJECT_ROOT, TDS_FOLDS, TDS_SPLIT_PATH, condition_table, load_tds_split
from analysis.common import RunSettings, split_statistic, warn_missing_input, write_table
from analysis.comparators import HOLDOUT_ROOT, common_finite, load_oof_fields, load_proteus_fields, tds_fold_prediction_path

__all__ = ["COHORTS", "TDS_MODEL", "PRODUCTION_MODEL", "leave_cohort_out_inputs", "score_models", "run_leave_cohort_out"]

PRODUCTION_CV_DIR = PROJECT_ROOT / "results_training" / "proteus_production-model"
PRODUCTION_SPLIT_PATH = PROJECT_ROOT / "data" / "Production_sample-splits.tsv"
COHORTS = ("CRPC-RA", "SCLC", "CRPC-WCDT", "BLCA-RA", "CUP")
TDS_MODEL = "TDS model"
PRODUCTION_MODEL = "Production model, cohort held out"
_FIELDS = ("prediction_mean", "ci_q5", "ci_q95")
# How the TDS model is evaluated on a cohort; the production model never saw any of them.
_TDS_CROSS_VALIDATION = "Cohort in TDS training (5-fold cross-validation)"
_TDS_HELD_OUT = "Cohort unseen by the TDS model"
_METRICS = {
    "gvw_rho": ("gvw_rho", "\u03c1GVW (95% CI, patients resampled)", None),
    "mae": ("MAE", "Mean absolute error, log2(CPM+1) (95% CI)", None),
    "sample_rho": ("sample_rho", "Mean sample \u03c1 (95% CI)", None),
    "pi90_coverage": ("PI90_coverage", "Observed coverage of PI90 (equal-patient mean, 95% CI)", 0.90),
}


def _production_folds() -> Dict[str, int]:
    """Fold of the production leave-one-cohort-out split that holds each patient cohort out."""
    split = pd.read_csv(PRODUCTION_SPLIT_PATH, sep="\t", dtype={"Cohort": str, "Sample": str})
    folds: Dict[str, int] = {}
    for cohort in COHORTS:
        held_out = sorted(set(split.loc[split["Cohort"] == cohort, "Fold"]) - {0})
        if len(held_out) != 1:
            raise ValueError(f"{PRODUCTION_SPLIT_PATH}: {cohort} must be held out in exactly one fold, found {held_out}.")
        folds[cohort] = int(held_out[0])
    return folds


def _production_path(fold: int) -> Path:
    return PRODUCTION_CV_DIR / f"CV-fold_{fold}" / f"validation-fold_{fold}_predictions_tumor.tsv"


def _frozen_path(cohort: str) -> Path:
    return HOLDOUT_ROOT / "BioDVN" / cohort / "predictions_tumor.tsv"


def leave_cohort_out_inputs() -> List[Path]:
    """Files the comparison reads, present or pending."""
    tds_cohorts = set(load_tds_split()["Cohort"])
    return [
        PRODUCTION_SPLIT_PATH, TDS_SPLIT_PATH, *[_production_path(fold) for fold in _production_folds().values()],
        *[tds_fold_prediction_path(fold) for fold in TDS_FOLDS], *[_frozen_path(cohort) for cohort in COHORTS if cohort not in tds_cohorts],
    ]


def score_models(
    truth: np.ndarray, fields: Mapping[str, Mapping[str, np.ndarray]], design: est.ClusterDesign, settings: RunSettings,
) -> pd.DataFrame:
    """rho-GVW, error, sample-level correlation and PI90 coverage of two models on the pairs both predict, with paired intervals.

    ``fields`` maps the model name to its ``prediction_mean``, ``ci_q5`` and
    ``ci_q95``. Differences are the second model minus the first, recomputed
    inside every draw of patients.
    """
    first, second = list(fields)
    shared = common_finite(truth, [fields[model]["prediction_mean"] for model in fields])
    truth = np.where(shared, truth, np.nan)
    predictions = {model: np.where(shared, fields[model]["prediction_mean"], np.nan) for model in fields}
    unit_values: Dict[str, np.ndarray] = {}
    for model in fields:
        coverage = est.interval_coverage(truth, fields[model]["ci_q5"], fields[model]["ci_q95"])
        unit_values[f"sample_rho|{model}"] = est.unit_means(est.sample_spearman(truth, predictions[model])[0], design)
        unit_values[f"mae|{model}"] = est.unit_means(est.sample_errors(truth, predictions[model])["mae"], design)
        unit_values[f"pi90_coverage|{model}"] = est.unit_means(coverage["coverage"], design)
    for metric in ("sample_rho", "mae", "pi90_coverage"):
        unit_values[f"{metric}|{second}|{first}"] = unit_values[f"{metric}|{second}"] - unit_values[f"{metric}|{first}"]

    def agreement(draw: np.ndarray) -> Dict[str, float]:
        columns = est.draw_columns(design, draw)
        values = est.gvw_spearman_shared(truth[:, columns], {model: matrix[:, columns] for model, matrix in predictions.items()})
        named = {f"gvw_rho|{model}": value for model, value in values.items()}
        named[f"gvw_rho|{second}|{first}"] = values[second] - values[first]
        return named

    summary = split_statistic(pd.concat([
        est.bootstrap_unit_means(unit_values, design, settings.n_draws, settings.seed),
        est.paired_cluster_bootstrap(agreement, design, settings.n_draws, settings.seed, settings.n_workers),
    ], ignore_index=True))
    summary["n_pairs"] = int(shared.sum())
    return summary


def _cohort_models(
    cohort: str, fold: int, split: pd.DataFrame, oof: Optional[Mapping[str, pd.DataFrame]], cache_dir: Path,
) -> Optional[Tuple[pd.DataFrame, Dict[str, Dict[str, pd.DataFrame]], str]]:
    """Truth and the outputs of both models for the patients both predict, or None when an input is pending."""
    if not _production_path(fold).exists():
        warn_missing_input(f"Validation_Patient/LeaveCohortOut production predictions with {cohort} held out", _production_path(fold))
        return None
    production = read_long_matrices(_production_path(fold), ["truth", *_FIELDS], "long", cache_dir)
    in_tds = split.loc[split["Cohort"] == cohort, "Sample"].tolist()
    if in_tds:
        if oof is None:
            return None
        tds, candidates, evaluation = {field: oof[field] for field in _FIELDS}, in_tds, _TDS_CROSS_VALIDATION
    else:
        if not _frozen_path(cohort).exists():
            warn_missing_input(f"Validation_Patient/LeaveCohortOut TDS predictions for {cohort}", _frozen_path(cohort))
            return None
        tds = load_proteus_fields(_frozen_path(cohort), _FIELDS, cache_dir)
        candidates, evaluation = list(production["truth"].columns), _TDS_HELD_OUT
    samples = [sample for sample in candidates if sample in production["truth"].columns and sample in tds["prediction_mean"].columns]
    genes = production["truth"].index.intersection(tds["prediction_mean"].index)
    models = {
        TDS_MODEL: {field: tds[field].loc[genes, samples] for field in _FIELDS},
        PRODUCTION_MODEL: {field: production[field].loc[genes, samples] for field in _FIELDS},
    }
    return production["truth"].loc[genes, samples], models, evaluation


def run_leave_cohort_out(settings: RunSettings) -> List[str]:
    """What a cohort's own patients in training are worth, and what more cohorts in training add.

    Each patient cohort is scored twice on the same patients and genes: with
    the TDS model (out of fold for CRPC-RA and SCLC, whose other patients it
    trained on; frozen for the cohorts it never saw) and with the production
    model of the fold that held the whole cohort out. Reserved CRPC-RA
    patients are not in TDS cross-validation and are left out. This is the
    one analysis that reads production predictions.
    """
    out_dir = settings.section_dir("Validation_Patient/LeaveCohortOut")
    split = load_tds_split()
    oof = None
    if all(tds_fold_prediction_path(fold).exists() for fold in TDS_FOLDS):
        oof = load_oof_fields(_FIELDS, settings.cache_dir)
    tables, notes = [], []
    for cohort, fold in _production_folds().items():
        loaded = _cohort_models(cohort, fold, split, oof, settings.cache_dir)
        if loaded is None:
            notes.append(f"{cohort}: pending predictions")
            continue
        truth, models, evaluation = loaded
        samples = list(truth.columns)
        units = condition_table(samples, cohort=cohort)["unit"].to_numpy() if cohort in ("CRPC-WCDT", "BLCA-RA") else np.array(samples, dtype=object)
        design = est.cluster_design(units, np.full(len(samples), cohort, dtype=object))
        table = score_models(
            truth.to_numpy(dtype=np.float64), {model: {field: matrix.to_numpy(dtype=np.float64) for field, matrix in fields.items()} for model, fields in models.items()},
            design, settings,
        )
        table.insert(0, "tds_evaluation", evaluation)
        table.insert(0, "production_fold", fold)
        table.insert(0, "cohort", cohort)
        tables.append(table)
        notes.append(f"{cohort}: {len(design.clusters)} patients, production fold {fold}; {evaluation}")
    if not tables:
        return notes
    estimates = pd.concat(tables, ignore_index=True)
    write_table(estimates, out_dir / "estimates.tsv")
    panel_orders = {
        evaluation: [cohort for cohort in COHORTS if cohort in set(estimates.loc[estimates["tds_evaluation"] == evaluation, "cohort"])]
        for evaluation in (_TDS_CROSS_VALIDATION, _TDS_HELD_OUT)
    }
    shown = estimates.loc[estimates["comparator"].eq("")]
    for metric, (stem, ylabel, reference) in _METRICS.items():
        plots.interval_points(
            shown.loc[shown["metric"] == metric], str(out_dir / f"{stem}_TDS_vs_production"), x="cohort", series="method", x_order=list(COHORTS),
            series_order=[TDS_MODEL, PRODUCTION_MODEL], facet="tds_evaluation", facet_order=[name for name, order in panel_orders.items() if order],
            facet_x_order=panel_orders, ylabel=ylabel, reference=reference, connect=False, annotate="n_units",
            colors={TDS_MODEL: "#1F78B4", PRODUCTION_MODEL: "#E66100"},
        )
    return notes
