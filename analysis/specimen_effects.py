"""Whether held-out accuracy depends on the blood component or the post-mortem interval (Validation_Patient/SpecimenEffects)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Mapping, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from analysis import estimands as est
from analysis import plot_utils as plots
from analysis.analysis_utils import _mdn_activity_odds_ratio, load_truth
from analysis.cohorts import PROJECT_ROOT, TDS_FOLDS, TDS_SPLIT_PATH, load_tds_split, reserved_crpc_ra_patients
from analysis.common import RunSettings, write_table
from analysis.comparators import HOLDOUT_ROOT, load_benchmark, load_oof_fields, load_proteus_fields, method_path, tds_fold_prediction_path

__all__ = ["SPECIMEN_METADATA_PATH", "METRICS", "specimen_effects_inputs", "load_specimen_metadata", "sample_metrics", "run_specimen_effects"]

# Exported from data/CohortSummaries.xlsx (the source of Supplementary Table 1); regenerate it when that workbook changes.
SPECIMEN_METADATA_PATH = PROJECT_ROOT / "reference" / "specimen_metadata.tsv"
_CRPC_RA_PREDICTIONS = HOLDOUT_ROOT / "BioDVN" / "CRPC-RA" / "predictions_tumor.tsv"
COHORTS = ("CRPC-RA", "BLCA-RA")
COMPONENTS = ("serum", "plasma")
_FIELDS = ("prediction_mean", "ci_q5", "ci_q95", "pi_normal")
# Per-sample quantity -> axis label.
METRICS: Dict[str, str] = {
    "sample_rho": "Sample \u03c1",
    "mae": "MAE, log2(CPM+1)",
    "pi90_width": "Median PI90 width, log2(CPM+1)",
    "pi90_coverage": "Observed PI90 coverage",
    "abstention_rate": "Abstention rate",
}
# The smallest group a rank test is run on; smaller groups are listed without a test.
_MIN_GROUP = 3


def specimen_effects_inputs() -> List[Path]:
    """Files the specimen analysis reads, present or pending."""
    return [
        SPECIMEN_METADATA_PATH, TDS_SPLIT_PATH, _CRPC_RA_PREDICTIONS, method_path("Proteus", "BLCA-RA"),
        *[tds_fold_prediction_path(fold) for fold in TDS_FOLDS],
    ]


def load_specimen_metadata(path: Path = SPECIMEN_METADATA_PATH) -> pd.DataFrame:
    """Blood component and death-to-tissue-acquisition interval of each rapid-autopsy patient, indexed by RNA label name.

    Supplementary Table 1 names BLCA-RA libraries ``BC-TAN_<id>``; the labels name the patient ``BLCA-RA_<id>``.
    """
    table = pd.read_csv(path, sep="\t")
    missing = {"cohort", "sample", "component", "death_to_tan_hours"}.difference(table.columns)
    if missing:
        raise ValueError(f"{path} is missing columns {sorted(missing)}.")
    unknown = sorted(set(table["component"].dropna()) - set(COMPONENTS))
    if unknown:
        raise ValueError(f"{path}: component must be one of {COMPONENTS}, found {unknown}.")
    table["patient"] = [f"BLCA-RA_{sample[len('BC-TAN_'):]}" if sample.startswith("BC-TAN_") else sample for sample in table["sample"]]
    if table["patient"].duplicated().any():
        raise ValueError(f"{path} lists a patient more than once.")
    return table.set_index("patient")[["cohort", "component", "death_to_tan_hours"]]


def sample_metrics(truth: np.ndarray, fields: Mapping[str, np.ndarray]) -> pd.DataFrame:
    """Per-sample agreement, error, interval width and coverage, and the share of genes whose call is withheld."""
    coverage = est.interval_coverage(truth, fields["ci_q5"], fields["ci_q95"])
    aor = _mdn_activity_odds_ratio(None, None, fields["pi_normal"])
    active, inactive = est.aor_calls(aor)
    scored = np.isfinite(aor)
    with np.errstate(invalid="ignore", divide="ignore"):
        abstention = (scored & ~active & ~inactive).sum(axis=0) / scored.sum(axis=0)
    return pd.DataFrame({
        "sample_rho": est.sample_spearman(truth, fields["prediction_mean"])[0], "mae": est.sample_errors(truth, fields["prediction_mean"])["mae"],
        "pi90_width": coverage["median_width"], "pi90_coverage": coverage["coverage"], "abstention_rate": abstention,
    })


def _crpc_ra(cache_dir: Path) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame], pd.Series]:
    """Truth and Proteus outputs of every CRPC-RA patient under its routing: held-out fold, or frozen model for the reserved patients."""
    oof = load_oof_fields(["truth", *_FIELDS], cache_dir)
    split = load_tds_split()
    development = [sample for sample in split.loc[split["Cohort"] == "CRPC-RA", "Sample"] if sample in oof["truth"].columns]
    frozen = load_proteus_fields(_CRPC_RA_PREDICTIONS, _FIELDS, cache_dir)
    labels = load_truth("CRPC-RA")
    prefix = len("CRPC-RA_")
    reserved = [name for name in reserved_crpc_ra_patients() if name in labels.columns and name[prefix:] in frozen["prediction_mean"].columns]
    genes = oof["truth"].index.intersection(frozen["prediction_mean"].index).intersection(labels.index)
    truth = pd.concat([oof["truth"].loc[genes, development], labels.loc[genes, reserved].astype(float)], axis=1)
    fields = {
        field: pd.concat([oof[field].loc[genes, development], frozen[field].loc[genes, [name[prefix:] for name in reserved]].set_axis(reserved, axis=1)], axis=1)
        for field in _FIELDS
    }
    route = pd.Series(["TDS cross-validation (held-out fold)"] * len(development) + ["frozen full TDS model"] * len(reserved), index=truth.columns)
    return truth, fields, route


def _blca_ra(cache_dir: Path) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame], pd.Series]:
    benchmark = load_benchmark("BLCA-RA", ["Proteus"], cache_dir, with_proteus_fields=True)
    patients = pd.Index(benchmark.samples["unit"], name="patient")
    if patients.duplicated().any():
        raise ValueError("BLCA-RA holds more than one original-depth library for a patient.")
    truth = pd.DataFrame(benchmark.truth, index=benchmark.genes, columns=patients)
    fields = {field: pd.DataFrame(benchmark.proteus[field], index=benchmark.genes, columns=patients) for field in _FIELDS}
    return truth, fields, pd.Series("frozen full TDS model", index=patients)


def _component_gvw(truth: pd.DataFrame, prediction: pd.DataFrame, component: pd.Series, settings: RunSettings) -> pd.DataFrame:
    """rho-GVW among the patients of each blood component and their difference; patients are resampled within component."""
    design = est.cluster_design(truth.columns.to_numpy(dtype=object), component.to_numpy(dtype=object))
    truth_values, prediction_values, groups = truth.to_numpy(dtype=np.float64), prediction.to_numpy(dtype=np.float64), component.to_numpy(dtype=object)

    def by_component(draw: np.ndarray) -> Dict[str, float]:
        columns = est.draw_columns(design, draw)
        values = {
            name: est.gvw_spearman(truth_values[:, columns[groups[columns] == name]], prediction_values[:, columns[groups[columns] == name]])
            for name in COMPONENTS
        }
        return {**values, f"{COMPONENTS[1]} minus {COMPONENTS[0]}": values[COMPONENTS[1]] - values[COMPONENTS[0]]}

    summary = est.paired_cluster_bootstrap(by_component, design, settings.n_draws, settings.seed, settings.n_workers)
    summary = summary.rename(columns={"statistic": "component"})
    summary["n_patients"] = summary["component"].map(component.value_counts())
    return summary


def run_specimen_effects(settings: RunSettings) -> List[str]:
    """Held-out accuracy of the rapid-autopsy cohorts by blood component, and against the interval from death to tissue acquisition.

    Every patient is scored on its routed prediction. Per-sample quantities
    are compared between serum and plasma within a cohort by a two-sided
    Mann-Whitney test. rho-GVW is a property of a group of patients, so it is
    given per component for CRPC-RA only: a gene needs five patients, and
    BLCA-RA has four per component. The interval is recorded for BLCA-RA.
    """
    out_dir = settings.section_dir("Validation_Patient/SpecimenEffects")
    metadata = load_specimen_metadata()
    notes: List[str] = []
    rows, tests = [], []
    populations = {"CRPC-RA": _crpc_ra(settings.cache_dir), "BLCA-RA": _blca_ra(settings.cache_dir)}
    for cohort, (truth, fields, route) in populations.items():
        described = [patient for patient in truth.columns if patient in metadata.index and pd.notna(metadata.at[patient, "component"])]
        undescribed = sorted(set(truth.columns) - set(described))
        if undescribed:
            notes.append(f"{cohort}: {len(undescribed)} patients without a recorded blood component are left out ({', '.join(undescribed)})")
        truth = truth[described]
        fields = {field: matrix[described] for field, matrix in fields.items()}
        populations[cohort] = (truth, fields, route[described])
        metrics = sample_metrics(truth.to_numpy(dtype=np.float64), {field: matrix.to_numpy(dtype=np.float64) for field, matrix in fields.items()})
        metrics.insert(0, "predictions", route[described].to_numpy())
        metrics.insert(0, "death_to_tan_hours", metadata.loc[described, "death_to_tan_hours"].to_numpy())
        metrics.insert(0, "component", metadata.loc[described, "component"].to_numpy())
        metrics.insert(0, "patient", described)
        metrics.insert(0, "cohort", cohort)
        rows.append(metrics)
        for metric in METRICS:
            groups = [metrics.loc[metrics["component"] == name, metric].dropna() for name in COMPONENTS]
            testable = all(len(group) >= _MIN_GROUP for group in groups)
            tests.append({
                "cohort": cohort, "metric": metric, **{f"n_{name}": len(group) for name, group in zip(COMPONENTS, groups)},
                **{f"median_{name}": float(group.median()) if len(group) else np.nan for name, group in zip(COMPONENTS, groups)},
                "mannwhitney_p": float(stats.mannwhitneyu(groups[0], groups[1], alternative="two-sided").pvalue) if testable else np.nan,
            })
    table = pd.concat(rows, ignore_index=True)
    test_table = pd.DataFrame(tests)
    write_table(test_table, out_dir / "blood_component_tests.tsv")
    plots.grouped_metric_boxes(
        table, str(out_dir / "sample_metrics_by_blood_component"), metrics=METRICS, group="cohort", group_order=list(COHORTS),
        status="component", status_order=list(COMPONENTS),
        pvalues={(row.metric, row.cohort): row.mannwhitney_p for row in test_table.itertuples()},
    )

    truth, fields, _ = populations["CRPC-RA"]
    component = metadata.loc[truth.columns, "component"]
    if all((component == name).sum() >= est.MIN_CORRELATION_N for name in COMPONENTS):
        gvw = _component_gvw(truth, fields["prediction_mean"], component, settings)
        gvw.insert(0, "cohort", "CRPC-RA")
        write_table(gvw, out_dir / "gvw_rho_by_blood_component.tsv")
        plots.interval_points(
            gvw.loc[gvw["component"].isin(COMPONENTS)], str(out_dir / "gvw_rho_by_blood_component"), x="component", series="cohort",
            x_order=list(COMPONENTS), series_order=["CRPC-RA"], ylabel="\u03c1GVW (95% CI, patients resampled)",
            connect=False, annotate="n_patients",
        )
    else:
        notes.append("CRPC-RA: fewer than five patients in a blood component; rho-GVW by component not computed")

    timed = table.loc[table["death_to_tan_hours"].notna()].set_index("patient")
    associations = []
    for metric, label in METRICS.items():
        paired = timed[["death_to_tan_hours", metric]].dropna()
        if len(paired) < est.MIN_CORRELATION_N or paired[metric].nunique() < 2:
            continue
        association = stats.spearmanr(paired["death_to_tan_hours"], paired[metric])
        associations.append({"cohort": "/".join(sorted(set(timed["cohort"]))), "metric": metric, "n_patients": len(paired), "spearman_rho": float(association.statistic), "spearman_p": float(association.pvalue)})
        plots.clinical_correlation_scatter(
            paired["death_to_tan_hours"], paired[metric], str(out_dir / f"{metric}_by_death_to_tissue_acquisition"),
            xlabel="Death to tissue acquisition (h)", ylabel=label, title="/".join(sorted(set(timed["cohort"]))),
        )
    write_table(pd.DataFrame(associations), out_dir / "death_to_tissue_acquisition_associations.tsv")
    return [*notes, *[f"{cohort}: {int((table['cohort'] == cohort).sum())} patients" for cohort in COHORTS]]
