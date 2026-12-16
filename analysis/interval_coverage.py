"""Empirical coverage of the raw central 90% predictive interval in every evaluated population (Calibration group)."""

from __future__ import annotations

from pathlib import Path
from typing import List, Mapping, Sequence

import numpy as np
import pandas as pd

from analysis import estimands as est
from analysis import plot_utils as plots
from analysis.analysis_utils import load_truth
from analysis.cohorts import PATIENT_BENCHMARK_COHORTS, TDS_FOLDS, TDS_SPLIT_PATH, load_tds_split, reserved_crpc_ra_patients
from analysis.common import RunSettings, write_table
from analysis.comparators import HOLDOUT_ROOT, load_benchmark, load_oof_fields, load_proteus_fields, method_path, tds_fold_prediction_path

__all__ = ["interval_coverage_inputs", "run_interval_coverage"]

_CRPC_RA_PREDICTIONS = HOLDOUT_ROOT / "BioDVN" / "CRPC-RA" / "predictions_tumor.tsv"


def interval_coverage_inputs() -> List[Path]:
    """Files the coverage table reads, present or pending."""
    return [
        TDS_SPLIT_PATH, _CRPC_RA_PREDICTIONS, *[tds_fold_prediction_path(fold) for fold in TDS_FOLDS],
        *[method_path("Proteus", dataset) for dataset in (*PATIENT_BENCHMARK_COHORTS, "PHS")],
    ]


def _coverage_rows(
    truth: np.ndarray, lower: np.ndarray, upper: np.ndarray, units: Sequence[str], strata: Sequence[str],
    context: Mapping[str, object], settings: RunSettings,
) -> pd.DataFrame:
    """Coverage of the raw PI90 for one population, per patient and pooled, with unit-resampled intervals."""
    coverage = est.interval_coverage(truth, lower, upper)
    design = est.cluster_design(np.asarray(units, dtype=object), np.asarray(strata, dtype=object))
    sums = lambda values: np.array([np.asarray(values)[positions].sum() for positions in design.members], dtype=np.float64)
    summary = pd.concat([
        est.bootstrap_unit_means({
            "pi90_coverage_equal_patient": est.unit_means(coverage["coverage"], design),
            "pi90_median_width": est.unit_means(coverage["median_width"], design),
        }, design, settings.n_draws, settings.seed),
        est.bootstrap_unit_ratios(
            {"pi90_coverage_pooled_gene_sample_pairs": sums(coverage["n_covered"])},
            {"pi90_coverage_pooled_gene_sample_pairs": sums(coverage["n_pairs"])}, design, settings.n_draws, settings.seed,
        ),
    ], ignore_index=True)
    summary["n_samples"] = int((coverage["n_pairs"] > 0).sum())
    summary["n_gene_sample_pairs"] = int(coverage["n_pairs"].sum())
    summary["nominal"] = 0.90
    for name, value in reversed(list(context.items())):
        summary.insert(0, name, value)
    return summary


def run_interval_coverage(settings: RunSettings) -> List[str]:
    """Empirical coverage of the raw central 90% predictive interval in every evaluated population.

    For each cohort: the inclusive fraction of RNA values with q05 <= RNA <=
    q95, as the equal-patient mean and pooled over gene-sample pairs, and the
    median interval width. Intervals are the model's own; nothing is
    recalibrated. Admixture conditions are reported in Benchmarking_Patient/DepthTFx.
    """
    out_dir = settings.section_dir("Calibration/PI90Coverage")
    tables = []
    oof = load_oof_fields(["truth", "ci_q5", "ci_q95"], settings.cache_dir)
    split = load_tds_split().set_index("Sample")
    for cohort, rows in split.groupby("Cohort"):
        samples = [sample for sample in rows.index if sample in oof["truth"].columns]
        tables.append(_coverage_rows(
            oof["truth"][samples].to_numpy(), oof["ci_q5"][samples].to_numpy(), oof["ci_q95"][samples].to_numpy(),
            rows.loc[samples, "unit"], [cohort] * len(samples),
            {"population": cohort, "predictions": "TDS cross-validation (held-out fold)", "condition": "original"}, settings,
        ))

    reserved = reserved_crpc_ra_patients()
    fields = load_proteus_fields(_CRPC_RA_PREDICTIONS, ["ci_q5", "ci_q95"], settings.cache_dir)
    truth = load_truth("CRPC-RA")
    pairs = [(name, name[len("CRPC-RA_"):]) for name in reserved if name in truth.columns and name[len("CRPC-RA_"):] in fields["ci_q5"].columns]
    if pairs:
        genes = truth.index.intersection(fields["ci_q5"].index)
        tables.append(_coverage_rows(
            truth.loc[genes, [label for label, _ in pairs]].to_numpy(dtype=float),
            fields["ci_q5"].loc[genes, [sample for _, sample in pairs]].to_numpy(), fields["ci_q95"].loc[genes, [sample for _, sample in pairs]].to_numpy(),
            [label for label, _ in pairs], ["CRPC-RA"] * len(pairs),
            {"population": "CRPC-RA (Pluvicto overlap, reserved)", "predictions": "frozen full TDS model", "condition": "original"}, settings,
        ))

    for dataset in (*PATIENT_BENCHMARK_COHORTS, "PHS"):
        benchmark = load_benchmark(dataset, ["Proteus"], settings.cache_dir, with_proteus_fields=True)
        keys = benchmark.samples[["target_depth", "target_tfx"]]
        for (depth, tfx), positions in keys.groupby(["target_depth", "target_tfx"], dropna=False).indices.items():
            condition = "original" if pd.isna(depth) else f"{depth:g}x, target TFx {tfx:g}"
            tables.append(_coverage_rows(
                benchmark.truth[:, positions], benchmark.proteus["ci_q5"][:, positions], benchmark.proteus["ci_q95"][:, positions],
                benchmark.samples["unit"].to_numpy()[positions], benchmark.samples["stratum"].to_numpy()[positions],
                {"population": dataset, "predictions": "frozen full TDS model", "condition": condition}, settings,
            ))
    table = pd.concat(tables, ignore_index=True)
    write_table(table, out_dir / "PI90_coverage.tsv")
    shown = table.loc[table["statistic"].eq("pi90_coverage_equal_patient") & table["condition"].eq("original")].copy()
    shown["annotation"] = [f"{int(units)} units, {int(pairs):,} pairs" for units, pairs in zip(shown["n_units"], shown["n_gene_sample_pairs"])]
    plots.interval_forest(
        shown, str(out_dir / "PI90_coverage_by_population"), label="population", annotation="annotation", reference=0.90, xlim=(0.5, 1.0),
        xlabel="Observed coverage of the raw 90% predictive interval (equal-patient mean, 95% CI)",
    )
    return [f"{len(pairs)} reserved CRPC-RA patients with RNA and frozen predictions"]
