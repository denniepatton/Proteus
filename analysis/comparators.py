"""Registered expression-inference methods and the aligned benchmark datasets they are scored on.

Each method is described once (inputs, pooling, gene mapping, output scale,
prediction file) and read into a genes x samples matrix on shared sample
identifiers. A benchmark holds the RNA truth, every available method and the
condition of each sample; contrasts are then scored on identical finite
observations. Method names are the labels used in the benchmark panels.
"""

from __future__ import annotations

from functools import lru_cache
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from analysis.analysis_utils import load_holdout_predictions_epicseq, load_truth, read_long_matrices
from analysis.cohorts import (
    HELD_OUT_PATIENT_COHORTS, PATIENT_TRAINING_COHORTS, PDX_TRAINING_COHORTS, PROJECT_ROOT, TDS_CV_DIR, TDS_FOLDS, XGBOOST_TRAINING_ROOT,
    canonical_sample_id, condition_table, load_tds_split, reserved_crpc_ra_patients, training_units,
)
from analysis.common import warn_missing_input, warn_substituted_input
from analysis.estimands import ACTIVITY_THRESHOLD, youden_cut

__all__ = [
    "Method", "METHODS", "BASELINES", "EPIC_SCORE_COLUMNS", "DATASETS", "PROTEUS_FIELDS", "Benchmark",
    "method_paths", "method_path", "load_method_matrix", "load_proteus_fields", "tds_fold_prediction_path", "load_oof_fields",
    "load_benchmark", "common_finite", "activity_population", "coverage_table", "method_registry_table",
    "training_expression_baseline", "DEVELOPMENT_PREDICTIONS", "CUT_COLUMNS", "development_fold_paths", "development_cuts", "activity_cut",
]

HOLDOUT_ROOT = PROJECT_ROOT / "results_holdout"
# Dataset name -> directory under each method. ``PHA`` holds the patient-healthy
# admixtures of CRPC-WCDT and BLCA-RA together with the same libraries
# downsampled in depth at their native tumor fraction (``<parent>_native_<depth>x``).
DATASETS = ("CRPC-WCDT", "BLCA-RA", "CUP", "PHS", "PHA")
# APEX writes one matrix per run: its PHA samples are split over two runs, and the original-depth
# libraries of both patient cohorts share one.
_APEX_DIRECTORIES = {"PHA": ("admixtures", "natives"), "PHS": ("s3",), "CRPC-WCDT": ("raw",), "BLCA-RA": ("raw",)}
_APEX_MATRIX = "apex_k4k36_expression_matrix.tsv"
# Stand-in while the original-depth APEX run is pending: the same libraries downsampled to 30x at
# their native tumor fraction, read from the ``natives`` run under their parents' names.
_APEX_ORIGINAL_DEPTH_STAND_IN = ("natives", "_native_30x")
_APEX_STAND_IN_PARENT_PREFIX = {"CRPC-WCDT": "DTB-", "BLCA-RA": "BC-TAN_"}
PROTEUS_FIELDS = ("prediction_mean", "ci_q5", "ci_q95", "pi_normal")
# Predictors built from the TDS training labels alone: the per-gene training mean.
BASELINES = ("TrainingMean",)
# The EPIC-Seq scores are read together so that the three methods share one parsed table.
EPIC_SCORE_COLUMNS = ("inferredGEP", "PFE", "NDR_relative_2k")


@dataclass(frozen=True)
class Method:
    """An expression-inference method as it enters the benchmarks.

    ``reader`` and ``column`` say how its prediction file is parsed.
    ``rna_scale`` states whether the output is log2(CPM+1) like the RNA
    truth. Absolute errors and the fixed RNA activity threshold apply only to
    such outputs; other outputs are compared by rank and ROC alone.
    """
    name: str
    label: str
    reader: str
    column: Optional[str]
    rna_scale: bool
    directory: str
    inputs: str
    pooling: str
    gene_mapping: str
    version: str


_TRITON_SCALARS = "12 Triton TSS-window and 12 gene-body regional scalars plus 3 reference scalars (exon count, transcript length, mRNA size)"
_MANE = "MANE Select v1.3 gene symbols; one promoter per gene"
_EPIC_INPUTS = "promoter fragment-length entropy (PFE) and nucleosome-depleted-region depth from WGS"
_EPIC_MAPPING = "EPIC-Seq TSS table mapped to gene symbols; mean over the TSS records of a gene"

METHODS: Dict[str, Method] = {method.name: method for method in (
    Method(
        "Proteus", "Proteus", "proteus", "prediction_mean", True, "BioDVN",
        f"per-base cfDNA tracks and sequence of the oriented 2-kb promoter window, {_TRITON_SCALARS}",
        "learned convolutional encoder over the promoter window; no manual pooling", _MANE,
        "final TDS model (trained_models/manuscript_model)",
    ),
    Method(
        "Proteus_NoSeq", "Proteus, no sequence", "proteus", "prediction_mean", True, "BioDVN_NoSeq",
        f"per-base cfDNA tracks of the promoter window without sequence, {_TRITON_SCALARS}",
        "learned convolutional encoder", _MANE, "TDS ablation (trained_models/manuscript_model_no-seq)",
    ),
    Method(
        "Proteus_OnlySeq", "Proteus, sequence only", "proteus", "prediction_mean", True, "BioDVN_OnlySeq",
        "promoter sequence only (no cfDNA track or regional scalar)",
        "learned convolutional encoder", _MANE, "TDS ablation (trained_models/manuscript_model_only-seq)",
    ),
    Method(
        "Proteus_ScalarsOnly", "Proteus, regional scalars only", "proteus", "prediction_mean", True, "BioDVN_ScalarsOnly",
        f"{_TRITON_SCALARS}; no promoter track or sequence",
        "none: region-level scalars only (no convolutional encoder)", _MANE,
        "TDS ablation (trained_models/manuscript_model_scalars-only)",
    ),
    Method(
        "Proteus_SignalsOnly", "Proteus, spatial tracks only", "proteus", "prediction_mean", True, "BioDVN_SignalsOnly",
        "per-base cfDNA tracks of the promoter window and the 3 reference scalars; no sequence or regional cfDNA scalar",
        "learned convolutional encoder", _MANE, "TDS ablation (trained_models/manuscript_model_signals-only)",
    ),
    Method(
        "Proteus_SignalsTSS", "Proteus, spatial tracks and TSS scalars", "proteus", "prediction_mean", True, "BioDVN_SignalsTSS",
        "per-base cfDNA tracks of the promoter window, the 12 TSS-window regional scalars and the 3 reference scalars; "
        "no sequence or gene-body scalar",
        "learned convolutional encoder", _MANE, "TDS ablation (trained_models/manuscript_model_signals-tss)",
    ),
    Method(
        "Proteus_Point", "Proteus, point estimate", "proteus", "prediction_mean", True, "BioDVN_Point",
        f"per-base cfDNA tracks and sequence of the oriented 2-kb promoter window, {_TRITON_SCALARS}",
        "learned convolutional encoder over the promoter window; no manual pooling", _MANE,
        "TDS deterministic control (trained_models/manuscript_model_point): one location per gene with a fixed narrow "
        "spread, trained on smoothed absolute error; its intervals are not a forecast",
    ),
    Method(
        "XGBoost", "XGBoost (regional)", "long", "prediction", True, "XGBoost_scalars", _TRITON_SCALARS,
        "none: region-level scalars only", _MANE, "retrained on the TDS split (results_training/tuning_runs/xgboost_scalars)",
    ),
    Method(
        "XGBoost_Full", "XGBoost (regional + pooled spatial)", "long", "prediction", True, "XGBoost_full",
        f"{_TRITON_SCALARS}; promoter tracks averaged in 50-bp bins, per-bin base composition, 3-mer frequencies (611 features)",
        "fixed 50-bp spatial bins and window-level k-mer counts", _MANE,
        "retrained on the TDS split (results_training/tuning_runs/xgboost_full)",
    ),
    Method(
        "kNN_cfDNA", "cfDNA nearest neighbours", "long", "prediction", True, "kNN_cfDNA",
        "24 Triton regional scalars per gene, standardised on the training bank",
        "none: mean tumor RNA of the 3 nearest training units", _MANE, "analysis/knn_baseline.py on the TDS split",
    ),
    Method(
        "EPIC_GEP", "EPIC-Seq inferred expression", "epic", "inferredGEP", False, "EPIC-Seq", _EPIC_INPUTS,
        "EPIC-Seq reference model over PFE and NDR", _EPIC_MAPPING,
        "EPIC-Seq WGS mode, inferredGEP; scale set by its reference model, not RNA log2(CPM+1)",
    ),
    Method(
        "EPIC_NDR", "EPIC-Seq NDR depth", "epic", "NDR_relative_2k", False, "EPIC-Seq", _EPIC_INPUTS,
        "relative depth of the nucleosome-depleted region", _EPIC_MAPPING,
        "EPIC-Seq WGS mode, NDR_relative_2k with its sign reversed (depletion rises with expression)",
    ),
    Method(
        "EPIC_PFE", "EPIC-Seq PFE", "epic", "PFE", False, "EPIC-Seq", _EPIC_INPUTS,
        "promoter fragment-length entropy", _EPIC_MAPPING, "EPIC-Seq WGS mode, raw PFE output",
    ),
    Method(
        "APEX", "APEX", "apex", None, False, "APEX",
        "cfDNA histone-mark-informed promoter and gene-body coverage model (k4/k36 setting)",
        "method-internal regional pooling", "APEX gene symbols",
        "apex_k4k36 expression matrix; scale not verified against RNA log2(CPM+1)",
    ),
)}


def method_paths(method: str, dataset: str) -> Tuple[Path, ...]:
    """Prediction files of ``method`` for ``dataset``; empty where the method has no such input by design."""
    spec = METHODS[method]
    if spec.reader == "apex":
        root = HOLDOUT_ROOT / spec.directory / "grouped"
        paths = tuple(root / directory / _APEX_MATRIX for directory in _APEX_DIRECTORIES.get(dataset, ()))
        if _apex_stand_in(dataset, paths) is not None:
            return (_apex_stand_in(dataset, paths),)  # type: ignore[return-value]
        return paths
    if spec.reader == "epic":
        return (HOLDOUT_ROOT / spec.directory / dataset / "EPICSeqInferredExpressionValues.txt",)
    return (HOLDOUT_ROOT / spec.directory / dataset / "predictions_tumor.tsv",)


def _apex_stand_in(dataset: str, paths: Tuple[Path, ...]) -> Optional[Path]:
    """The 30x native-tumor-fraction APEX matrix when the original-depth matrix of a patient cohort is absent, else None."""
    if _APEX_DIRECTORIES.get(dataset) != ("raw",) or paths[0].exists():
        return None
    stand_in = paths[0].parents[1] / _APEX_ORIGINAL_DEPTH_STAND_IN[0] / _APEX_MATRIX
    return stand_in if stand_in.exists() else None


def method_path(method: str, dataset: str) -> Path:
    """The prediction file of a method that keeps ``dataset`` in a single file."""
    paths = method_paths(method, dataset)
    if len(paths) != 1:
        raise ValueError(f"{method} keeps {dataset} in {len(paths)} files; use method_paths.")
    return paths[0]


def load_method_matrix(method: str, dataset: str, cache_dir: Optional[Path] = None) -> Optional[pd.DataFrame]:
    """Continuous scores of ``method`` (genes x canonical samples), or None when no input file exists."""
    spec = METHODS[method]
    paths = [path for path in method_paths(method, dataset) if path.exists()]
    if not paths:
        return None
    if spec.reader == "apex":
        matrix = pd.concat(
            [pd.read_csv(path, sep="\t", index_col=0).apply(pd.to_numeric, errors="coerce") for path in paths], axis=1,
        )
        original = tuple(HOLDOUT_ROOT / spec.directory / "grouped" / directory / _APEX_MATRIX for directory in _APEX_DIRECTORIES[dataset])
        if _apex_stand_in(dataset, original) is not None:
            suffix = _APEX_ORIGINAL_DEPTH_STAND_IN[1]
            warn_substituted_input(
                f"APEX original-depth predictions for {dataset}", original[0], paths[0],
                f"APEX is scored on the {suffix.strip('_')} libraries in place of the original-depth ones; not for final figures.",
            )
            # The stand-in run holds both cohorts and names BLCA-RA libraries BC-TAN_<id>; each cohort
            # keeps its own libraries under the names its original-depth predictions use.
            prefix = _APEX_STAND_IN_PARENT_PREFIX[dataset]
            matrix = matrix.loc[:, [str(sample).endswith(suffix) and str(sample).startswith(prefix) for sample in matrix.columns]]
            keep_from = 0 if dataset == "CRPC-WCDT" else len(prefix)
            matrix.columns = pd.Index([str(sample)[keep_from:-len(suffix)] for sample in matrix.columns])
            if matrix.empty:
                raise ValueError(f"{paths[0]}: no {prefix}*{suffix} library to stand in for {dataset}.")
    elif spec.reader == "epic":
        matrix = load_holdout_predictions_epicseq(str(paths[0]), EPIC_SCORE_COLUMNS, cache_dir)[str(spec.column)]
    else:
        matrix = read_long_matrices(paths[0], [str(spec.column)], "long", cache_dir)[str(spec.column)]
    matrix.columns = pd.Index([canonical_sample_id(str(sample)) for sample in matrix.columns], name="sample")
    if matrix.columns.duplicated().any() or matrix.index.duplicated().any():
        raise ValueError(f"{', '.join(str(path) for path in paths)}: repeated genes or samples.")
    return matrix


def load_proteus_fields(
    path: Path, fields: Sequence[str] = PROTEUS_FIELDS, cache_dir: Optional[Path] = None,
) -> Dict[str, pd.DataFrame]:
    """Named Proteus outputs (genes x canonical samples) from one prediction file."""
    matrices = read_long_matrices(path, list(fields), "long", cache_dir)
    for matrix in matrices.values():
        matrix.columns = pd.Index([canonical_sample_id(str(sample)) for sample in matrix.columns], name="sample")
    return matrices


def tds_fold_prediction_path(fold: int) -> Path:
    """Held-out-fold predictions of one TDS cross-validation fold."""
    return TDS_CV_DIR / f"CV-fold_{fold}" / f"validation-fold_{fold}_predictions_tumor.tsv"


def load_oof_fields(fields: Sequence[str], cache_dir: Optional[Path] = None) -> Dict[str, pd.DataFrame]:
    """Held-out-fold predictions of all TDS samples, one genes x samples matrix per requested column."""
    parts = [read_long_matrices(tds_fold_prediction_path(fold), list(fields), "long", cache_dir) for fold in TDS_FOLDS]
    return {name: pd.concat([part[name] for part in parts], axis=1) for name in fields}


@dataclass
class Benchmark:
    """RNA truth, method scores and sample conditions of one dataset on shared axes."""
    dataset: str
    genes: pd.Index
    samples: pd.DataFrame
    truth: np.ndarray
    scores: Dict[str, np.ndarray] = field(default_factory=dict)
    proteus: Dict[str, np.ndarray] = field(default_factory=dict)
    unavailable: Dict[str, str] = field(default_factory=dict)

    def subset(self, sample_mask: np.ndarray) -> "Benchmark":
        """The benchmark restricted to the samples selected by a boolean mask."""
        return Benchmark(
            dataset=self.dataset, genes=self.genes, samples=self.samples.loc[sample_mask],
            truth=self.truth[:, sample_mask],
            scores={name: matrix[:, sample_mask] for name, matrix in self.scores.items()},
            proteus={name: matrix[:, sample_mask] for name, matrix in self.proteus.items()},
            unavailable=dict(self.unavailable),
        )

    def gene_rows(self, genes: Sequence[str]) -> np.ndarray:
        """Row positions of the listed genes that the benchmark holds, in benchmark order."""
        return np.flatnonzero(self.genes.isin(pd.Index(genes)))


def _truth_for(samples: pd.DataFrame) -> pd.DataFrame:
    """RNA truth (genes x samples): each sample takes the tumor RNA profile of its biological unit."""
    tables: Dict[str, pd.DataFrame] = {}
    for cohort in samples["cohort"].unique():
        if cohort == "PHS":
            parts = [load_truth(name) for name in PDX_TRAINING_COHORTS]
            genes = parts[0].index.union(parts[1].index)
            tables[cohort] = pd.concat([part.reindex(genes) for part in parts], axis=1)
        else:
            tables[cohort] = load_truth(cohort)
    genes = None
    for table in tables.values():
        genes = table.index if genes is None else genes.union(table.index)
    columns = {}
    for sample, row in samples.iterrows():
        table = tables[row["cohort"]]
        if row["unit"] not in table.columns:
            columns[sample] = pd.Series(np.nan, index=genes)
        else:
            columns[sample] = table[row["unit"]].reindex(genes)
    return pd.DataFrame(columns, index=genes)


def load_benchmark(
    dataset: str,
    methods: Sequence[str],
    cache_dir: Optional[Path] = None,
    with_proteus_fields: bool = False,
) -> Benchmark:
    """Assemble one dataset: every available method on the union of their samples and the truth genes.

    A method without an input file, or without a given sample or gene, holds
    NaN there and is listed in ``unavailable`` or in the coverage table; it
    is never filled in.
    """
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset {dataset!r}; expected one of {DATASETS}.")
    matrices: Dict[str, pd.DataFrame] = {}
    unavailable: Dict[str, str] = {}
    for method in methods:
        paths = method_paths(method, dataset)
        if not paths:
            unavailable[method] = "not produced for this dataset"
            continue
        matrix = load_method_matrix(method, dataset, cache_dir)
        if matrix is None:
            unavailable[method] = "pending input: " + ", ".join(str(path.relative_to(PROJECT_ROOT)) for path in paths)
        else:
            matrices[method] = matrix
    if not matrices:
        raise FileNotFoundError(f"No method has predictions for {dataset}: {unavailable}")

    sample_names: List[str] = []
    for matrix in matrices.values():
        sample_names.extend(sample for sample in matrix.columns if sample not in sample_names)
    cohort = dataset if dataset in HELD_OUT_PATIENT_COHORTS else None
    samples = condition_table(sample_names, cohort=cohort)
    truth = _truth_for(samples)
    has_truth = truth.notna().any(axis=0)
    samples = samples.loc[has_truth[samples.index].to_numpy()]
    method_genes = None
    for matrix in matrices.values():
        method_genes = matrix.index if method_genes is None else method_genes.union(matrix.index)
    genes = truth.index.intersection(method_genes)
    genes.name = "gene"

    benchmark = Benchmark(
        dataset=dataset, genes=genes, samples=samples,
        truth=truth.reindex(index=genes, columns=samples.index).to_numpy(dtype=np.float64),
        scores={name: matrix.reindex(index=genes, columns=samples.index).to_numpy(dtype=np.float64) for name, matrix in matrices.items()},
        unavailable=unavailable,
    )
    if with_proteus_fields and "Proteus" in matrices:
        fields = load_proteus_fields(method_path("Proteus", dataset), cache_dir=cache_dir)  # type: ignore[arg-type]
        benchmark.proteus = {
            name: matrix.reindex(index=genes, columns=samples.index).to_numpy(dtype=np.float64) for name, matrix in fields.items()
        }
    return benchmark


def common_finite(truth: np.ndarray, scores: Sequence[np.ndarray]) -> np.ndarray:
    """Observations with finite truth and a finite score from every method in a contrast."""
    finite = np.isfinite(truth)
    for matrix in scores:
        finite &= np.isfinite(matrix)
    return finite


def activity_population(truth: np.ndarray, scores: Dict[str, np.ndarray], view: str) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """Intersect the displayed methods before calibration, never conditioning on AOR."""
    present = {
        name: values for name, values in scores.items()
        if not (view == "SUBSET" and name in BASELINES) and np.isfinite(values).any()
    }
    return present, common_finite(truth, list(present.values()))


def coverage_table(benchmark: Benchmark) -> pd.DataFrame:
    """Observations each method can be scored on, and what is lost when all methods must share them."""
    truth_finite = np.isfinite(benchmark.truth)
    shared = common_finite(benchmark.truth, list(benchmark.scores.values()))
    rows = []
    for method, matrix in benchmark.scores.items():
        finite = np.isfinite(matrix)
        usable = finite & truth_finite
        rows.append({
            "dataset": benchmark.dataset, "method": method,
            "status": "available" if finite.any() else "no prediction for these samples",
            "n_samples": int(finite.any(axis=0).sum()), "n_genes": int(finite.any(axis=1).sum()),
            "n_pairs_with_truth": int(usable.sum()), "n_pairs_truth": int(truth_finite.sum()),
            "n_pairs_shared_by_all_methods": int(shared.sum()),
            "n_pairs_lost_to_sharing": int(usable.sum() - shared.sum()),
        })
    for method, reason in benchmark.unavailable.items():
        rows.append({"dataset": benchmark.dataset, "method": method, "status": reason})
    return pd.DataFrame(rows)


def method_registry_table() -> pd.DataFrame:
    """Input modality, pooling, gene mapping, output scale and version of every registered method."""
    rows = [{
        "method": spec.name, "label": spec.label, "inputs": spec.inputs, "pooling": spec.pooling,
        "gene_mapping": spec.gene_mapping, "output": "log2(CPM+1)" if spec.rna_scale else "method-specific score",
        "orientation": "higher = more expressed", "version": spec.version,
        "absolute_error_and_fixed_threshold": "reported" if spec.rna_scale else "not applicable (rank and ROC only)",
    } for spec in METHODS.values()]
    return pd.DataFrame(rows)


@lru_cache(maxsize=1)
def training_expression_baseline() -> pd.DataFrame:
    """Per-gene mean tumor RNA and activity prevalence over the independent TDS training units.

    Each patient or xenograft line counts once (mixtures share their parent's
    RNA and are left out), and nothing outside the training split is read, so
    these are deployable constant predictors: ``mean`` on the RNA scale and
    ``prevalence`` as a score for activity. The table is read once per run and
    must not be modified by callers.
    """
    units = training_units()
    profiles = []
    for cohort, rows in units.groupby("Cohort", sort=True):
        truth = load_truth(str(cohort))
        absent = [sample for sample in rows["Sample"] if sample not in truth.columns]
        if absent:
            raise ValueError(f"Training units of {cohort} without an RNA label: {absent}")
        profiles.append(truth.loc[:, rows["Sample"].tolist()])
    genes = profiles[0].index
    for profile in profiles[1:]:
        genes = genes.union(profile.index)
    pooled = pd.concat([profile.reindex(genes) for profile in profiles], axis=1)
    values = pooled.to_numpy(dtype=np.float64)
    finite = np.isfinite(values)
    n_units = finite.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(finite, values, 0.0).sum(axis=1) / n_units
        prevalence = (finite & (values >= ACTIVITY_THRESHOLD)).sum(axis=1) / n_units
    scale = pooled.std(axis=1, ddof=1).to_numpy()
    return pd.DataFrame(
        {"mean": mean, "sd": scale, "prevalence": prevalence, "n_units": n_units}, index=pd.Index(genes, name="gene"),
    )



# Methods trained on the TDS split, with the directory of their held-out-fold predictions and the prediction
# column. Their activity cut is calibrated on the TDS development patients; every other method has no
# development predictions and is cut on the evaluation observations themselves.
DEVELOPMENT_PREDICTIONS: Dict[str, Tuple[Path, str]] = {
    "Proteus": (TDS_CV_DIR, "prediction_mean"),
    **{
        method: (PROJECT_ROOT / "results_training" / f"proteus_{experiment}-model", "prediction_mean")
        for method, experiment in (
            ("Proteus_ScalarsOnly", "tds-scalars-only"), ("Proteus_NoSeq", "tds-no-seq"), ("Proteus_SignalsOnly", "tds-signals-only"),
            ("Proteus_SignalsTSS", "tds-signals-tss"), ("Proteus_OnlySeq", "tds-only-seq"), ("Proteus_Point", "tds-point"),
        )
    },
    "XGBoost": (XGBOOST_TRAINING_ROOT / "xgboost_scalars", "prediction"),
    "XGBoost_Full": (XGBOOST_TRAINING_ROOT / "xgboost_full", "prediction"),
}
DEVELOPMENT_SOURCE = "TDS development patients (CRPC-RA, SCLC), held-out-fold predictions"
EVALUATION_SOURCE = "evaluation cohort and gene set"
CUT_COLUMNS = ["method", "calibration_source", "cohort", "gene_set", "threshold", "youden_j", "n_observations", "evaluation_labels_used"]


def development_fold_paths(method: str) -> List[Path]:
    directory, _ = DEVELOPMENT_PREDICTIONS[method]
    return [directory / f"CV-fold_{fold}" / f"validation-fold_{fold}_predictions_tumor.tsv" for fold in TDS_FOLDS]


@lru_cache(maxsize=None)
def development_cuts(cache_dir: Optional[Path] = None) -> pd.DataFrame:
    """One transcriptome-wide activity cut per TDS-trained method, from the development patients alone.

    Each method's cut maximises Youden's J against RNA activity over the
    pooled held-out-fold predictions of the CRPC-RA and SCLC patients of
    the TDS split, on the gene-patient pairs that are finite for the RNA
    and for every method calibrated here, so that the methods are
    calibrated on identical observations. The CRPC-RA patients reserved
    for CRPC-Pluvicto are outside the split and cannot enter. The cuts are
    applied unchanged to every evaluation cohort and gene set. A method
    whose fold predictions are absent is reported and has no cut.
    """
    split = load_tds_split()
    patients = split.loc[split["Cohort"].isin(PATIENT_TRAINING_COHORTS) & ~split["derived"]]
    # Fold files name a patient as in the split or without its cohort prefix.
    patient_of = {name: sample for sample in patients["Sample"] for name in (sample, sample.split("_", 1)[-1])}
    reserved = set(reserved_crpc_ra_patients()) & set(patients["Sample"])
    if reserved:
        raise ValueError(f"Reserved CRPC-RA patients are in the TDS split: {sorted(reserved)}")
    truth: Optional[pd.DataFrame] = None
    predictions: Dict[str, pd.DataFrame] = {}
    for method, (_, column) in DEVELOPMENT_PREDICTIONS.items():
        paths = development_fold_paths(method)
        absent = [path for path in paths if not path.exists()]
        if absent:
            warn_missing_input(f"{method} held-out-fold predictions for its activity cut", absent[0])
            continue
        parts = [read_long_matrices(path, [column, "truth"], "long", cache_dir) for path in paths]
        tables = {name: pd.concat([part[name] for part in parts], axis=1) for name in (column, "truth")}
        kept = [sample for sample in tables[column].columns if sample in patient_of]
        if {patient_of[sample] for sample in kept} != set(patients["Sample"]) or len(kept) != len(patients):
            raise ValueError(f"{method}: held-out-fold predictions do not hold each TDS development patient once.")
        for name, table in tables.items():
            table = table.loc[:, kept]
            table.columns = pd.Index([patient_of[sample] for sample in kept])
            tables[name] = table
        predictions[method] = tables[column]
        truth = tables["truth"] if truth is None else truth
    if truth is None:
        return pd.DataFrame(columns=CUT_COLUMNS)
    genes = truth.index
    for table in predictions.values():
        genes = genes.intersection(table.index)
    samples = list(truth.columns)
    labels = truth.loc[genes, samples].to_numpy(dtype=np.float64)
    scores = {method: table.loc[genes, samples].to_numpy(dtype=np.float64) for method, table in predictions.items()}
    shared = common_finite(labels, list(scores.values()))
    rows = []
    for method, matrix in scores.items():
        cut, youden = youden_cut(labels[shared] >= ACTIVITY_THRESHOLD, matrix[shared])
        rows.append({
            "method": method, "calibration_source": DEVELOPMENT_SOURCE, "cohort": "all", "gene_set": "all", "threshold": cut,
            "youden_j": youden, "n_observations": int(shared.sum()), "evaluation_labels_used": False,
        })
    return pd.DataFrame(rows, columns=CUT_COLUMNS)


def activity_cut(method: str, labels: np.ndarray, scores: np.ndarray, cohort: str, gene_set: str, cache_dir: Optional[Path] = None) -> Optional[Dict[str, object]]:
    """The cut at or above which ``method`` calls a gene active, as a row of the threshold table.

    A TDS-trained method takes its development cut (``development_cuts``),
    whatever the cohort and gene set. A method without development
    predictions (APEX, EPIC-Seq, the neighbour and training-mean
    predictors) takes the cut that maximises Youden's J on ``labels`` and
    ``scores`` themselves, the evaluation observations of one cohort and
    gene set. That uses the evaluation labels and is therefore optimistic
    for those methods; the row says so. None when no cut can be set.
    """
    if method in DEVELOPMENT_PREDICTIONS:
        table = development_cuts(cache_dir)
        row = table.loc[table["method"].eq(method)]
        return None if row.empty or not np.isfinite(row["threshold"].iloc[0]) else row.iloc[0].to_dict()
    labels, scores = np.asarray(labels, dtype=bool).ravel(), np.asarray(scores, dtype=np.float64).ravel()
    finite = np.isfinite(scores)
    cut, youden = youden_cut(labels[finite], scores[finite])
    if not np.isfinite(cut):
        return None
    return {
        "method": method, "calibration_source": EVALUATION_SOURCE, "cohort": cohort, "gene_set": gene_set, "threshold": cut,
        "youden_j": youden, "n_observations": int(finite.sum()), "evaluation_labels_used": True,
    }
