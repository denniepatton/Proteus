"""Groups, cohorts, model views and prediction inputs of the manuscript analysis.

Benchmark methods and their prediction files are registered in
``analysis/comparators.py``; this module names the views drawn from them.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

from analysis.cohorts import PATIENT_BENCHMARK_COHORTS as _PATIENT_BENCHMARK_COHORTS

__all__ = [
    "SECTION_OUTPUT_DIRS", "BENCHMARK_COMPLETE_MODELS", "BENCHMARK_SUBSET_MODELS", "SAMPLE_INVARIANT_MODELS", "PATIENT_BENCHMARK_COHORTS",
    "VALIDATION_PATIENT_HOLDOUT_COHORTS", "VALIDATION_PATIENT_CV_COHORTS", "VALIDATION_PDX_COHORTS",
    "VALIDATION_PATIENT_HOLDOUT_PATHS", "VALIDATION_CUP_PATH", "TDS_CV_FOLD_TUMOR_PREDICTION_PATHS", "VALIDATION_PDX_HOLDOUT_PATHS",
    "DISCOVERY_COHORTS", "DISCOVERY_PROTEUS_PATHS", "benchmark_model_views",
]

SECTION_OUTPUT_DIRS: Dict[str, str] = {
    "Audit": "Audit",
    "Examples": "Examples",
    "Benchmarking_Synthetic": "Benchmarking_Synthetic",
    "Benchmarking_Patient": "Benchmarking_Patient",
    "Uncertainty": "Uncertainty",
    "Validation_PDX": "Validation_PDX",
    "Validation_Patient": "Validation_Patient",
    "Discovery_Patient": "Discovery_Patient",
}


# Panel order of the benchmark models, used wherever models are drawn or listed side by side.
# COMPLETE draws every registered method, the three EPIC-Seq scores and the training-mean
# baseline; SUBSET is the shortlist of the main comparisons. A model without predictions for
# a dataset is reported as a missing input and left out.
BENCHMARK_COMPLETE_MODELS: List[str] = [
    "Proteus",
    "Proteus_ScalarsOnly",
    "Proteus_NoSeq",
    "Proteus_SignalsOnly",
    "Proteus_SignalsTSS",
    "Proteus_OnlySeq",
    "Proteus_Point",
    "XGBoost_Full",
    "XGBoost",
    "APEX",
    "EPIC_GEP",
    "EPIC_PFE",
    "EPIC_NDR",
    "kNN_cfDNA",
    "TrainingMean",
]


BENCHMARK_SUBSET_MODELS: List[str] = [
    "Proteus",
    "XGBoost",
    "APEX",
    "EPIC_GEP",
    "TrainingMean",
]

# Models whose prediction for a gene is the same in every sample (sequence alone, the training
# mean): a correlation across samples within a gene is undefined for them, so they are left
# out of the per-gene correlation distributions.
SAMPLE_INVARIANT_MODELS: Tuple[str, ...] = ("Proteus_OnlySeq", "TrainingMean")


PATIENT_BENCHMARK_COHORTS: List[str] = list(_PATIENT_BENCHMARK_COHORTS)


VALIDATION_PATIENT_HOLDOUT_COHORTS: List[str] = ["CRPC-WCDT", "BLCA-RA"]
VALIDATION_PATIENT_CV_COHORTS: List[str] = ["CRPC-RA", "SCLC"]
VALIDATION_PDX_COHORTS: List[str] = ["PC-PDX", "SCLC-PDX"]


VALIDATION_PATIENT_HOLDOUT_PATHS: Dict[str, str] = {
    "CRPC-WCDT": "results_holdout/BioDVN/CRPC-WCDT/predictions_tumor.tsv",
    "BLCA-RA": "results_holdout/BioDVN/BLCA-RA/predictions_tumor.tsv",
}
# CUP patients with matched tumor RNA join the cross-cohort panels as held-out samples;
# every other CUP analysis is in Validation_Patient/CUP.
VALIDATION_CUP_PATH: str = "results_holdout/BioDVN/CUP/predictions_tumor.tsv"


# Canonical pooled TDS OOF predictions used by patient validation,
# PDX validation and the uncertainty diagnostics. These are the exact fold files.
TDS_CV_FOLD_TUMOR_PREDICTION_PATHS: Dict[int, str] = {
    1: "results_training/proteus_tds-model/CV-fold_1/validation-fold_1_predictions_tumor.tsv",
    2: "results_training/proteus_tds-model/CV-fold_2/validation-fold_2_predictions_tumor.tsv",
    3: "results_training/proteus_tds-model/CV-fold_3/validation-fold_3_predictions_tumor.tsv",
    4: "results_training/proteus_tds-model/CV-fold_4/validation-fold_4_predictions_tumor.tsv",
    5: "results_training/proteus_tds-model/CV-fold_5/validation-fold_5_predictions_tumor.tsv",
}


VALIDATION_PDX_HOLDOUT_PATHS: Dict[str, str] = {
    "PC-PDX": "results_holdout/BioDVN/PC-PDX/predictions_tumor.tsv",
    "SCLC-PDX": "results_holdout/BioDVN/SCLC-PDX/predictions_tumor.tsv",
}


# CRPC-Pluvicto reads its tumor fractions from the combined all-cycle table
# (labels/Pluvicto-Combined_TFX_Subtype.tsv); only cycle 1 samples are analysed.
DISCOVERY_COHORTS: List[Tuple[str, str | None]] = [
    ("CRPC-Pluvicto", "Pluvicto-Combined"),
    ("CRPC-UW", "CRPC-UW"),
]


DISCOVERY_PROTEUS_PATHS: Dict[str, str] = {
    "CRPC-Pluvicto": "results_holdout/BioDVN/CRPC-Pluvicto/predictions_tumor.tsv",
    "CRPC-UW": "results_holdout/BioDVN/CRPC-UW/predictions_tumor.tsv",
}


def benchmark_model_views() -> Dict[str, List[str]]:
    return {
        "COMPLETE": BENCHMARK_COMPLETE_MODELS,
        "SUBSET": BENCHMARK_SUBSET_MODELS,
    }