"""Cohort routing, biological units and experimental conditions for the manuscript analysis.

Every evaluation in the paper depends on three facts about a cfDNA sample:
which checkpoint may score it (a held-out fold of the TDS cross-validation or
the frozen full TDS model), which biological unit it descends from (a patient
or a xenograft line; mixtures and repeat visits are never units), and which
depth / tumor-fraction condition it represents. They are defined here once so
that every panel resamples, filters and reports the same populations.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

__all__ = [
    "PROJECT_ROOT", "TDS_SPLIT_PATH", "TDS_CV_DIR", "TDS_FOLDS", "XGBOOST_TRAINING_ROOT", "XGBOOST_CONFIGS", "PHA_METRICS_PATH",
    "CRPC_RA_PLUVICTO_KEY_PATH", "WGS_DEPTH_PATH", "load_wgs_depth", "PATIENT_BENCHMARK_COHORTS", "HELD_OUT_PATIENT_COHORTS", "PDX_TRAINING_COHORTS", "PATIENT_TRAINING_COHORTS", "TUMOR_TRAINING_COHORTS", "ELIGIBILITY",
    "Condition", "Eligibility", "parse_condition", "canonical_sample_id", "patient_unit",
    "phs_parent", "load_tds_split", "training_units", "load_pha_metrics", "condition_table",
    "load_crpc_ra_pluvicto_key", "reserved_crpc_ra_patients", "routing_table",
    "eligible_by_tfx", "leakage_audit", "read_oof_sample_folds", "read_comparator_training_counts",
]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TDS_SPLIT_PATH = PROJECT_ROOT / "data" / "TDS_sample-splits.tsv"
TDS_CV_DIR = PROJECT_ROOT / "results_training" / "proteus_tds-model"
TDS_FOLDS = (1, 2, 3, 4, 5)
# Where the retrained XGBoost comparators keep their study, fold predictions and model.
XGBOOST_TRAINING_ROOT = PROJECT_ROOT / "results_training" / "tuning_runs"
XGBOOST_CONFIGS = {name: XGBOOST_TRAINING_ROOT / name / "model_config.json" for name in ("xgboost_scalars", "xgboost_full")}
PHA_METRICS_PATH = PROJECT_ROOT / "reference" / "PHA_admixture_metrics.tsv"
CRPC_RA_PLUVICTO_KEY_PATH = PROJECT_ROOT / "reference" / "CRPC-RA-Pluvicto_key.tsv"
# Sequenced depth of every library, exported from data/CohortSummaries.xlsx (the source of Supplementary Table 1).
WGS_DEPTH_PATH = PROJECT_ROOT / "reference" / "WGS_depth.tsv"

PATIENT_BENCHMARK_COHORTS = ("CRPC-WCDT", "BLCA-RA")
# Every patient cohort with tumor RNA that no TDS model trained on; the comparator methods were run on the first two only.
HELD_OUT_PATIENT_COHORTS = (*PATIENT_BENCHMARK_COHORTS, "CUP")
PDX_TRAINING_COHORTS = ("PC-PDX", "SCLC-PDX")
PATIENT_TRAINING_COHORTS = ("CRPC-RA", "SCLC")
# TDS cohorts whose samples carry their own tumor RNA label.
TUMOR_TRAINING_COHORTS = (*PATIENT_TRAINING_COHORTS, *PDX_TRAINING_COHORTS)
# The PHS sample names carry a typo of one xenograft line.
_PHS_PDX_NAME_FIXES = {"DIVE_CDX172": "DIVE_CDX17"}

_TFX = r"(?P<tfx>\d*\.?\d+)"
_PHS_RE = re.compile(rf"^PHS_(?P<parent>.+)-(?P<donor>KP\d+)_(?P<depth>\d+)x_TF{_TFX}(?:_merge)?$")
_PHA_RE = re.compile(rf"^(?P<parent>.+)_(?P<donor>KP\d+)_TF{_TFX}_(?P<depth>\d+)x$")
_NATIVE_RE = re.compile(r"^(?P<parent>.+)_native_(?P<depth>\d+)x$")
_PHT_RE = re.compile(r"^PHT-Fold-(?P<fold>\d+)_(?P<parent>.+)-(?P<donor>BP[^_]+)(?:_.*)?$")


@dataclass(frozen=True)
class Condition:
    """Experimental condition encoded in a sample name."""
    protocol: str
    parent: str
    donor: Optional[str] = None
    target_tfx: Optional[float] = None
    target_depth: Optional[float] = None


@dataclass(frozen=True)
class Eligibility:
    """Tumor-fraction eligibility of one protocol or cohort; ``inclusive`` selects >= over >."""
    minimum_tfx: Optional[float]
    inclusive: bool
    basis: str


# A single global cut-off would erase the 3% admixture arm and would replace
# the trial's own screening rule, so each population states its own.
ELIGIBILITY: Dict[str, Eligibility] = {
    "original": Eligibility(0.05, True, "measured tumor fraction >= 5% (submitted analysis default)"),
    "native_downsampled": Eligibility(0.05, True, "parental measured tumor fraction >= 5%; depth is the only change"),
    "PHA": Eligibility(None, True, "target tumor fraction defines the arm (3%, 5%, 10%); no exclusion"),
    "PHS": Eligibility(None, True, "target tumor fraction defines the arm (1% to 50%); no exclusion"),
    "CUP": Eligibility(None, True, "all predicted samples with a confirmed patient mapping"),
    "CRPC-Pluvicto": Eligibility(None, True, "every cycle 1 sample; the cohort is exempt from the tumor-fraction minimum"),
}


def canonical_sample_id(sample: str) -> str:
    """Sample name shared by every method (APEX omits the ``_merge`` suffix of PHS libraries)."""
    return sample[:-len("_merge")] if sample.endswith("_merge") else sample


def parse_condition(sample: str) -> Condition:
    """Protocol, parent, donor and target depth / tumor fraction written in ``sample``."""
    for protocol, pattern in (("PHS", _PHS_RE), ("PHT", _PHT_RE), ("PHA", _PHA_RE), ("native_downsampled", _NATIVE_RE)):
        match = pattern.match(sample)
        if match is None:
            continue
        fields = match.groupdict()
        return Condition(
            protocol=protocol,
            parent=fields["parent"],
            donor=fields.get("donor"),
            target_tfx=float(fields["tfx"]) if "tfx" in fields else None,
            target_depth=float(fields["depth"]) if "depth" in fields else None,
        )
    return Condition(protocol="original", parent=sample)


def patient_unit(parent: str, cohort: Optional[str] = None) -> Tuple[str, str]:
    """(cohort, RNA label column) of a held-out patient written in any naming style.

    CUP tumor RNA is labelled by the patient's cfDNA sample, so a CUP sample is its own unit.
    """
    if cohort == "CUP":
        return cohort, parent
    if parent.startswith("DTB-"):
        return "CRPC-WCDT", parent
    for prefix in ("BC-TAN_", "BLCA-RA_"):
        if parent.startswith(prefix):
            return "BLCA-RA", f"BLCA-RA_{parent[len(prefix):]}"
    if cohort == "BLCA-RA":
        return cohort, f"BLCA-RA_{parent}"
    raise ValueError(f"Cannot assign {parent!r} to a benchmark patient cohort; pass its cohort explicitly.")


def phs_parent(parent: str) -> str:
    """Xenograft line of a PHS mixture, as named in the PDX RNA labels."""
    return _PHS_PDX_NAME_FIXES.get(parent, parent)


def load_tds_split(path: Path = TDS_SPLIT_PATH) -> pd.DataFrame:
    """TDS split with the biological unit and healthy donor behind every training sample.

    A PDX and its PHT mixtures share one unit, the xenograft line: the mixtures
    carry the same tumor RNA label and are not independent observations.
    """
    split = pd.read_csv(path, sep="\t", dtype={"Cohort": str, "Sample": str})
    missing = {"Cohort", "Sample", "Fold"}.difference(split.columns)
    if missing:
        raise ValueError(f"{path} is missing columns {sorted(missing)}.")
    if split["Sample"].duplicated().any():
        raise ValueError(f"{path} lists samples more than once: {split.loc[split['Sample'].duplicated(), 'Sample'].tolist()}")
    conditions = [parse_condition(sample) for sample in split["Sample"]]
    split["derived"] = [condition.protocol == "PHT" for condition in conditions]
    split["unit"] = [
        condition.parent if condition.protocol == "PHT" else sample
        for sample, condition in zip(split["Sample"], conditions)
    ]
    split["donor"] = [condition.donor for condition in conditions]
    return split


def training_units(split: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """One row per independent TDS training unit with its own tumor RNA.

    Mixtures repeat their parent's RNA and healthy donors have no tumor RNA
    (their label is the background), so neither enters a tumor-expression
    reference.
    """
    split = load_tds_split() if split is None else split
    eligible = ~split["derived"] & split["Cohort"].isin(TUMOR_TRAINING_COHORTS)
    return split.loc[eligible, ["Cohort", "Sample", "Fold", "unit"]].reset_index(drop=True)


def load_pha_metrics(path: Path = PHA_METRICS_PATH) -> pd.DataFrame:
    """Achieved depth and tumor fraction of every patient-healthy admixture, indexed by sample."""
    metrics = pd.read_csv(path, sep="\t")
    required = {"admixture", "tumor", "donor", "target_tf", "calculated_tf", "ichorcna_tf", "tumor_tfx", "target_depth", "MEAN_COVERAGE"}
    missing = required.difference(metrics.columns)
    if missing:
        raise ValueError(f"{path} is missing columns {sorted(missing)}.")
    if metrics["admixture"].duplicated().any():
        raise ValueError(f"{path} lists admixtures more than once.")
    return metrics.set_index("admixture")


def load_wgs_depth(path: Path = WGS_DEPTH_PATH) -> pd.Series:
    """Mean sequenced depth indexed by (cohort, library name as written in Supplementary Table 1)."""
    table = pd.read_csv(path, sep="\t", dtype={"cohort": str, "sample": str})
    missing = {"cohort", "sample", "depth_wgs"}.difference(table.columns)
    if missing:
        raise ValueError(f"{path} is missing columns {sorted(missing)}.")
    if table.duplicated(["cohort", "sample"]).any():
        raise ValueError(f"{path} lists a library more than once.")
    return pd.to_numeric(table.set_index(["cohort", "sample"])["depth_wgs"], errors="coerce")


def _tfx_labels(cohort: str) -> pd.Series:
    table = pd.read_csv(PROJECT_ROOT / "labels" / f"{cohort}_TFX_Subtype.tsv", sep="\t")
    return pd.to_numeric(table.set_index("sample")["tfx"], errors="coerce")


def _pdx_cohort_by_line() -> Dict[str, str]:
    cohort_by_line: Dict[str, str] = {}
    for cohort in PDX_TRAINING_COHORTS:
        header = pd.read_csv(PROJECT_ROOT / "labels" / f"{cohort}_Log2CPMplus1.tsv", sep="\t", index_col=0, nrows=0)
        cohort_by_line.update({str(line): cohort for line in header.columns})
    return cohort_by_line


def condition_table(samples: Sequence[str], cohort: Optional[str] = None) -> pd.DataFrame:
    """One row per benchmark sample: protocol, cohort, biological unit, donor, target and achieved condition.

    Covers CRPC-WCDT and BLCA-RA patients, their downsampled and admixed
    descendants, and the PHS mixtures. ``unit`` is the RNA label column of the parent (patient or xenograft
    line) and is the cluster resampled by every bootstrap. Target values come
    from the sample name; achieved values are measurements and stay missing
    where no measurement is registered. ``cohort`` names the cohort of
    original-depth samples whose bare identifiers do not encode it.
    """
    pha_metrics = load_pha_metrics()
    depth = load_wgs_depth()
    patient_tfx = {name: _tfx_labels(name) for name in HELD_OUT_PATIENT_COHORTS}
    pdx_cohort = _pdx_cohort_by_line()
    rows: List[Dict[str, object]] = []
    for sample in samples:
        condition = parse_condition(sample)
        row: Dict[str, object] = {
            "sample": canonical_sample_id(sample), "protocol": condition.protocol, "donor": condition.donor,
            "target_tfx": condition.target_tfx, "target_depth": condition.target_depth,
            "achieved_tfx": np.nan, "achieved_tfx_ichorcna": np.nan, "achieved_depth": np.nan, "parental_tfx": np.nan,
        }
        if condition.protocol == "PHS":
            unit = phs_parent(condition.parent)
            if unit not in pdx_cohort:
                raise ValueError(f"PHS sample {sample}: xenograft line {unit!r} has no RNA label.")
            row.update(
                cohort="PHS", unit=unit, stratum=pdx_cohort[unit], parental_tfx=1.0,
                achieved_depth=depth.get(("PHS", f"{canonical_sample_id(sample)}_merge"), np.nan),
            )
        elif condition.protocol == "PHT":
            raise ValueError(f"{sample} is a training mixture; it has no evaluation condition.")
        else:
            unit_cohort, unit = patient_unit(condition.parent, cohort)
            tfx_by_sample = patient_tfx[unit_cohort]
            # TFx labels carry the cohort prefix for BLCA-RA and bare identifiers for CRPC-WCDT.
            parental = tfx_by_sample.get(unit, np.nan)
            row.update(cohort=unit_cohort, unit=unit, stratum=unit_cohort, parental_tfx=parental)
            if condition.protocol == "PHA":
                if sample not in pha_metrics.index:
                    raise ValueError(f"Admixture {sample} is absent from {PHA_METRICS_PATH.name}.")
                measured = pha_metrics.loc[sample]
                row.update(
                    achieved_tfx=float(measured["calculated_tf"]), achieved_tfx_ichorcna=float(measured["ichorcna_tf"]),
                    achieved_depth=float(measured["MEAN_COVERAGE"]), parental_tfx=float(measured["tumor_tfx"]),
                )
            else:
                row["achieved_tfx"] = parental
                if condition.protocol == "original":
                    # Supplementary Table 1 names BLCA-RA libraries BC-TAN_<id> and the other libraries as in the labels.
                    library = f"BC-TAN_{unit[len('BLCA-RA_'):]}" if unit_cohort == "BLCA-RA" else unit
                    row["achieved_depth"] = depth.get((unit_cohort, library), np.nan)
        rows.append(row)
    table = pd.DataFrame(rows)
    if table["sample"].duplicated().any():
        raise ValueError("Samples repeat after removing the _merge suffix.")
    return table.set_index("sample")


def eligible_by_tfx(tfx: pd.Series, rule: Eligibility) -> pd.Series:
    """Boolean eligibility of each sample under ``rule``; a missing tumor fraction is ineligible when a cut-off applies."""
    if rule.minimum_tfx is None:
        return pd.Series(True, index=tfx.index)
    values = pd.to_numeric(tfx, errors="coerce")
    return (values >= rule.minimum_tfx) if rule.inclusive else (values > rule.minimum_tfx)


def load_crpc_ra_pluvicto_key(path: Path = CRPC_RA_PLUVICTO_KEY_PATH) -> pd.DataFrame:
    """Patients with both a rapid-autopsy (CRPC-RA) and a 177Lu-PSMA-617 trial (CRPC-Pluvicto) record."""
    key = pd.read_csv(path, sep="\t", dtype=str).fillna("")
    missing = {"TAN_ID", "Pluvicto_ID", "cfDNA_WGS_TAN", "RNA-Seq_TAN"}.difference(key.columns)
    if missing:
        raise ValueError(f"{path} is missing columns {sorted(missing)}.")
    key = key.apply(lambda column: column.str.strip())
    for column in ("TAN_ID", "Pluvicto_ID"):
        if key[column].eq("").any() or key[column].duplicated().any():
            raise ValueError(f"{path}: {column} must be present and unique for every overlap patient.")
    key["has_end_stage_cfdna"] = key["cfDNA_WGS_TAN"].str.upper().eq("TRUE")
    key["has_end_stage_rna"] = key["RNA-Seq_TAN"].str.upper().eq("TRUE")
    return key


def reserved_crpc_ra_patients() -> List[str]:
    """CRPC-RA patients held out of TDS development because they also appear in CRPC-Pluvicto."""
    return [f"CRPC-RA_{tan_id}" for tan_id in load_crpc_ra_pluvicto_key()["TAN_ID"]]


def routing_table() -> pd.DataFrame:
    """Which predictions evaluate each cohort, and the unit that is resampled."""
    out_of_fold = "TDS cross-validation: predictions of the fold that held the unit out"
    frozen = "frozen full TDS model (manuscript_model)"
    rows = [
        ("CRPC-RA (development)", out_of_fold, "patient", "evaluation of held-out folds"),
        ("CRPC-RA (Pluvicto overlap, reserved)", frozen, "patient", "external: every record of these patients was excluded from development"),
        ("SCLC", out_of_fold, "patient", "evaluation of held-out folds"),
        ("PC-PDX, SCLC-PDX (development)", out_of_fold, "xenograft line", "a line and its PHT mixtures share a fold"),
        ("PHS", frozen, "xenograft line", "ten lines and ten healthy donors absent from training"),
        ("CRPC-WCDT, BLCA-RA", frozen, "patient", "external cohorts"),
        ("PHA, native downsampled", frozen, "patient", "descendants of the CRPC-WCDT and BLCA-RA patients"),
        ("CUP", frozen, "patient", "external cohort"),
        ("CRPC-UW, CRPC-Pluvicto", frozen, "patient", "external cohorts without tumor RNA"),
        ("TDS training set (interpretation)", frozen, "none", "descriptive: the model has seen these samples"),
    ]
    return pd.DataFrame(rows, columns=["population", "predictions", "resampled_unit", "note"])


def _audit_row(check: str, checked: Sequence[str], violations: Sequence[str], note: str = "") -> Dict[str, object]:
    return {
        "check": check, "n_checked": len(checked), "n_violations": len(violations),
        "status": "pass" if not violations else "FAIL", "violations": ";".join(sorted(violations)), "note": note,
    }


def leakage_audit(
    phs_samples: Sequence[str] = (),
    pha_samples: Sequence[str] = (),
    oof_sample_folds: Optional[pd.Series] = None,
    comparator_training_counts: Optional[Dict[str, int]] = None,
) -> pd.DataFrame:
    """Independence checks between TDS training and every held-out population.

    ``oof_sample_folds`` maps each sample found in a fold's validation
    predictions to that fold; ``comparator_training_counts`` gives the number
    of training samples recorded by each retrained comparator.
    """
    split = load_tds_split()
    units = training_units(split)
    training_samples = set(split["Sample"])
    training_lines = set(split.loc[split["Cohort"].isin(PDX_TRAINING_COHORTS), "Sample"]) | set(split.loc[split["derived"], "unit"])
    training_donors = set(split["donor"].dropna())
    rows: List[Dict[str, object]] = []

    mixtures = split.loc[split["derived"]]
    line_fold = split.loc[~split["derived"]].set_index("Sample")["Fold"]
    orphan = mixtures.loc[~mixtures["unit"].isin(line_fold.index), "Sample"].tolist()
    crossed = mixtures.loc[mixtures["unit"].isin(line_fold.index) & (mixtures["unit"].map(line_fold) != mixtures["Fold"]), "Sample"].tolist()
    rows.append(_audit_row("PHT mixture shares the fold of its xenograft parent", mixtures["Sample"].tolist(), orphan + crossed))
    donor_folds = mixtures.groupby("donor")["Fold"].nunique()
    rows.append(_audit_row("each PHT healthy donor is confined to one fold", donor_folds.index.tolist(), donor_folds.index[donor_folds > 1].tolist()))

    phs = [parse_condition(sample) for sample in phs_samples]
    phs_lines = sorted({phs_parent(condition.parent) for condition in phs})
    phs_donors = sorted({str(condition.donor) for condition in phs})
    rows.append(_audit_row("PHS xenograft lines are absent from training", phs_lines, [line for line in phs_lines if line in training_lines]))
    rows.append(_audit_row("PHS healthy donors are absent from training", phs_donors, [donor for donor in phs_donors if donor in training_donors]))

    pha = [parse_condition(sample) for sample in pha_samples]
    pha_units = sorted({patient_unit(condition.parent)[1] for condition in pha})
    pha_donors = sorted({str(condition.donor) for condition in pha})
    rows.append(_audit_row("PHA patients are absent from training", pha_units, [unit for unit in pha_units if unit in training_samples]))
    rows.append(_audit_row("PHA healthy donors are absent from training", pha_donors, [donor for donor in pha_donors if donor in training_donors]))
    shared = sorted(set(pha_donors) & set(phs_donors))
    rows.append(_audit_row(
        "PHA healthy donors reused by PHS (dependence between benchmarks, not leakage)", pha_donors, [],
        note=f"{len(shared)} shared donors: {';'.join(shared)}" if shared else "none shared",
    ))

    reserved = reserved_crpc_ra_patients()
    rows.append(_audit_row("reserved CRPC-RA / Pluvicto overlap patients are absent from training", reserved, [name for name in reserved if name in training_samples]))

    if oof_sample_folds is not None:
        expected = split.set_index("Sample")["Fold"]
        observed = oof_sample_folds
        wrong = [str(sample) for sample, fold in observed.items() if sample not in expected.index or int(expected[sample]) != int(fold)]
        absent = [sample for sample in expected.index if sample not in observed.index]
        rows.append(_audit_row("validation predictions come from the fold that held the sample out", list(expected.index), wrong + absent))
    # XGBoost fits tumor-labelled rows: PHT repeats a parent's label, while HD-L supplies only background.
    expected_count = len(units) + len(mixtures)
    for comparator, count in (comparator_training_counts or {}).items():
        rows.append(_audit_row(
            f"{comparator} training count matches tumor-labelled TDS samples", [comparator],
            [] if count == expected_count else [f"{comparator}: {count} != {expected_count}"],
            note=f"{count} samples recorded; expected {len(units)} independent tumor units + {len(mixtures)} PHT mixtures",
        ))
    return pd.DataFrame(rows)


def read_oof_sample_folds(cv_dir: Path = TDS_CV_DIR) -> pd.Series:
    """Fold whose validation predictions contain each TDS sample."""
    folds: Dict[str, int] = {}
    for fold in TDS_FOLDS:
        path = cv_dir / f"CV-fold_{fold}" / f"validation-fold_{fold}_predictions_tumor.tsv"
        for sample in pd.read_csv(path, sep="\t", usecols=["sample"], dtype=str)["sample"].unique():
            if sample in folds:
                raise ValueError(f"{sample} appears in the validation predictions of folds {folds[sample]} and {fold}.")
            folds[sample] = fold
    return pd.Series(folds, name="fold")


def read_comparator_training_counts() -> Dict[str, int]:
    """Training-sample counts recorded by the retrained XGBoost comparators that exist on disk."""
    counts: Dict[str, int] = {}
    for name, config_path in XGBOOST_CONFIGS.items():
        if config_path.exists():
            counts[name] = int(json.loads(config_path.read_text())["n_samples"])
    return counts
