"""Checks on the manuscript inputs themselves: independence, condition grid and the CUP joins.

The split, label and reference files are in the repository. Tests marked
``predictions`` also read generated prediction files (``results_holdout/``,
``results_training/``), which are not: they are skipped where those files
are absent and can be left out with ``pytest -m "not predictions"``.
"""

import numpy as np
import pandas as pd
import pytest

from analysis import cohorts
from analysis.comparators import load_method_matrix, method_path, tds_fold_prediction_path
from analysis.cohorts import PROJECT_ROOT, TDS_FOLDS


def _require_predictions(*paths) -> None:
    absent = [str(path.relative_to(PROJECT_ROOT)) for path in paths if not path.exists()]
    if absent:
        pytest.skip(f"generated predictions not present: {', '.join(absent)}")


@pytest.fixture(scope="module")
def pha_conditions() -> pd.DataFrame:
    return cohorts.condition_table(list(cohorts.load_pha_metrics().index))


@pytest.mark.predictions
def test_no_held_out_unit_entered_tds_training(tmp_path_factory):
    _require_predictions(method_path("XGBoost", "PHS"), *[tds_fold_prediction_path(fold) for fold in TDS_FOLDS])
    phs_samples = list(load_method_matrix("XGBoost", "PHS", tmp_path_factory.mktemp("cache")).columns)
    audit = cohorts.leakage_audit(
        phs_samples, list(cohorts.load_pha_metrics().index), cohorts.read_oof_sample_folds(), cohorts.read_comparator_training_counts(),
    )
    assert audit["status"].eq("pass").all(), audit.loc[audit["status"].ne("pass"), ["check", "violations"]].to_dict("records")
    assert len(phs_samples) == 120 and len({cohorts.phs_parent(cohorts.parse_condition(name).parent) for name in phs_samples}) == 10


def test_tds_split_units():
    split = cohorts.load_tds_split()
    units = cohorts.training_units(split)
    assert split.groupby("Cohort").size().to_dict() == {"CRPC-RA": 34, "HD-L": 10, "PC-PDX": 20, "PHT": 80, "SCLC": 16, "SCLC-PDX": 20}
    # Healthy donors and mixtures carry no tumor RNA of their own: 90 independent tumor-labelled units remain.
    assert len(units) == 90 and not units["unit"].duplicated().any() and "HD-L" not in set(units["Cohort"])
    assert not set(cohorts.reserved_crpc_ra_patients()) & set(split["Sample"])
    assert len(cohorts.reserved_crpc_ra_patients()) == 14


@pytest.mark.parametrize("count, status", [(170, "pass"), (169, "FAIL"), (180, "FAIL")])
def test_xgboost_audit_counts_tumor_samples_including_mixtures_but_not_healthy_donors(count, status):
    audit = cohorts.leakage_audit(comparator_training_counts={"xgboost_scalars": count})
    assert audit.loc[audit["check"].str.startswith("xgboost_scalars"), "status"].item() == status


def test_admixture_grid_is_complete_except_one_infeasible_arm(pha_conditions):
    assert len(pha_conditions) == 744 and pha_conditions["protocol"].eq("PHA").all()
    assert pha_conditions.groupby("cohort")["unit"].nunique().to_dict() == {"BLCA-RA": 8, "CRPC-WCDT": 13}
    assert sorted(pha_conditions["target_tfx"].unique()) == [0.03, 0.05, 0.10] and sorted(pha_conditions["target_depth"].unique()) == [5.0, 10.0, 30.0]
    cells = pha_conditions.groupby(["unit", "target_tfx"]).size()
    full_grid = {(unit, tfx) for unit in pha_conditions["unit"].unique() for tfx in (0.03, 0.05, 0.10)}
    assert full_grid - set(cells.index) == {("BLCA-RA_19-022", 0.10)}
    assert (cells == 12).all()
    # The absent arm is infeasible: the parent's own tumor fraction is below the target.
    assert pha_conditions.loc[pha_conditions["unit"].eq("BLCA-RA_19-022"), "parental_tfx"].iloc[0] < 0.10
    assert pha_conditions["achieved_depth"].notna().all() and pha_conditions["achieved_tfx"].notna().all()


@pytest.mark.predictions
def test_original_depth_patients_have_measured_depth_and_tumor_fraction():
    _require_predictions(method_path("XGBoost", "CRPC-WCDT"), method_path("XGBoost", "BLCA-RA"))
    for cohort, n_patients in (("CRPC-WCDT", 13), ("BLCA-RA", 8)):
        samples = load_method_matrix("XGBoost", cohort).columns
        conditions = cohorts.condition_table(list(samples), cohort=cohort)
        assert len(conditions) == n_patients and conditions["protocol"].eq("original").all()
        assert conditions["achieved_depth"].notna().all() and conditions["parental_tfx"].notna().all()


@pytest.mark.predictions
def test_pluvicto_cycle_one_tumor_fraction_agrees_between_the_depth_table_and_the_labels():
    depth_table = pd.read_csv(PROJECT_ROOT / "reference" / "WGS_depth.tsv", sep="\t")
    depth_table = depth_table.loc[depth_table["cohort"].eq("CRPC-Pluvicto")].set_index("sample")
    labels = pd.read_csv(PROJECT_ROOT / "labels" / "Pluvicto-Combined_TFX_Subtype.tsv", sep="\t").set_index("sample")
    assert len(depth_table) == 120 and depth_table.index.isin(labels.index).all()
    assert np.array_equal(depth_table["tfx"].to_numpy(), labels.loc[depth_table.index, "tfx"].to_numpy())
    assert depth_table.loc[["FH0822_E_C1", "FH0826_E_C1"], "tfx"].tolist() == [0.8104, 0.3878]


def test_cup_populations_come_from_the_keys(tmp_path):
    from analysis import cup_analysis

    _require_predictions(method_path("Proteus", "CUP"))
    prediction, aor, truth, patients, markers = cup_analysis._load_inputs(tmp_path)
    audit = pd.read_csv(tmp_path / "patient_join_audit.tsv", sep="\t", index_col=0)
    counts = pd.read_csv(tmp_path / "population_counts.tsv", sep="\t").iloc[0]
    assert counts["in_reference"] == len(audit) and counts["predicted"] == prediction.shape[1] == len(patients)
    # Every RNA-evaluable patient has a confirmed mapping, a prediction and an RNA column, and no other patient is used.
    evaluable = audit.index[audit["rna_evaluable"]]
    assert list(truth.columns) == [sample for sample in prediction.columns if sample in set(evaluable)]
    assert audit.loc[evaluable, ["predicted", "clinically_linked"]].all().all() and audit.loc[evaluable, "rna_column"].notna().all()
    assert counts["rna_evaluable"] == 8, audit.loc[~audit["rna_evaluable"], "audit_note"].to_dict()
    assert "202405_ctwgs_PRJ210842_tumor" in evaluable
    not_predicted = audit.index[~audit["predicted"]]
    assert audit.loc[not_predicted, "audit_note"].str.contains("no Proteus prediction").all()
    assert set(markers["cfdna_sample_id"]) <= set(prediction.columns)
    assert np.isfinite(aor.to_numpy()).any()


@pytest.mark.predictions
def test_reserved_crpc_ra_predictions_extend_validation_without_replacing_oof():
    from analysis.analysis_utils import load_truth
    from analysis.crpc_ra import include_reserved_crpc_ra

    _require_predictions(PROJECT_ROOT / "results_holdout/BioDVN/CRPC-RA/predictions_tumor.tsv")
    truth = load_truth("CRPC-RA")
    split = cohorts.load_tds_split()
    development = split.loc[split["Cohort"].eq("CRPC-RA"), "Sample"]
    sentinel = pd.DataFrame(-1.0, index=["AR"], columns=development)
    combined, held_out = include_reserved_crpc_ra({"pred_wide": sentinel}, truth.columns, 0.05)
    means = combined["pred_wide"]
    assert len(held_out) == 8 and set(held_out) <= set(cohorts.reserved_crpc_ra_patients())
    assert means.columns.is_unique and len(means.columns) == 42
    assert means.loc["AR", development].eq(-1).all()
    assert means.loc["AR", held_out].ge(0).all()
    with pytest.raises(ValueError, match="Reserved CRPC-RA patients"):
        include_reserved_crpc_ra(combined, truth.columns, 0.05)


@pytest.mark.predictions
def test_pluvicto_pairs_keep_specimen_specific_values():
    from analysis.crpc_ra import pluvicto_pair_table

    _require_predictions(*[PROJECT_ROOT / "results_holdout" / "BioDVN" / cohort / "predictions_tumor.tsv" for cohort in ("CRPC-RA", "CRPC-Pluvicto")])
    pairs = pluvicto_pair_table()
    assert len(pairs) == 14 and not pairs["in_tds_training"].any()
    paired = pairs.loc[pairs["paired"]]
    # Eight complete pairs (16 cfDNA libraries) enter the paired model, whether or not a patient has end-stage tumor RNA.
    assert len(paired) == 8 and paired["c1_sample"].is_unique and paired["end_stage_sample"].is_unique
    assert paired[["end_stage_tfx", "c1_tfx", "end_stage_depth", "c1_depth"]].notna().all().all()
    # Tumor fraction is joined on the exact library name.
    assert pairs.set_index("c1_sample").at["FH0822_E_C1", "c1_tfx"] == 0.8104
    # Cycle 1 and end-stage libraries are different specimens with their own measurements.
    assert not np.allclose(paired["end_stage_tfx"], paired["c1_tfx"])
    assert (pairs.loc[~pairs["paired"], "status"].str.startswith("not paired")).all()
