"""Analysis plumbing on synthetic inputs: conditions, scoring, panels, caches and resume."""

import json

import numpy as np
import pandas as pd
import pytest

from analysis import analysis_utils, benchmark_estimates as bench, cohorts, common, comparators, estimands as est
from analysis.common import RunSettings, run_section, split_statistic


def test_sample_names_encode_protocol_parent_donor_and_targets():
    pha = cohorts.parse_condition("BC-TAN_15-109_KP63704_TF0.03_10x")
    assert (pha.protocol, pha.parent, pha.donor, pha.target_tfx, pha.target_depth) == ("PHA", "BC-TAN_15-109", "KP63704", 0.03, 10.0)
    native = cohorts.parse_condition("DTB-097-PRO_native_30x")
    assert (native.protocol, native.parent, native.target_tfx, native.target_depth) == ("native_downsampled", "DTB-097-PRO", None, 30.0)
    phs = cohorts.parse_condition("PHS_DIVE_CDX172-KP63706_10x_TF0.01_merge")
    assert (phs.protocol, phs.parent, phs.donor, phs.target_tfx, phs.target_depth) == ("PHS", "DIVE_CDX172", "KP63706", 0.01, 10.0)
    assert cohorts.phs_parent(phs.parent) == "DIVE_CDX17"
    assert cohorts.parse_condition("PHS_LuCaP_176CR-KP65194_5x_TF0.30").target_tfx == 0.30
    pht = cohorts.parse_condition("PHT-Fold-1_LuCaP_145-1-BP1124705_S85")
    assert (pht.protocol, pht.parent, pht.donor) == ("PHT", "LuCaP_145-1", "BP1124705")
    assert cohorts.parse_condition("DTB-097-PRO").protocol == "original"
    assert cohorts.canonical_sample_id("PHS_H526-KP63705_5x_TF0.50_merge") == "PHS_H526-KP63705_5x_TF0.50"
    assert cohorts.patient_unit("BC-TAN_15-109") == ("BLCA-RA", "BLCA-RA_15-109")
    assert cohorts.patient_unit("15-109", "BLCA-RA") == ("BLCA-RA", "BLCA-RA_15-109")
    assert cohorts.patient_unit("DTB-097-PRO") == ("CRPC-WCDT", "DTB-097-PRO")
    with pytest.raises(ValueError):
        cohorts.patient_unit("15-109")


def test_protocol_specific_eligibility_keeps_the_three_percent_arm():
    tfx = pd.Series({"a": 0.03, "b": 0.05, "c": 0.031, "d": np.nan})
    assert cohorts.eligible_by_tfx(tfx, cohorts.ELIGIBILITY["PHA"]).all()
    assert cohorts.eligible_by_tfx(tfx, cohorts.ELIGIBILITY["original"]).tolist() == [False, True, False, False]
    # Every cycle 1 sample of the trial is analysed, including one without a measured tumor fraction.
    assert cohorts.eligible_by_tfx(tfx, cohorts.ELIGIBILITY["CRPC-Pluvicto"]).all()


def _synthetic_cell(seed: int = 0, n_patients: int = 9, donors=("KP1", "KP2")) -> comparators.Benchmark:
    rng = np.random.default_rng(seed)
    genes = pd.Index([*bench.TARGET_GENES, *[f"G{index}" for index in range(56)]], name="gene")
    patients = [f"DTB-{index:03d}-BL" for index in range(n_patients)]
    patient_truth = rng.normal(4, 3, size=(len(genes), n_patients)).clip(0)
    rows, columns = [], []
    for donor in donors:
        for position, patient in enumerate(patients):
            rows.append({
                "sample": f"{patient}_{donor}_TF0.05_10x", "protocol": "PHA", "cohort": "CRPC-WCDT", "unit": patient,
                "stratum": "CRPC-WCDT", "donor": donor, "target_tfx": 0.05, "target_depth": 10.0, "parental_tfx": 0.4,
            })
            columns.append(position)
    samples = pd.DataFrame(rows).set_index("sample")
    truth = patient_truth[:, columns]
    proteus = truth + rng.normal(0, 1.0, size=truth.shape)
    xgboost = truth + rng.normal(0, 2.5, size=truth.shape)
    epic = 100 - 3 * truth + rng.normal(0, 30, size=truth.shape)
    epic[5, 3] = np.nan
    pi_normal = 1 / (1 + np.exp(-(proteus - 2) * 4))
    return comparators.Benchmark(
        dataset="PHA", genes=genes, samples=samples, truth=truth,
        scores={"Proteus": proteus, "XGBoost": xgboost, "EPIC_GEP": epic},
        proteus={"ci_q5": proteus - 1.6, "ci_q95": proteus + 1.6, "pi_normal": pi_normal},
    )


@pytest.fixture(autouse=True)
def _development_cuts(monkeypatch):
    """Development cuts of the TDS-trained methods, in place of the held-out-fold predictions they are derived from."""
    table = pd.DataFrame([
        {"method": method, "calibration_source": comparators.DEVELOPMENT_SOURCE, "cohort": "all", "gene_set": "all",
         "threshold": threshold, "youden_j": 0.6, "n_observations": 1000, "evaluation_labels_used": False}
        for method, threshold in (("Proteus", 1.7), ("XGBoost", 2.4))
    ], columns=comparators.CUT_COLUMNS)
    monkeypatch.setattr(comparators, "development_cuts", lambda cache_dir=None: table)


def _settings(tmp_path, n_draws: int = 40) -> RunSettings:
    return RunSettings(results_dir=tmp_path, n_draws=n_draws, seed=7, n_workers=1)


def test_score_cell_pairs_methods_on_shared_observations(tmp_path):
    cell = _synthetic_cell()
    gene_sets = {"SetA": [f"G{index}" for index in range(30)]}
    methods = ["Proteus", "XGBoost", "EPIC_GEP"]
    estimates, calls = bench.score_cell(cell, methods, _settings(tmp_path), {"cohort": "CRPC-WCDT"}, gene_sets)
    main = estimates.loc[estimates["universe"].eq("shared") & estimates["replicate"].eq("mean over donor replicates")]

    def value(metric, method, comparator="", gene_set="all genes"):
        row = main.loc[main["metric"].eq(metric) & main["method"].eq(method) & main["comparator"].eq(comparator) & main["gene_set"].eq(gene_set)]
        assert len(row) == 1, (metric, method, comparator)
        return row.iloc[0]

    shared = comparators.common_finite(cell.truth, list(cell.scores.values()))
    assert not shared[5, 3] and value("gvw_rho", "Proteus")["n_pairs"] == shared.sum()
    truth = np.where(shared, cell.truth, np.nan)
    by_donor = [
        est.gvw_spearman(truth[:, cell.samples["donor"].eq(donor).to_numpy()], np.where(shared, cell.scores["Proteus"], np.nan)[:, cell.samples["donor"].eq(donor).to_numpy()])
        for donor in ("KP1", "KP2")
    ]
    assert value("gvw_rho", "Proteus")["estimate"] == pytest.approx(np.mean(by_donor), abs=1e-12)
    donor_rows = estimates.loc[estimates["replicate"].isin(["KP1", "KP2"]) & estimates["method"].eq("Proteus")]
    assert sorted(donor_rows["estimate"]) == pytest.approx(sorted(by_donor), abs=1e-12)
    difference = value("gvw_rho", "Proteus", "XGBoost")
    assert difference["estimate"] == pytest.approx(value("gvw_rho", "Proteus")["estimate"] - value("gvw_rho", "XGBoost")["estimate"], abs=1e-12)
    assert difference["ci_low"] > 0 and difference["n_units"] == 9 and difference["n_draws_valid"] == 40
    # A score on another scale is ranked but never given an absolute error or a fixed-threshold call.
    assert main.loc[main["method"].eq("EPIC_GEP"), "metric"].isin(["gvw_rho", "sample_rho", "auroc"]).all()
    assert value("auroc", "EPIC_GEP", gene_set="SetA")["estimate"] < 0.5 < value("auroc", "Proteus", gene_set="SetA")["estimate"]
    assert value("auroc", "Proteus", gene_set="SetA")["n_positive"] + value("auroc", "Proteus", gene_set="SetA")["n_negative"] == shared[cell.gene_rows(gene_sets["SetA"])].sum()
    assert set(calls["method"]) == {"Proteus", "XGBoost", "Proteus (uncertainty-informed)"}
    gated = calls.loc[calls["method"].eq("Proteus (uncertainty-informed)")].iloc[0]
    assert gated["n_evaluable"] == gated["n_retained"] + gated["n_abstained"] and gated["n_abstained"] > 0
    assert value("retained_fraction", "Proteus (uncertainty-informed)", gene_set="SetA")["estimate"] == pytest.approx(gated["retained_fraction"])
    assert value("ppv", "Proteus (uncertainty-informed)", gene_set="SetA")["estimate"] == pytest.approx(gated["ppv"])
    coverage = value("pi90_coverage_pooled", "Proteus")["estimate"]
    assert coverage == pytest.approx(np.mean(np.abs(cell.scores["Proteus"] - cell.truth) <= 1.6), abs=1e-12)
    assert value("mae", "Proteus", "XGBoost")["ci_high"] < 0


def test_activity_views_share_calibration_pairs_before_abstention(tmp_path):
    from analysis.benchmarking import _confusion_rows
    from analysis.pipeline_config import benchmark_model_views

    cell = _synthetic_cell(donors=("KP1",))
    cell.scores["TrainingMean"] = cell.truth.copy()
    cell.scores["TrainingMean"][1, 0] = np.nan
    cell.scores["Proteus_NoSeq"] = cell.truth.copy()
    cell.scores["Proteus_NoSeq"][2, 1] = np.nan
    cell.proteus["pi_normal"][3, 2] = np.nan
    genes = cell.genes[:20].tolist()
    estimates, calls = bench.score_cell(
        cell, list(cell.scores), _settings(tmp_path), {"cohort": "CRPC-WCDT"}, {"set": genes}, evaluation_cuts=True,
    )

    def frame(matrix):
        return pd.DataFrame(matrix, index=cell.genes, columns=cell.samples.index)

    mdn = {"Proteus": {key: frame(cell.proteus["pi_normal"]) for key in ("pi_normal_wide", "p0_wide", "pi_gamma_wide")}}
    for view, models in benchmark_model_views().items():
        rows = _confusion_rows(frame(cell.truth), {k: frame(v) for k, v in cell.scores.items()},
                               mdn, models, genes, "CRPC-WCDT", "set", view)
        results = calls.loc[calls["view"] == view].set_index("method")
        expected = len(genes) * len(cell.samples) - (3 if view == "COMPLETE" else 1)
        assert results.at["EPIC_GEP", "n_observations"] == expected
        assert results.at["Proteus (uncertainty-informed)", "n_evaluable"] == expected - 1
        assert ("TrainingMean" in results.index) == (view == "COMPLETE")
        for row in rows:
            match = results.loc[row["model"]]
            assert row["threshold"] == match["threshold"]
            assert row["n_total"] == match["n_evaluable"]
            assert row["n_indet"] == match["n_abstained"]
        rates = estimates.loc[(estimates["view"] == view) & (estimates["metric"] == "ppv")]
        assert rates.set_index("method").n_pairs.to_dict() == results.n_evaluable.to_dict()


def test_method_without_predictions_in_a_condition_does_not_empty_it(tmp_path):
    # Depth-only downsampled libraries share the PHA predictions; a method that has not predicted them yet is all-missing there.
    cell = _synthetic_cell()
    reference, _ = bench.score_cell(cell, ["Proteus", "EPIC_GEP"], _settings(tmp_path), {"cohort": "CRPC-WCDT"})
    cell.scores["XGBoost"] = np.full_like(cell.truth, np.nan)
    estimates, _ = bench.score_cell(cell, ["Proteus", "XGBoost", "EPIC_GEP"], _settings(tmp_path), {"cohort": "CRPC-WCDT"})
    assert "XGBoost" not in set(estimates["method"]) and "XGBoost" not in set(estimates["comparator"])
    pd.testing.assert_frame_equal(estimates.reset_index(drop=True), reference.reset_index(drop=True))


def test_unit_with_two_samples_in_one_replicate_set_is_rejected(tmp_path):
    cell = _synthetic_cell(donors=("KP1", "KP1b"))
    cell.samples["protocol"] = "original"
    with pytest.raises(ValueError, match="more than one sample"):
        bench.score_cell(cell, ["Proteus"], _settings(tmp_path), {})


def test_target_gene_table_reports_counts(tmp_path):
    table = bench._target_gene_rows(_synthetic_cell(), _settings(tmp_path), {"cohort": "CRPC-WCDT"})
    assert table["gene"].tolist() == list(bench.TARGET_GENES)
    assert (table["n_samples"] == 18).all() and (table["n_units"] == 9).all()
    assert (table["n_called_active"] + table["n_called_inactive"] + table["n_abstained"] == table["n_samples"]).all()


def test_gene_orders_are_seeded_and_panels_nested():
    from analysis import panel_size

    orders = panel_size.nested_gene_orders(31, n_orders=100, seed=3)
    assert orders.shape == (100, 31) and np.array_equal(orders, panel_size.nested_gene_orders(31, 100, 3))
    assert all(sorted(order) == list(range(31)) for order in orders)
    standardised = np.random.default_rng(0).normal(size=(31, 6))
    scores = panel_size.panel_scores(standardised, orders, [1, 5, 20, 31])
    assert scores[:, 3, 0] == pytest.approx(np.full(100, standardised[:, 0].mean()))
    assert scores[7, 0, 1] == pytest.approx(standardised[orders[7, 0], 1])
    assert scores[7, 1, 1] == pytest.approx(standardised[orders[7, :5], 1].mean())


def test_centred_correlation_removes_cohort_offsets_and_follows_the_resample():
    from analysis import panel_size

    rng = np.random.default_rng(1)
    strata = np.array(["a"] * 8 + ["b"] * 6, dtype=object)
    signal = rng.normal(size=14)
    x = np.stack([signal + rng.normal(scale=0.3, size=14), rng.normal(size=14)])
    y = signal.copy()
    # A cohort offset in opposite directions makes the pooled correlation negative; centring recovers the shared signal.
    x[0, strata == "b"] += 20.0
    y[strata == "b"] -= 20.0
    weights = panel_size._bootstrap_weights(strata, 3, seed=0)
    assert weights[:, 0].tolist() == [1.0] * 14 and (weights[strata == "a"].sum(axis=0) == 8).all() and (weights[strata == "b"].sum(axis=0) == 6).all()
    correlation = panel_size.centred_correlations(x, y, weights, strata)
    assert np.corrcoef(x[0], y)[0, 1] < 0 and correlation[0, 0] > 0.8
    centred = lambda values: values - np.where(strata == "a", values[strata == "a"].mean(), values[strata == "b"].mean())  # noqa: E731
    assert correlation[1, 0] == pytest.approx(np.corrcoef(centred(x[1]), centred(y))[0, 1])
    # A draw equals the correlation of the samples repeated as often as they were drawn.
    repeated = np.repeat(np.arange(14), weights[:, 1].astype(int))
    centred_draw = lambda values: values - np.where(strata[repeated] == "a", values[strata[repeated] == "a"].mean(), values[strata[repeated] == "b"].mean())  # noqa: E731
    assert correlation[0, 1] == pytest.approx(np.corrcoef(centred_draw(x[0, repeated]), centred_draw(y[repeated]))[0, 1])


def test_coherent_programs_and_recoverable_genes_are_found_in_development_data():
    from analysis import panel_size

    rng = np.random.default_rng(2)
    strata = np.array(["a"] * 20 + ["b"] * 20, dtype=object)
    factor = rng.normal(size=40)
    coherent = factor + rng.normal(scale=0.7, size=(30, 40))
    unrelated = rng.normal(size=(30, 40))
    weights = panel_size._bootstrap_weights(strata, 200, seed=0)
    assert np.percentile(panel_size.program_coherence(coherent, strata, weights)[1:], 2.5) > 0
    assert np.percentile(panel_size.program_coherence(unrelated, strata, weights)[1:], 2.5) < 0
    # Predictions that track ten genes and are noise for the rest: those ten are ranked first.
    prediction = rng.normal(size=(30, 40))
    prediction[:10] = coherent[:10] + rng.normal(scale=0.2, size=(10, 40))
    order, correlation = panel_size.development_gene_order(prediction, coherent, strata)
    assert set(order[:10]) == set(range(10)) and correlation[order[0]] > correlation[order[-1]]


def test_matrix_cache_is_invalidated_when_the_input_changes(tmp_path, monkeypatch):
    path = tmp_path / "predictions_tumor.tsv"
    table = pd.DataFrame({"gene": ["A", "B", "A", "B"], "sample": ["s1", "s1", "s2", "s2"], "prediction": [1.0, 2.0, 3.0, 4.0]})
    table.to_csv(path, sep="\t", index=False)
    cache = tmp_path / "cache"
    first = analysis_utils.read_long_matrices(path, ["prediction"], "long", cache)["prediction"]
    assert first.loc["B", "s2"] == 4.0 and len(list((cache / "matrices").glob("*.npz"))) == 1
    real_read = pd.read_csv
    monkeypatch.setattr(pd, "read_csv", lambda *args, **kwargs: pytest.fail("cache was not used"))
    cached = analysis_utils.read_long_matrices(path, ["prediction"], "long", cache)["prediction"]
    assert cached.equals(first)
    monkeypatch.setattr(pd, "read_csv", real_read)
    table.assign(prediction=[9.0, 2.0, 3.0, 4.0]).to_csv(path, sep="\t", index=False)
    import os
    os.utime(path, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns + 5_000_000_000))
    assert analysis_utils.read_long_matrices(path, ["prediction"], "long", cache)["prediction"].loc["A", "s1"] == 9.0
    with pytest.raises(ValueError, match="repeats a gene-sample pair"):
        duplicate = tmp_path / "duplicate.tsv"
        pd.concat([table, table.iloc[:1]]).to_csv(duplicate, sep="\t", index=False)
        analysis_utils.read_long_matrices(duplicate, ["prediction"], "long", None)


def test_section_is_complete_only_with_a_matching_fingerprint(tmp_path):
    source = tmp_path / "input.tsv"
    source.write_text("a\n")
    calls = []
    settings = RunSettings(results_dir=tmp_path / "results", n_draws=10, seed=1, n_workers=1)
    runner = lambda run_settings: calls.append(1) or ["note"]
    # A figure left behind by an interrupted run does not make the section complete.
    (settings.section_dir("Group/Demo") / "panel.pdf").write_text("stale")
    run_section("Group/Demo", runner, lambda: [source], settings)
    run_section("Group/Demo", runner, lambda: [source], settings)
    assert len(calls) == 1
    assert json.loads((settings.section_dir("Group/Demo") / "DONE.json").read_text())["notes"] == ["note"]
    source.write_text("changed input\n")
    run_section("Group/Demo", runner, lambda: [source], settings)
    assert len(calls) == 2
    run_section("Group/Demo", runner, lambda: [source], RunSettings(settings.results_dir, 20, 1, 1))
    assert len(calls) == 3

    def failing(run_settings):
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError):
        run_section("Group/Demo", failing, lambda: [source], RunSettings(settings.results_dir, 30, 1, 1))
    assert not (settings.section_dir("Group/Demo") / "DONE.json").exists()


def test_section_reports_missing_inputs_and_continues(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "MISSING_INPUTS", [])
    settings = RunSettings(results_dir=tmp_path / "results", n_draws=10, seed=1, n_workers=1)
    optional, required = tmp_path / "optional.tsv", tmp_path / "required.tsv"

    # An absent optional input is reported and the section still completes with what exists.
    run_section("Group/Partial", lambda run_settings: ["ran"], lambda: [optional], settings)
    assert (settings.section_dir("Group/Partial") / "DONE.json").exists()

    def needs_required(run_settings):
        raise FileNotFoundError(2, "required input", str(required))

    # A section that cannot run is skipped without a completion marker; the run goes on.
    run_section("Group/Blocked", needs_required, lambda: [required], settings)
    assert not (settings.section_dir("Group/Blocked") / "DONE.json").exists()
    assert [path for _, path in common.MISSING_INPUTS] == [str(optional), str(required)]


def test_statistic_names_expand_to_columns():
    summary = pd.DataFrame({"statistic": ["gvw_rho|Proteus", "auroc:SetA|Proteus|XGBoost"], "estimate": [0.3, 0.1]})
    expanded = split_statistic(summary)
    assert expanded[["metric", "gene_set", "method", "comparator"]].values.tolist() == [
        ["gvw_rho", "all genes", "Proteus", ""], ["auroc", "SetA", "Proteus", "XGBoost"],
    ]


def test_architecture_bins_are_equal_count_and_keep_genes_without_mouse_reads_apart():
    from analysis.gene_architecture import MOUSE_READS, measure_bins
    rng = np.random.default_rng(0)
    exons = pd.Series(rng.integers(1, 6, size=1000).astype(float))
    exons[:10] = np.nan
    labels, order = measure_bins(exons, "exon_count")
    assert order == [f"D{index}" for index in range(1, 11)] and labels[:10].isna().all()
    assert labels.value_counts().tolist() == [99] * 10
    assert exons.groupby(labels).mean().reindex(order).is_monotonic_increasing
    reads = pd.Series(np.where(rng.random(1000) < 0.6, 0.0, rng.gamma(2.0, size=1000)))
    labels, order = measure_bins(reads, MOUSE_READS)
    assert order == ["none", "Q1", "Q2", "Q3", "Q4", "Q5"]
    assert (labels == "none").sum() == (reads == 0).sum() and reads[labels == "Q5"].min() >= reads[labels == "Q1"].max()


def test_paired_changes_keep_each_specimen_and_report_influence():
    from analysis.crpc_ra import paired_change_tables
    patients = [f"p{index}" for index in range(6)]
    pairs = pd.DataFrame({
        "patient": patients, "c1_sample": [f"{patient}_C1" for patient in patients], "end_stage_sample": [f"RA_{patient}" for patient in patients],
        "delta_tfx": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6], "delta_depth": [5.0, -3.0, 2.0, 0.0, 1.0, -1.0],
    })
    c1 = pd.DataFrame([[5.0, 5, 5, 5, 5, 5], [1.0, 2, 3, 4, 5, 6]], index=["FOLH1", "AR"], columns=pairs["c1_sample"])
    end_stage = pd.DataFrame([[4.0, 3, 2, 1, 0, -1], [1.5, 2.5, 3.5, 4.5, 5.5, 6.5]], index=["FOLH1", "AR"], columns=pairs["end_stage_sample"])
    values, summary, influence = paired_change_tables(c1, end_stage, pairs, ["FOLH1", "AR", "ABSENT"])
    summary = summary.set_index("gene")
    assert summary.loc["FOLH1", "n_pairs"] == 6 and summary.loc["FOLH1", "median_change"] == -3.5
    assert summary.loc["FOLH1", "spearman_change_vs_delta_tfx"] == pytest.approx(-1.0)
    assert np.isnan(summary.loc["AR", "spearman_change_vs_delta_tfx"])  # a constant change has no defined association
    assert summary.loc["ABSENT", "status"] == "gene absent from predictions"
    assert len(values) == 12 and set(values["patient"]) == set(patients)
    assert len(influence) == 12 and (influence["n_pairs"] == 5).all()


def test_cup_rna_column_is_found_by_any_registered_name():
    from analysis.cup_analysis import _rna_column
    row = pd.Series({"rna_sample_id": "202405_wts_PRJ210076", "rna_bam": "202405_wts_PRJ210076.bam"})
    assert _rna_column(row, "202405_ctwgs_PRJ210842_tumor", pd.Index(["202405_ctwgs_PRJ210842_tumor", "x"])) == "202405_ctwgs_PRJ210842_tumor"
    assert _rna_column(row, "202405_ctwgs_PRJ210842_tumor", pd.Index(["202405_wts_PRJ210076.bam"])) == "202405_wts_PRJ210076.bam"
    assert _rna_column(row, "202405_ctwgs_PRJ210842_tumor", pd.Index(["other"])) is None
    with pytest.raises(ValueError, match="more than one RNA column"):
        _rna_column(row, "a", pd.Index(["a", "202405_wts_PRJ210076"]))
    assert _rna_column(pd.Series({"rna_sample_id": np.nan, "rna_bam": np.nan}), "a", pd.Index(["b"])) is None


def test_interval_panels_render(tmp_path):
    from analysis import plot_utils as plots
    strips = ["Native TFx, depth only", "Diluted, 10x"]
    table = pd.DataFrame({
        "strip": [strips[0]] * 2 + [strips[1]] * 5,
        "position": ["original", "original", "3%", "5%", "10%", "3%", "5%"],
        "cohort": ["CRPC-WCDT", "BLCA-RA", "CRPC-WCDT", "CRPC-WCDT", "CRPC-WCDT", "BLCA-RA", "BLCA-RA"],
        "estimate": [0.3, 0.25, 0.05, 0.1, 0.15, 0.04, 0.08], "ci_low": [0.2, 0.1, 0.0, 0.05, 0.1, -0.02, 0.0], "ci_high": [0.4, 0.4, 0.1, 0.15, 0.2, 0.1, 0.16],
        "n_units": [13, 8, 13, 13, 13, 8, 8],
    })
    plots.interval_points(
        table, str(tmp_path / "grid"), x="position", series="cohort", x_order=["3%", "5%", "10%"], facet="strip", facet_order=strips,
        facet_x_order={strips[0]: ["original", "30x", "10x", "5x"]}, series_order=["CRPC-WCDT", "BLCA-RA"], ylabel="rho", reference=0.0, annotate="n_units",
    )
    with pytest.raises(ValueError, match="more than one estimate"):
        plots.interval_points(pd.concat([table, table]), str(tmp_path / "dup"), x="position", series="cohort", x_order=["3%"], series_order=["CRPC-WCDT"], ylabel="rho")
    forest = pd.DataFrame({"label": ["CK7", "HER2"], "estimate": [0.8, np.nan], "ci_low": [0.6, np.nan], "ci_high": [0.95, np.nan], "annotation": ["14+ / 6-", "2+ / 4-"]})
    plots.interval_forest(forest, str(tmp_path / "forest"), label="label", xlabel="AUROC", annotation="annotation", xlim=(0, 1))
    removal = pd.DataFrame({
        "condition": "30x, native TFx", "series": ["Proteus"] * 2 + ["Tissue RNA"] * 2, "panel": ["all", "1"] * 2,
        "estimate": [0.8, 0.4, 1.0, 0.6], "band_low": [0.6, 0.1, 1.0, 0.4], "band_high": [0.9, 0.6, 1.0, 0.8],
    })
    plots.panel_size_curves(
        removal, str(tmp_path / "removal"), facet="condition", facet_order=["30x, native TFx", "30x, 3% TFx"], series="series",
        series_order=["Tissue RNA", "Proteus"], panel_order=["all", "1"], ylabel="r",
    )
    comparison = pd.DataFrame({
        "model": ["Proteus", "Proteus", "XGBoost"], "cohort": ["CRPC-WCDT", "BLCA-RA", "CRPC-WCDT"], "depth": ["30x", "30x", "original"],
        "tfx": ["native", "3%", "native"], "estimate": [0.25, 0.08, 0.2], "ci_low": [0.2, 0.02, np.nan], "ci_high": [0.3, 0.15, np.nan],
    })
    plots.benchmark_condition_panels(
        comparison, str(tmp_path / "comparison"), facet="depth", facet_order=["original", "30x"], model_order=["Proteus", "XGBoost", "APEX"],
        cohort_order=["CRPC-WCDT", "BLCA-RA"], size_by="tfx", size_order=["native", "10%", "5%", "3%"], ylabel="rho", reference=0.0,
    )
    with pytest.raises(ValueError, match="more than one estimate"):
        plots.benchmark_condition_panels(
            pd.concat([comparison, comparison]), str(tmp_path / "dup"), facet="depth", facet_order=["30x"], model_order=["Proteus"],
            cohort_order=["CRPC-WCDT"], size_by="tfx", size_order=["native"], ylabel="rho",
        )
    boxes = pd.DataFrame({
        "cohort": ["CRPC-RA"] * 6 + ["BLCA-RA"] * 2, "component": ["serum", "plasma"] * 4,
        "mae": np.linspace(0.6, 1.2, 8), "sample_rho": np.linspace(0.8, 0.95, 8),
    })
    # A group with one sample per status has no test, and a group without samples keeps its place.
    plots.grouped_metric_boxes(
        boxes, str(tmp_path / "boxes"), metrics={"mae": "MAE", "sample_rho": "rho"}, group="cohort", group_order=["CRPC-RA", "BLCA-RA", "SCLC"],
        status="component", status_order=["serum", "plasma"], pvalues={("mae", "CRPC-RA"): 0.04, ("mae", "BLCA-RA"): np.nan},
    )
    for stem in ("grid", "forest", "removal", "comparison", "boxes"):
        assert (tmp_path / f"{stem}.pdf").stat().st_size > 0 and (tmp_path / f"{stem}.tsv").exists()


def test_panel_metric_values_equal_the_panel_point_estimates_and_intervals_resample_patients(tmp_path):
    from analysis.benchmarking import panel_metric_intervals, panel_metric_values
    rng = np.random.default_rng(5)
    genes, samples = [f"G{index}" for index in range(120)], [f"p{index}" for index in range(9)]
    truth = pd.DataFrame(rng.gamma(2.0, 2.0, size=(120, 9)), index=genes, columns=samples)
    prediction = truth + rng.normal(0.0, 2.0, size=truth.shape)
    truth.iloc[:6, :6] = np.nan        # too few pairs
    truth.iloc[6:10] = 3.0             # constant truth
    prediction.iloc[10:14] = 1.0       # constant prediction: scored zero
    prediction.iloc[20:30, 0] = np.nan
    legacy = analysis_utils.compute_subset_metrics(truth, prediction)
    values = panel_metric_values(truth.to_numpy(), prediction.to_numpy())
    for metric, value in values.items():
        assert value == pytest.approx(legacy[metric]), metric

    intervals = panel_metric_intervals(
        truth, {"Proteus": prediction, "Noise": truth * 0 + rng.normal(size=truth.shape)}, samples, ["cohort"] * 9, _settings(tmp_path),
    ).set_index("model")
    assert "n_genes_rho_ge070_ci_low" not in intervals.columns  # a count above a cut is not bracketed by its resamples
    for metric in ("gvw_rho", "rmse", "sample_rho_mean"):
        assert intervals.at["Proteus", f"{metric}_ci_low"] < intervals.at["Proteus", f"{metric}_ci_high"]
    assert intervals.at["Proteus", "gvw_rho_ci_low"] <= values["gvw_rho"] <= intervals.at["Proteus", "gvw_rho_ci_high"]
    assert intervals.at["Noise", "gvw_rho_ci_high"] < intervals.at["Proteus", "gvw_rho_ci_low"]


def test_sign_flip_test_detects_a_shared_shift():
    from analysis.paired_visits import sign_flip_test
    rng = np.random.default_rng(1)
    noise = rng.normal(size=(400, 8))
    null = sign_flip_test(noise)
    assert null["n_sign_patterns"] == 256 and null["p_value"] > 0.05
    shifted = noise.copy()
    shifted[:80] += 2.5
    changed = sign_flip_test(shifted)
    assert changed["n_genes_below_alpha"] > null["n_genes_below_alpha"] and changed["p_value"] == pytest.approx(2 / 256)  # the pattern and its mirror


def test_trained_methods_keep_their_development_cut_and_comparators_are_cut_on_the_evaluation_labels():
    labels = np.array([False, False, True, True])
    score = np.array([8.0, 8.05, 8.1, 8.3])
    # A TDS-trained method is cut on development patients only, whatever is being evaluated.
    development = comparators.activity_cut("Proteus", labels, score, "CRPC-WCDT", "SetA")
    assert development["threshold"] == 1.7 and not development["evaluation_labels_used"] and development["cohort"] == "all"
    assert comparators.activity_cut("Proteus_NoSeq", labels, score, "CRPC-WCDT", "SetA") is None
    # A comparator without development predictions takes the best cut of the cohort and gene set being scored.
    evaluation = comparators.activity_cut("EPIC_GEP", labels, score, "CRPC-WCDT", "SetA")
    assert evaluation["threshold"] == 8.1 and evaluation["youden_j"] == pytest.approx(1.0) and evaluation["evaluation_labels_used"]
    assert (evaluation["cohort"], evaluation["gene_set"], evaluation["n_observations"]) == ("CRPC-WCDT", "SetA", 4)

    truth = np.array([0.0, 1.0, 3.0, 5.0])
    at_cut = analysis_utils.compute_onoff_confusion(truth, score, prediction_threshold=evaluation["threshold"])
    assert (at_cut["tp"], at_cut["fp"], at_cut["tn"], at_cut["fn"]) == (2, 0, 2, 0)
    # Abstention withholds |AOR| <= bound (the bound itself included) and leaves every retained call as it was.
    gated = analysis_utils.compute_onoff_confusion(truth, score, np.array([-3.0, 2.0, -2.0, 2.5]), 2.0, prediction_threshold=evaluation["threshold"])
    assert (gated["tp"], gated["fp"], gated["tn"], gated["fn"], gated["n_indet"]) == (1, 0, 1, 0, 2)


def test_two_models_are_scored_on_their_shared_pairs_with_paired_differences(tmp_path):
    from analysis.leave_cohort_out import PRODUCTION_MODEL, TDS_MODEL, score_models
    rng = np.random.default_rng(3)
    truth = rng.normal(4.0, 2.0, size=(60, 12))

    def model(noise: float) -> dict:
        mean = truth + rng.normal(0.0, noise, size=truth.shape)
        return {"prediction_mean": mean, "ci_q5": mean - 1.0, "ci_q95": mean + 1.0}

    fields = {TDS_MODEL: model(2.0), PRODUCTION_MODEL: model(0.5)}
    fields[TDS_MODEL]["prediction_mean"][:10] = np.nan  # genes one model does not report are scored for neither
    design = est.cluster_design(np.array([f"p{index}" for index in range(12)], dtype=object), np.full(12, "cohort", dtype=object))
    table = score_models(truth, fields, design, _settings(tmp_path)).set_index(["metric", "method", "comparator"])
    assert (table["n_pairs"] == 50 * 12).all()
    inside = np.abs(truth[10:] - fields[PRODUCTION_MODEL]["prediction_mean"][10:]) <= 1.0
    assert table.loc[("pi90_coverage", PRODUCTION_MODEL, ""), "estimate"] == pytest.approx(inside.mean(axis=0).mean())
    for metric in ("gvw_rho", "mae", "sample_rho", "pi90_coverage"):
        difference = table.loc[(metric, PRODUCTION_MODEL, ""), "estimate"] - table.loc[(metric, TDS_MODEL, ""), "estimate"]
        assert table.loc[(metric, PRODUCTION_MODEL, TDS_MODEL), "estimate"] == pytest.approx(difference)
    assert table.loc[("mae", PRODUCTION_MODEL, TDS_MODEL), "ci_high"] < 0 < table.loc[("gvw_rho", PRODUCTION_MODEL, TDS_MODEL), "ci_low"]


def test_specimen_metrics_count_abstention_over_scored_genes_and_metadata_follows_the_label_names(tmp_path):
    from analysis.specimen_effects import load_specimen_metadata, sample_metrics
    truth = np.array([[0.0, 5.0], [3.0, 1.0], [6.0, 2.0], [1.0, 4.0]])
    fields = {
        "prediction_mean": truth + np.array([[0.5, -0.5], [0.5, 0.5], [-0.5, 0.5], [0.5, -0.5]]),
        "ci_q5": truth - 1.0, "ci_q95": truth + np.array([[1.0, 1.0], [1.0, -0.5], [1.0, 1.0], [1.0, 1.0]]),
        # Normal-component weights: confidently active, confidently inactive, undecided, and one gene without a prediction.
        "pi_normal": np.array([[0.999, 0.5], [0.001, 0.5], [0.5, np.nan], [0.5, 0.999]]),
    }
    metrics = sample_metrics(truth, fields)
    assert metrics["abstention_rate"].tolist() == pytest.approx([2 / 4, 2 / 3])
    assert metrics["mae"].tolist() == [0.5, 0.5] and metrics["pi90_coverage"].tolist() == [1.0, 0.75] and metrics["pi90_width"].tolist() == [2.0, 2.0]

    path = tmp_path / "specimen_metadata.tsv"
    pd.DataFrame({
        "cohort": ["CRPC-RA", "BLCA-RA"], "sample": ["CRPC-RA_05-144", "BC-TAN_19-022"], "component": ["serum", "plasma"], "death_to_tan_hours": [np.nan, 3.5],
    }).to_csv(path, sep="\t", index=False)
    metadata = load_specimen_metadata(path)
    assert metadata.index.tolist() == ["CRPC-RA_05-144", "BLCA-RA_19-022"] and metadata.at["BLCA-RA_19-022", "death_to_tan_hours"] == 3.5
    path.write_text(path.read_text().replace("plasma", "EDTA"))
    with pytest.raises(ValueError, match="component must be one of"):
        load_specimen_metadata(path)


def test_blocked_limma_inputs_are_aligned_by_sample_and_must_be_complete_pairs():
    driver = pytest.importorskip("analysis.differential_expression")
    samples = ["p1_C1", "p2_C1", "p3_C1", "p1_D", "p2_D", "p3_D"]
    expression = pd.DataFrame(np.arange(24, dtype=float).reshape(4, 6) + 2, index=list("abcd"), columns=samples)
    weights = expression.iloc[:, ::-1] / 10
    meta = pd.DataFrame({"subtype": ["C1"] * 3 + ["Death"] * 3, "patient_id": ["p1", "p2", "p3"] * 2}, index=samples).sample(frac=1, random_state=0)
    prepared = driver._prepare_limma_inputs(expression, meta, "Death-C1", weights_wide=weights, block_column="patient_id")
    assert prepared["common_samples"] == samples and list(prepared["expr"].columns) == samples
    assert prepared["groups"].tolist() == ["C1"] * 3 + ["Death"] * 3 and prepared["blocks"].tolist() == ["p1", "p2", "p3"] * 2
    assert prepared["weights"].equals(weights[samples])
    assert driver._prepare_limma_inputs(expression, meta, "Death-C1")["blocks"] is None
    with pytest.raises(ValueError, match="exactly one sample per patient"):
        driver._prepare_limma_inputs(expression, meta.drop(index="p3_D"), "Death-C1", block_column="patient_id")


def test_uw_repeated_samples_are_not_visit_pairs_and_gsea_uses_volcano_fit(tmp_path, monkeypatch):
    from analysis import differential_expression as de

    names = ["A_1", "A_2", "B_1", "C_1", "D_1", "E_1", "F_1"]
    expression = pd.DataFrame([[2.] * 7], index=["gene"], columns=names)
    metadata = pd.DataFrame({
        "subtype": ["ARPC"] * 3 + ["NEPC"] * 3 + ["MIXED"],
        "tfx": [.3, .4, .2, .7, .6, .5, .25], "depth": [11, 25, 20, 23, 14, 32, 17],
    }, index=names).iloc[::-1]
    fitted = pd.DataFrame({"design_rank": [4], "df_residual": [2], "consensus_correlation": [.2],
                           "adj.P.Val": [.9], "logFC": [.1], "t": [.4]}, index=["gene"])
    seen = []

    def execute(expr, groups, contrast, **kwargs):
        assert contrast == "NEPC-ARPC" and list(expr.columns) == names[:-1]
        assert kwargs["block"] is None and list(kwargs["repeated_patient"]) == list("AABCDE")
        assert kwargs["covariates"].equals(metadata.loc[names[:-1], ["tfx", "depth"]].astype(float))
        assert kwargs["weights"].columns.equals(expr.columns)
        return fitted

    monkeypatch.setattr(de, "_execute_limma_de", execute)
    for name in ("run_gsea", "volcano_plot"):
        monkeypatch.setattr(de, name, lambda table, *args, **kwargs: seen.append(table))
    de.run_uw_de(expression, metadata, str(tmp_path), {"ci_lo_wide": expression - 1, "ci_hi_wide": expression + 1})
    assert len(seen) == 2 and all(table is fitted for table in seen)


def test_adjusted_cox_aligns_both_covariates_with_patients():
    lifelines = pytest.importorskip("lifelines")
    rng = np.random.default_rng(17)
    frame = pd.DataFrame(rng.normal(size=(90, 3)), columns=["score", "tfx", "depth"])
    frame["T"] = rng.exponential(np.exp(-frame["score"] + frame["depth"]))
    frame["E"] = rng.integers(0, 2, len(frame))
    result = analysis_utils.compute_cox_multivariate(
        frame["T"], frame["E"], frame[["score"]], frame[["tfx", "depth"]].iloc[::-1],
    ).iloc[0]
    terms = ["score", "tfx", "depth"]
    frame[terms] /= frame[terms].std()
    fit = lifelines.CoxPHFitter().fit(frame, duration_col="T", event_col="E")
    ph = analysis_utils.proportional_hazards_tests(fit, frame)
    assert result.HR == pytest.approx(fit.hazard_ratios_["score"])
    assert [result.ph_p, result.ph_tfx_p, result.ph_depth_p, result.ph_global_p] == pytest.approx(
        [ph[term] for term in [*terms, "global"]]
    )


def test_global_ph_test_reduces_to_the_term_test_for_one_covariate():
    lifelines = pytest.importorskip("lifelines")
    from lifelines.statistics import proportional_hazard_test
    from analysis.analysis_utils import proportional_hazards_tests
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"score": rng.normal(size=200)})
    frame["T"] = rng.exponential(np.exp(-0.5 * frame["score"])) + rng.uniform(0, 1e-6, size=200)
    frame["E"] = (rng.random(200) < 0.8).astype(int)
    fitter = lifelines.CoxPHFitter().fit(frame, duration_col="T", event_col="E")
    tests = proportional_hazards_tests(fitter, frame)
    assert tests["global"] == pytest.approx(tests["score"], rel=1e-9)
    reference = float(proportional_hazard_test(fitter, frame, time_transform="rank").summary.loc["score", "p"])
    assert tests["score"] == pytest.approx(reference, rel=1e-6)


def test_knn_votes_once_per_unit_and_never_for_relatives():
    knn = pytest.importorskip("analysis.knn_baseline")
    bank = np.array([[0.0, 0.0], [0.1, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [np.nan, 5.0]])
    z, kept, mean, scale = knn.standardise_bank(bank)
    assert kept.tolist() == [False, True] and z.shape == (6, 1)
    units = ["lineA", "lineA", "p1", "p2", "p3", "p4"]
    nearest = knn.nearest_units(np.array([0.05, 0.0]), bank[:5], units[:5], k=3)
    assert [unit for unit, _, _, _ in nearest] == ["lineA", "p1", "p2"] and nearest[0][1] in (0, 1)
    assert [unit for unit, _, _, _ in knn.nearest_units(np.array([0.05, 0.0]), bank[:5], units[:5], excluded_units=["lineA"], k=3)] == ["p1", "p2", "p3"]
    assert knn.nearest_units(np.array([np.nan, 0.0]), bank[:5], units[:5], k=1)[0][3] == 1
    with pytest.raises(ValueError):
        knn.nearest_units(np.array([np.nan, np.nan]), bank[:5], units[:5])


def _score_fixture():
    rng = np.random.default_rng(0)
    genes = pd.Index([f"G{index}" for index in range(400)])
    expression = pd.DataFrame(rng.gamma(2.0, 2.0, size=(400, 7)), index=genes, columns=[f"s{index}" for index in range(7)])
    gene_sets = {f"SET{index}": list(rng.choice(genes, size=25, replace=False)) for index in range(6)}
    return expression, gene_sets, genes


def test_enrichment_score_equals_gseapy_and_is_a_property_of_one_sample():
    gseapy = pytest.importorskip("gseapy")
    from analysis import program_scores as ps

    expression, gene_sets, genes = _score_fixture()
    members = ps.program_members(gene_sets, genes, 10)
    scores = ps.ssgsea_enrichment(expression, members, genes)
    reference = gseapy.ssgsea(
        data=expression, gene_sets=gene_sets, outdir=None, min_size=10, max_size=500, no_plot=True, verbose=False,
    ).res2d.pivot(index="Term", columns="Name", values="ES").astype(float)
    assert np.allclose(scores.loc[reference.index, reference.columns], reference, rtol=1e-9, atol=1e-9)
    # Fixed scale: a sample scores the same alone as beside the others, whereas gseapy's NES moves with its companions.
    alone = ps.ssgsea_enrichment(expression[["s0"]], members, genes)
    assert np.allclose(alone["s0"], scores["s0"])
    # Tied genes share one rank, so the order in which genes are listed does not matter.
    tied = expression.copy()
    tied.iloc[:120] = 0.0
    shuffled = tied.sample(frac=1.0, random_state=1)
    assert np.allclose(ps.ssgsea_enrichment(tied, members, genes), ps.ssgsea_enrichment(shuffled, members, genes))


def test_compared_matrices_share_one_universe_and_membership_and_display_z_scores_keep_group_differences():
    from analysis import program_scores as ps

    expression, gene_sets, genes = _score_fixture()
    truth = expression.copy()
    truth.iloc[5, 2] = np.nan  # one RNA value missing: the gene leaves the universe for every table
    universe = ps.ranking_universe(truth, expression)
    assert len(universe) == 399 and "G5" not in universe
    sets = {"thin": ["G0", "G5", "absent"], "kept": ["G10", "G11", "G13"], **gene_sets}
    # "thin" keeps one gene of the shared universe, below the minimum, so neither matrix scores it.
    measured, predicted = (ps.score_expression(table, sets, universe, 3) for table in (truth, expression))
    assert "thin" not in measured.index and list(measured.index) == list(predicted.index)

    # A matched scatter standardises each matrix on its own samples; compared groups share one reference.
    own = ps.zscore_rows(predicted)
    assert np.allclose(own.mean(axis=1), 0.0) and np.allclose(own.std(axis=1, ddof=1), 1.0)
    first, second = predicted.iloc[:, :3], predicted.iloc[:, 3:]
    shared = ps.zscore_rows(first, reference=predicted)
    assert np.allclose(shared, own.iloc[:, :3])
    assert np.allclose(shared.mean(axis=1) - ps.zscore_rows(second, reference=predicted).mean(axis=1), (first.mean(axis=1) - second.mean(axis=1)) / predicted.std(axis=1, ddof=1))


def test_benchmark_models_are_scored_on_shared_pairs():
    from analysis.benchmarking import _shared_benchmark_universe

    truth = pd.DataFrame([[1.0, 2.0], [3.0, np.nan], [5.0, 6.0]], index=["a", "b", "c"], columns=["s1", "s2"])
    full = pd.DataFrame([[1.0, 1.0], [1.0, 1.0], [1.0, 1.0]], index=["a", "b", "c"], columns=["s1", "s2"])
    partial = pd.DataFrame([[2.0, np.nan], [2.0, 2.0]], index=["c", "a"], columns=["s2", "s1"])
    shared_truth, shared = _shared_benchmark_universe(truth, {"full": full, "partial": partial})
    # Gene b has no prediction from the partial method, and gene c none for sample s1.
    expected = np.array([[True, True], [False, False], [False, True]])
    for table in (shared_truth, *shared.values()):
        assert np.array_equal(table.notna().to_numpy(), expected)
    assert shared["partial"].loc["c", "s2"] == 2.0 and shared_truth.loc["a", "s1"] == 1.0


def test_stored_lower_quantile_is_completed_to_zero_only_where_the_cdf_at_zero_reaches_the_level(tmp_path):
    table = pd.DataFrame({
        "gene": ["a", "b", "c"], "sample": "s1", "prediction_mean": [0.2, 3.0, 0.4], "ci_q5": [3e-15, 0.8, 2e-15], "ci_q95": [1.0, 5.0, 2.0],
        "pi_delta": [0.20, 0.04, 0.01], "pi_normal": [0.50, 0.50, 0.90], "normal_mean": [6.0, 6.0, 0.5], "normal_stdev": [1.0, 1.0, 1.0],
    })
    path = tmp_path / "predictions_tumor.tsv"
    table.to_csv(path, sep="\t", index=False)
    lower = analysis_utils.read_long_matrices(path, ["ci_q5", "ci_q95"], "long", None)["ci_q5"]["s1"]
    # Gene c: the Normal mass below zero lifts the CDF at zero above 5%, as in the model's quantile solver.
    assert lower.tolist() == [0.0, 0.8, 0.0]
    coverage = est.interval_coverage(np.zeros((3, 1)), lower.to_numpy()[:, None], table[["ci_q95"]].to_numpy())
    assert coverage["n_covered"].tolist() == [2]
