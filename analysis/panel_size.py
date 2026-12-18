"""How much pooling genes into a program score improves expression recovery (Benchmarking_Patient/PanelSize).

A panel score is the mean reference-standardised expression of a panel of a
program's genes (mean and s.d. of each gene in the tumor RNA of the TDS
patients, the s.d. held at ``REFERENCE_SD_FLOOR``). Panels of 1 to 100 genes
and the full program are scored for the CRPC-WCDT and BLCA-RA patients at
30x, at their native tumor fraction and diluted to 10%, 5% and 3%, on the
patients present in all four conditions. The target is always the measured
score of the full program.

Three panels are compared at every size: measured RNA on random panels (what
panel composition alone costs), Proteus on the same random panels, and
Proteus on the genes it recovers best in development data. That ranking uses
only the TDS patients: the correlation, across them, of a gene's held-out-fold
prediction with the measured score of the rest of its program.

Programs are the Hallmark sets with at least ``MIN_PROGRAM_GENES`` eligible
genes; the primary analysis keeps those whose genes move together in the TDS
patient RNA (``program_coherence``), chosen without the evaluation cohorts.

Outputs: ``recovery`` (correlation with the measured full-program score
against panel size, cohort means removed, with paired patient-bootstrap
intervals), ``skill`` (squared error relative to assigning every patient the
reference mean) and ``recovery_by_program`` (the ranked panels of each
program). This removes genes from a score and does not pool sequencing reads.
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd

from analysis import estimands as est
from analysis import plot_utils as plots
from analysis.benchmark_estimates import REFERENCE, _eligible, _replicate_positions
from analysis.cohorts import PATIENT_BENCHMARK_COHORTS, PATIENT_TRAINING_COHORTS, training_units
from analysis.common import RunSettings, warn_missing_input, write_table
from analysis.comparators import Benchmark, load_benchmark, load_oof_fields, method_paths
from analysis.analysis_utils import load_truth
from analysis.differential_expression import GSEA_HALLMARK_GMT
from analysis.enrichment_utils import load_gmt

__all__ = [
    "PANEL_SIZES", "REFERENCE_SD_FLOOR", "N_GENE_ORDERS", "N_BOOTSTRAP", "MIN_PROGRAM_GENES", "PANEL_SERIES", "nested_gene_orders", "panel_scores",
    "centred_correlations", "program_coherence", "development_gene_order", "run_panel_size",
]

PANEL_SIZES = (1, 2, 5, 10, 20, 50, 100)
N_GENE_ORDERS = 500
N_BOOTSTRAP = 2000
MIN_PROGRAM_GENES = 100
PANEL_DEPTH = 30.0
FULL_PANEL = "full"
PANEL_SERIES = ("Measured RNA, random genes", "Proteus, random genes", "Proteus, OOF-ranked genes")
_RANDOM, _RANKED = "random", "ranked"
# Floor on the reference s.d. (log2 units): a gene that hardly varies in the reference patients would
# otherwise dominate a panel mean through noise.
REFERENCE_SD_FLOOR = 0.5


def nested_gene_orders(n_genes: int, n_orders: int = N_GENE_ORDERS, seed: int = est.BOOTSTRAP_SEED) -> np.ndarray:
    """(n_orders, n_genes) seeded gene permutations; the first k genes of an order are its panel of size k.

    Panels of one order are nested by construction, and the same orders are
    used for every sample, condition and assay.
    """
    rng = np.random.default_rng(seed)
    return np.stack([rng.permutation(n_genes) for _ in range(n_orders)])


def panel_scores(standardised: np.ndarray, orders: np.ndarray, sizes: Sequence[int]) -> np.ndarray:
    """(n_orders, n_sizes, n_samples) mean standardised expression over the first ``size`` genes of each order."""
    cumulative = np.cumsum(standardised[orders], axis=1)
    positions = np.asarray(sizes, dtype=np.int64) - 1
    return cumulative[:, positions, :] / np.asarray(sizes, dtype=np.float64)[None, :, None]


def centred_correlations(x: np.ndarray, y: np.ndarray, weights: np.ndarray, strata: np.ndarray) -> np.ndarray:
    """(rows, draws) Pearson's r of each row of ``x`` with ``y`` after removing each stratum's mean, per weighting.

    ``x`` is (rows, samples); ``y`` is (samples,) or (rows, samples);
    ``weights`` is (samples, draws), the number of times each sample enters
    a draw (a column of ones is the observed data). Stratum means are those
    of the draw, so a resampled cohort is centred on itself.
    """
    y = np.atleast_2d(y)
    cross = np.zeros((x.shape[0], weights.shape[1]))
    spread_x = np.zeros_like(cross)
    spread_y = np.zeros((y.shape[0], weights.shape[1]))
    for stratum in np.unique(strata):
        members = strata == stratum
        w = weights[members]
        total = w.sum(axis=0)
        xs, ys = x[:, members], y[:, members]
        sum_x, sum_y = xs @ w, ys @ w
        with np.errstate(invalid="ignore", divide="ignore"):
            cross += np.where(total > 0, (xs * ys) @ w - sum_x * sum_y / total, 0.0)
            spread_x += np.where(total > 0, (xs ** 2) @ w - sum_x ** 2 / total, 0.0)
            spread_y += np.where(total > 0, (ys ** 2) @ w - sum_y ** 2 / total, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        denominator = np.sqrt(spread_x * spread_y)
        # A resample can leave no variation (one patient drawn throughout a cohort); it then has no correlation.
        return np.where(denominator > 1e-12, cross / denominator, np.nan)


def _bootstrap_weights(strata: np.ndarray, n_draws: int, seed: int) -> np.ndarray:
    """(units, 1 + n_draws) counts of each unit: the observed data first, then draws resampled within stratum."""
    design = est.ClusterDesign(
        clusters=np.arange(len(strata), dtype=object), strata=np.asarray(strata, dtype=object),
        members=tuple(np.array([index]) for index in range(len(strata))),
    )
    draws = est.draw_clusters(design, n_draws, seed)
    weights = np.ones((len(strata), n_draws + 1))
    for column, draw in enumerate(draws, start=1):
        weights[:, column] = np.bincount(draw, minlength=len(strata))
    return weights


def _patient_reference(development_truth: pd.DataFrame) -> pd.DataFrame:
    """Mean and s.d. of every gene in the tumor RNA of the TDS patients, the scale of the panel scores."""
    return pd.DataFrame({"mean": development_truth.mean(axis=1), "sd": development_truth.std(axis=1, ddof=1)})


def _standardise(values: np.ndarray, genes: Sequence[str], reference: pd.DataFrame) -> np.ndarray:
    reference = reference.loc[list(genes)]
    centre = reference["mean"].to_numpy(dtype=np.float64)[:, None]
    scale = np.maximum(reference["sd"].to_numpy(dtype=np.float64), REFERENCE_SD_FLOOR)[:, None]
    return (values - centre) / scale


def _rest_of_program(standardised: np.ndarray) -> np.ndarray:
    """(genes, samples) mean standardised expression of the other genes of the program, for each gene."""
    return (standardised.sum(axis=0, keepdims=True) - standardised) / (standardised.shape[0] - 1)


def program_coherence(truth_z: np.ndarray, strata: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """(draws,) mean correlation of each gene with the rest of its program in measured RNA, cohort means removed.

    Positive when the genes of a program rise and fall together across
    patients, which is what makes their mean a score of one quantity.
    """
    return np.nanmean(centred_correlations(truth_z, _rest_of_program(truth_z), weights, strata), axis=0)


def development_gene_order(prediction_z: np.ndarray, truth_z: np.ndarray, strata: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Genes of a program from best to worst recovered in development data, and the correlation that ranks them.

    A gene is ranked by the correlation, across the development patients and
    with cohort means removed, of its held-out-fold prediction with the
    measured score of the rest of its program; the gene's own RNA is left
    out of that target. Genes without a correlation are placed last.
    """
    observed = np.ones((truth_z.shape[1], 1))
    correlation = centred_correlations(prediction_z, _rest_of_program(truth_z), observed, strata)[:, 0]
    return np.argsort(-np.where(np.isfinite(correlation), correlation, -np.inf), kind="stable"), correlation


def _development_tables() -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Measured RNA and held-out-fold predictions of the TDS patients (genes x patients), and each patient's cohort."""
    units = training_units()
    units = units.loc[units["Cohort"].isin(PATIENT_TRAINING_COHORTS)]
    truth = pd.concat(
        [load_truth(cohort).loc[:, units.loc[units["Cohort"].eq(cohort), "Sample"].tolist()] for cohort in PATIENT_TRAINING_COHORTS],
        axis=1, join="inner",
    )
    prediction = load_oof_fields(["prediction_mean"])["prediction_mean"]
    absent = [sample for sample in truth.columns if sample not in prediction.columns]
    if absent:
        raise ValueError(f"TDS patients without a held-out-fold prediction: {absent}")
    return truth, prediction.loc[:, truth.columns], units.set_index("Sample").loc[truth.columns, "Cohort"].to_numpy()


def _panel_conditions(samples: pd.DataFrame) -> Dict[str, Tuple[str, np.ndarray]]:
    """Condition label -> (protocol, sample mask) at the panel depth: native tumor fraction, then each dilution from high to low."""
    at_depth = samples["target_depth"].eq(PANEL_DEPTH).to_numpy()
    conditions = {f"{PANEL_DEPTH:g}\u00d7, native TFx": ("native_downsampled", at_depth & samples["protocol"].eq("native_downsampled").to_numpy())}
    diluted = at_depth & samples["protocol"].eq("PHA").to_numpy()
    for tfx in sorted(samples.loc[diluted, "target_tfx"].dropna().unique(), reverse=True):
        conditions[f"{PANEL_DEPTH:g}\u00d7, {100 * tfx:g}% TFx"] = ("PHA", diluted & samples["target_tfx"].eq(tfx).to_numpy())
    return conditions


def _matched_cells(loaded: Benchmark, notes: List[str]) -> Dict[str, Benchmark]:
    """The benchmark of each condition, restricted to the patients evaluable in every condition."""
    cells: Dict[str, Benchmark] = {}
    for condition, (protocol, mask) in _panel_conditions(loaded.samples).items():
        predicted = mask & np.isfinite(loaded.scores[REFERENCE]).any(axis=0)
        if not predicted.any():
            warn_missing_input(f"Benchmarking_Patient/PanelSize {REFERENCE} samples at {condition} within PHA", method_paths(REFERENCE, "PHA")[-1])
            notes.append(f"{condition}: no {REFERENCE} prediction")
            continue
        cells[condition] = _eligible(loaded.subset(predicted), protocol)[0]
    if not cells:
        return cells
    shared = set.intersection(*[set(cell.samples["unit"]) for cell in cells.values()])
    return {condition: cell.subset(cell.samples["unit"].isin(shared).to_numpy()) for condition, cell in cells.items()}


def _replicate_sets(cell: Benchmark, units: np.ndarray) -> List[np.ndarray]:
    """Sample column of every unit (-1 without one) for each healthy-donor replicate set of a condition, units in ``units`` order."""
    design = est.cluster_design(cell.samples["unit"].to_numpy(), cell.samples["stratum"].to_numpy())
    order = pd.Index(design.clusters).get_indexer(units)
    return [positions[order] for positions in _replicate_positions(cell.samples, design).values()]


def _program_condition(
    truth_z: np.ndarray, prediction_z: np.ndarray, replicates: Sequence[np.ndarray], strata: np.ndarray, weights: np.ndarray,
    orders: np.ndarray, ranked: np.ndarray, sizes: Sequence[int],
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Recovery (series, sizes, draws) and mean squared errors of one program in one condition, donor replicate sets averaged.

    Recovery is the cohort-centred correlation across patients with the
    measured full-program score, random panels averaged over their gene
    orders. The squared errors are those of the uncentred scores: Proteus on
    random and on ranked panels, and the reference (a score of zero, every
    gene at its reference mean).
    """
    target = truth_z.mean(axis=0)
    scored = {
        PANEL_SERIES[0]: panel_scores(truth_z, orders, sizes),
        PANEL_SERIES[1]: panel_scores(prediction_z, orders, sizes),
        PANEL_SERIES[2]: panel_scores(prediction_z, ranked[None, :], sizes),
    }
    recovery, errors = [], {_RANDOM: [], _RANKED: [], "reference": []}
    for positions in replicates:
        present = positions >= 0
        columns = positions[present]
        if int(present.sum()) < est.MIN_CORRELATION_N:
            continue
        per_series = []
        for series in PANEL_SERIES:
            scores = scored[series][:, :, columns]
            correlation = centred_correlations(scores.reshape(-1, columns.size), target[columns], weights[present], strata[present])
            with np.errstate(invalid="ignore"):
                per_series.append(np.nanmean(correlation.reshape(scores.shape[0], scores.shape[1], -1), axis=0))
        recovery.append(np.stack(per_series))
        for key, series in ((_RANDOM, PANEL_SERIES[1]), (_RANKED, PANEL_SERIES[2])):
            errors[key].append(((scored[series][:, :, columns] - target[columns]) ** 2).mean(axis=(0, 2)))
        errors["reference"].append(np.full(len(sizes), (target[columns] ** 2).mean()))
    if not recovery:
        raise ValueError("No donor replicate set holds enough patients to correlate.")
    with np.errstate(invalid="ignore"):
        return np.nanmean(np.stack(recovery), axis=0), {key: np.mean(np.stack(values), axis=0) for key, values in errors.items()}


def _recovery_summary(recovery: Mapping[Tuple[str, str], np.ndarray], programs: Sequence[str], conditions: Sequence[str], panels: Sequence[str], n_units: int) -> pd.DataFrame:
    """Mean recovery over ``programs`` per condition, series and panel, with the paired patient-bootstrap 95% interval of that mean."""
    rows = []
    for condition in conditions:
        with np.errstate(invalid="ignore"):
            pooled = np.nanmean(np.stack([recovery[(condition, program)] for program in programs]), axis=0)
        low, high = np.nanpercentile(pooled[:, :, 1:], [2.5, 97.5], axis=2)
        for series_index, series in enumerate(PANEL_SERIES):
            for panel_index, panel in enumerate(panels):
                rows.append({
                    "condition": condition, "series": series, "panel": panel, "estimate": pooled[series_index, panel_index, 0],
                    "band_low": low[series_index, panel_index], "band_high": high[series_index, panel_index],
                    "n_programs": len(programs), "n_units": n_units,
                })
    return pd.DataFrame(rows)


def run_panel_size(settings: RunSettings) -> List[str]:
    """Recovery of program scores against panel size and tumor fraction; see the module description."""
    out_dir = settings.section_dir("Benchmarking_Patient/PanelSize")
    notes: List[str] = []
    loaded = load_benchmark("PHA", [REFERENCE], settings.cache_dir)
    cells = _matched_cells(loaded, notes)
    if not cells:
        return notes
    conditions = list(cells)
    units = np.array(sorted(set(next(iter(cells.values())).samples["unit"])), dtype=object)
    unit_strata = next(iter(cells.values())).samples.drop_duplicates("unit").set_index("unit").loc[units, "stratum"].to_numpy()
    weights = _bootstrap_weights(unit_strata, N_BOOTSTRAP, settings.seed)
    replicates = {condition: _replicate_sets(cell, units) for condition, cell in cells.items()}

    development_truth, development_prediction, development_strata = _development_tables()
    development_weights = _bootstrap_weights(development_strata, N_BOOTSTRAP, settings.seed)
    reference = _patient_reference(development_truth)
    # A gene is eligible when every table that scores it is complete: the reference, the development
    # RNA and held-out-fold predictions, and the RNA and predictions of every evaluated library.
    eligible = loaded.genes.intersection(reference.index[np.isfinite(reference["sd"])])
    eligible = eligible.intersection(development_truth.index[development_truth.notna().all(axis=1)])
    eligible = eligible.intersection(development_prediction.index[development_prediction.notna().all(axis=1)])
    for cell in cells.values():
        complete = np.isfinite(cell.truth).all(axis=1) & np.isfinite(cell.scores[REFERENCE]).all(axis=1)
        eligible = eligible.intersection(cell.genes[complete])

    coherence_rows, ranking_rows, by_program = [], [], []
    recovery: Dict[Tuple[str, str], np.ndarray] = {}
    errors: Dict[Tuple[str, str], Dict[str, np.ndarray]] = {}
    panels = [*[str(size) for size in PANEL_SIZES], FULL_PANEL]
    for index, (program, listed) in enumerate(load_gmt(GSEA_HALLMARK_GMT, description="Hallmark GMT").items()):
        members = [gene for gene in dict.fromkeys(listed) if gene in eligible]
        row = {"program": program, "n_listed": len(listed), "n_eligible": len(members), "scored": len(members) >= MIN_PROGRAM_GENES}
        if not row["scored"]:
            coherence_rows.append(row)
            continue
        truth_z = _standardise(development_truth.loc[members].to_numpy(dtype=np.float64), members, reference)
        coherence = program_coherence(truth_z, development_strata, development_weights)
        low, high = np.nanpercentile(coherence[1:], [2.5, 97.5])
        coherence_rows.append({**row, "coherence": coherence[0], "coherence_ci_low": low, "coherence_ci_high": high, "coherent": bool(low > 0)})
        ranked, ranking = development_gene_order(
            _standardise(development_prediction.loc[members].to_numpy(dtype=np.float64), members, reference), truth_z, development_strata,
        )
        ranking_rows += [
            {"program": program, "rank": position + 1, "gene": members[gene], "development_correlation": ranking[gene]}
            for position, gene in enumerate(ranked)
        ]
        # Panels of 100 genes and of the full program coincide for a program of exactly 100 genes.
        sizes = [*[size for size in PANEL_SIZES if size < len(members)], len(members)]
        shown = [*[str(size) for size in sizes[:-1]], FULL_PANEL]
        orders = nested_gene_orders(len(members), N_GENE_ORDERS, settings.seed + index)
        for condition, cell in cells.items():
            rows = cell.gene_rows(members)
            values, squared = _program_condition(
                _standardise(cell.truth[rows], cell.genes[rows], reference), _standardise(cell.scores[REFERENCE][rows], cell.genes[rows], reference),
                replicates[condition], unit_strata, weights, orders, pd.Index(cell.genes[rows]).get_indexer([members[gene] for gene in ranked]), sizes,
            )
            # Programs are aligned on the common panel labels; a size a program does not have stays empty.
            aligned = np.full((len(PANEL_SERIES), len(panels), weights.shape[1]), np.nan)
            columns = [panels.index(label) for label in shown]
            aligned[:, columns, :] = values
            recovery[(condition, program)] = aligned
            errors[(condition, program)] = {key: pd.Series(value, index=shown).reindex(panels).to_numpy() for key, value in squared.items()}
            by_program += [
                {"condition": condition, "program": program, "series": series, "panel": label, "panel_size": size, "pearson_r": values[series_index, position, 0]}
                for series_index, series in enumerate(PANEL_SERIES) for position, (label, size) in enumerate(zip(shown, sizes))
            ]
        print(f"    PanelSize: {program} ({len(members)} genes, coherence {coherence[0]:.2f})", flush=True)

    coherence_table = pd.DataFrame(coherence_rows)
    write_table(coherence_table, out_dir / "program_coherence.tsv")
    scored = coherence_table.loc[coherence_table["scored"]].sort_values("coherence", ascending=False, kind="stable")
    if scored.empty:
        return [*notes, f"no Hallmark set has {MIN_PROGRAM_GENES} eligible genes"]
    write_table(pd.DataFrame(ranking_rows), out_dir / "development_gene_ranking.tsv")
    write_table(pd.DataFrame(by_program), out_dir / "recovery_by_program.tsv")
    coherent = scored.loc[scored["coherent"].astype(bool), "program"].tolist()
    every = scored["program"].tolist()
    cohorts = " and ".join(PATIENT_BENCHMARK_COHORTS)

    # A. Recovery against panel size: the coherent programs, then every scored program.
    for stem, programs, described in (
        ("recovery", coherent, f"{len(coherent)} Hallmark programs coherent in TDS patient RNA"),
        ("recovery_all_programs", every, f"all {len(every)} Hallmark programs with \u2265{MIN_PROGRAM_GENES} eligible genes"),
    ):
        if not programs:
            notes.append(f"{stem}: no program to draw")
            continue
        plots.panel_size_curves(
            _recovery_summary(recovery, programs, conditions, panels, len(units)), str(out_dir / stem), facet="condition", facet_order=conditions,
            series="series", series_order=list(PANEL_SERIES), panel_order=panels,
            ylabel="Pearson r with the measured\nfull-program score (95% CI)",
            title=f"Program score recovery by panel size, cohort means removed \u2014 {cohorts} ({len(units)} patients)\nMean over {described}",
        )

    # B. Squared error relative to the reference score, pooled over the coherent programs.
    if coherent:
        skill_rows, skill_panels = [], {}
        for key, label in ((_RANDOM, "Randomly selected genes"), (_RANKED, "OOF-ranked genes")):
            table = pd.DataFrame(index=conditions, columns=panels, dtype=float)
            for condition in conditions:
                with np.errstate(invalid="ignore"):
                    model = np.nanmean(np.stack([errors[(condition, program)][key] for program in coherent]), axis=0)
                    baseline = np.nanmean(np.stack([errors[(condition, program)]["reference"] for program in coherent]), axis=0)
                table.loc[condition] = 1.0 - model / baseline
                skill_rows += [
                    {"condition": condition, "panels": label, "panel": panel, "skill": table.at[condition, panel], "mse_proteus": model[position], "mse_reference": baseline[position]}
                    for position, panel in enumerate(panels)
                ]
            skill_panels[label] = table
        plots.value_heatmaps(
            skill_panels, str(out_dir / "skill"), pd.DataFrame(skill_rows), limit=1.0, colorbar_label="Skill = 1 \u2212 MSE(Proteus) / MSE(reference mean)\n(colours saturate at \u00b11)",
            xlabel="Genes in panel", title=f"Error of program scores relative to the reference mean \u2014 {len(coherent)} coherent programs",
        )

    # C. The ranked panels of every scored program, most coherent first.
    ranked_rows = pd.DataFrame(by_program)
    ranked_rows = ranked_rows.loc[ranked_rows["series"].eq(PANEL_SERIES[2])]
    labels = {
        row.program: f"{row.program.replace('HALLMARK_', '')} ({row.coherence:.2f}{'' if row.coherent else ', not coherent'})" for row in scored.itertuples()
    }
    program_panels = {
        condition: ranked_rows.loc[ranked_rows["condition"].eq(condition)].pivot(index="program", columns="panel", values="pearson_r")
        .reindex(index=every, columns=panels).rename(index=labels)
        for condition in conditions
    }
    plots.value_heatmaps(
        program_panels, str(out_dir / "recovery_by_program_heatmap"), ranked_rows, limit=1.0, annotate=False,
        colorbar_label="Pearson r with the measured full-program score (cohort means removed)", xlabel="Genes in panel",
        title="OOF-ranked panels by program, ordered by coherence in TDS patient RNA (in brackets)",
    )
    return [
        *notes, f"{len(units)} patients in all {len(conditions)} conditions; {len(every)} programs scored, {len(coherent)} coherent; "
        f"{len(eligible):,} eligible genes; {N_GENE_ORDERS} gene orders, {N_BOOTSTRAP} bootstrap draws",
    ]
