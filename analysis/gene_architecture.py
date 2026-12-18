"""Held-out accuracy against gene architecture and human-mouse cross-mapping (Validation_Patient/GeneArchitecture)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from analysis import estimands as est
from analysis import plot_utils as plots
from analysis.cohorts import PATIENT_BENCHMARK_COHORTS, PROJECT_ROOT
from analysis.common import RunSettings, write_table
from analysis.comparators import Benchmark, load_benchmark, method_path

__all__ = ["MEASURES", "MOUSE_READS_PATH", "gene_architecture_inputs", "architecture_table", "measure_bins", "run_gene_architecture"]

MANE_PATH = PROJECT_ROOT / "reference" / "MANE.GRCh38.v1.3.UniversalReference.tsv"
# Kluin et al. 2018 (XenofilteR), Additional file 1: reads of three mouse strains that map to each human gene.
MOUSE_READS_PATH = PROJECT_ROOT / "reference" / "12859_2018_2353_MOESM1_ESM_genes.tsv"
_MOUSE_STRAIN_COLUMNS = ("BALB_count$records", "C57BL_count$records", "NOD_S_count$records")
MOUSE_READS = "mouse_reads_per_kb"
# Measure -> axis label, in the order of the figure rows.
MEASURES: Dict[str, str] = {
    "exon_count": "Number of exons, decile",
    "genomic_span_bp": "Transcript length (genomic span), decile",
    "exonic_bp": "mRNA length (total exonic bp), decile",
    "mean_exon_size_bp": "Mean exon size, decile",
    "exonic_fraction": "Exonic fraction of the gene span, decile",
    MOUSE_READS: "Mouse reads per kb mapping to the human gene (Kluin et al.); none, then quintiles",
}
N_BINS = 10
N_MOUSE_READ_BINS = 5
_METRICS = {"gvw_rho": "\u03c1GVW", "mae": "MAE, log2(CPM+1)"}


def gene_architecture_inputs() -> List[Path]:
    """Files the gene-architecture analysis reads, present or pending."""
    return [MANE_PATH, MOUSE_READS_PATH, *[method_path("Proteus", cohort) for cohort in PATIENT_BENCHMARK_COHORTS]]


def _mouse_reads_per_kb(path: Path) -> pd.Series:
    """Mean over the three strains of the mouse reads mapping to each human gene, per kb of the region they were counted over.

    The division by the counted width separates sequence similarity from gene
    length, which has its own rows. A gene listed more than once is pooled
    over its entries.
    """
    table = pd.read_csv(path, sep="\t")
    missing = {"GeneName", "width", *_MOUSE_STRAIN_COLUMNS}.difference(table.columns)
    if missing:
        raise ValueError(f"{path} is missing columns {sorted(missing)}.")
    pooled = table.groupby("GeneName")[["width", *_MOUSE_STRAIN_COLUMNS]].sum()
    return (pooled[list(_MOUSE_STRAIN_COLUMNS)].mean(axis=1) / (pooled["width"] / 1000.0)).rename(MOUSE_READS)


def architecture_table(mane_path: Path = MANE_PATH, mouse_reads_path: Path = MOUSE_READS_PATH) -> pd.DataFrame:
    """Per-gene architecture measures and cross-species read density.

    ``genomic_span_bp`` is the span of the MANE Select transcript on the
    genome and ``exonic_bp`` the reference table's ``mRNA_size``; both are
    model inputs. ``mRNA_size`` pools exonic bases over annotated transcripts
    (it exceeds the MANE spliced length, and the genomic span for 8% of
    genes), so the exon share of a gene is given as a fraction of its span:
    an exon-to-intron ratio is undefined where no intronic length remains.
    """
    table = pd.read_csv(mane_path, sep="\t")
    missing = {"symbol", "chr_start", "chr_end", "NumExons", "mRNA_size"}.difference(table.columns)
    if missing:
        raise ValueError(f"{mane_path} is missing columns {sorted(missing)}.")
    table = table.drop_duplicates("symbol").set_index("symbol")
    span = (table["chr_end"] - table["chr_start"]).astype(float)
    exons = pd.to_numeric(table["NumExons"], errors="coerce")
    exonic = pd.to_numeric(table["mRNA_size"], errors="coerce")
    measures = pd.DataFrame({
        "exon_count": exons, "genomic_span_bp": span, "exonic_bp": exonic, "mean_exon_size_bp": exonic / exons,
        "exonic_fraction": exonic / span,
    }).rename_axis("gene")
    return measures.join(_mouse_reads_per_kb(mouse_reads_path), how="left")[list(MEASURES)]


def measure_bins(values: pd.Series, measure: str) -> Tuple[pd.Series, List[str]]:
    """Bin label of every gene for one measure, and the bin order.

    Bins are equal-count groups by rank, fixed before any outcome is looked
    at; ties (exon counts repeat) are split in table order so that every bin
    exists. More than half of the genes have no mouse read at all, so that
    measure has a bin of its own for them and quintiles of the rest.
    """
    labels = pd.Series(np.nan, index=values.index, dtype=object)
    if measure == MOUSE_READS:
        order = ["none", *[f"Q{index}" for index in range(1, N_MOUSE_READ_BINS + 1)]]
        positive = values > 0
        labels[values == 0] = "none"
        labels[positive] = pd.qcut(values[positive].rank(method="first"), N_MOUSE_READ_BINS, labels=order[1:]).astype(object)
        return labels, order
    order = [f"D{index}" for index in range(1, N_BINS + 1)]
    finite = values.notna()
    labels[finite] = pd.qcut(values[finite].rank(method="first"), N_BINS, labels=order).astype(object)
    return labels, order


def _bin_accuracy(benchmark: Benchmark, architecture: pd.DataFrame, settings: RunSettings) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """rho-GVW and mean absolute error of Proteus within every bin of every measure, with patient-resampled intervals.

    Each draw recomputes the within-gene correlations and the truth-variance
    weights from its own patients, then averages them within the fixed bins;
    the error of a bin is the per-patient mean absolute error over its genes,
    averaged over patients.
    """
    cohort = benchmark.dataset
    truth, prediction = benchmark.truth, benchmark.scores["Proteus"]
    genes = pd.Index(benchmark.genes, name="gene")
    design = est.cluster_design(benchmark.samples["unit"].to_numpy(), benchmark.samples["stratum"].to_numpy())
    measures = architecture.reindex(genes)

    bins: Dict[str, pd.Series] = {}
    orders: Dict[str, List[str]] = {}
    for measure in MEASURES:
        bins[measure], orders[measure] = measure_bins(measures[measure], measure)
    cells = [(measure, label) for measure in MEASURES for label in orders[measure]]
    rows_of_cell = {cell: np.flatnonzero((bins[cell[0]] == cell[1]).to_numpy()) for cell in cells}
    # Per-unit error of each cell does not depend on the draw: a draw only reweights the units.
    unit_mae = {
        cell: est.unit_means(est.sample_errors(truth[rows], prediction[rows])["mae"], design) for cell, rows in rows_of_cell.items()
    }

    def statistic(draw: np.ndarray) -> Dict[str, float]:
        columns = est.draw_columns(design, draw)
        drawn_truth = truth[:, columns]
        correlation = est.gene_spearman(drawn_truth, prediction[:, columns]).rho
        weights = est.truth_variance(drawn_truth)
        values: Dict[str, float] = {}
        for cell, rows in rows_of_cell.items():
            key = "|".join(cell)
            values[f"gvw_rho|{key}"] = est.weighted_gene_mean(correlation[rows], weights[rows])
            values[f"mae|{key}"] = float(np.nanmean(unit_mae[cell][draw]))
        return values

    summary = est.paired_cluster_bootstrap(statistic, design, settings.n_draws, settings.seed, settings.n_workers)
    summary[["metric", "measure", "bin"]] = summary["statistic"].str.split("|", expand=True)
    summary["n_genes"] = [len(rows_of_cell[(measure, label)]) for measure, label in zip(summary["measure"], summary["bin"])]
    for bound in ("min", "max"):
        summary[f"bin_{bound}"] = [
            measures[measure].iloc[rows_of_cell[(measure, label)]].agg(bound)
            for measure, label in zip(summary["measure"], summary["bin"])
        ]
    summary.insert(0, "cohort", cohort)
    gene_bins = measures.join(pd.DataFrame(bins).add_suffix("_bin")).reset_index()
    gene_bins.insert(0, "cohort", cohort)
    return summary.drop(columns="statistic"), gene_bins


def run_gene_architecture(settings: RunSettings) -> List[str]:
    """Whether held-out accuracy depends on gene architecture or on human-mouse sequence similarity (CRPC-WCDT, BLCA-RA).

    One row per measure, rho-GVW and mean absolute error per bin, the two
    cohorts side by side. The patient cohorts hold no mouse DNA, so an association with the
    cross-species read density would be a trait the model learned from the
    xenograft training data.
    """
    out_dir = settings.section_dir("Validation_Patient/GeneArchitecture")
    architecture = architecture_table()
    populations = [load_benchmark(cohort, ["Proteus"], settings.cache_dir) for cohort in PATIENT_BENCHMARK_COHORTS]
    accuracy, gene_bins = zip(*[_bin_accuracy(population, architecture, settings) for population in populations])
    table = pd.concat(accuracy, ignore_index=True)
    write_table(pd.concat(gene_bins, ignore_index=True), out_dir / "gene_bins.tsv")
    table["measure_label"] = table["measure"].map(MEASURES)
    table["metric_label"] = table["metric"].map(_METRICS)
    # Tied values may straddle bins. Show observed extrema rather than theoretical quantiles.
    labels = {}
    for (measure, label), group in table.groupby(["measure", "bin"], sort=False):
        ranges = []
        for cohort in PATIENT_BENCHMARK_COHORTS:
            bounds = group.loc[group["cohort"].eq(cohort)].iloc[0]
            low, high = bounds["bin_min"], bounds["bin_max"]
            if pd.isna(low):
                ranges.append("absent")
                continue
            fmt = ".0f" if measure in ("exon_count", "genomic_span_bp", "exonic_bp") else ".3g"
            start, end = (format(value, ".0f" if value >= 1000 else fmt) for value in (low, high))
            ranges.append(start if low == high else f"{start}\u2013{end}")
        labels[measure, label] = "\n".join([label, *dict.fromkeys(ranges)])
    table["bin_label"] = [labels[measure, label] for measure, label in zip(table["measure"], table["bin"])]
    row_x_order = {MEASURES[measure]: list(pd.unique(table.loc[table["measure"] == measure, "bin_label"])) for measure in MEASURES}
    plots.interval_grid(
        table, str(out_dir / "accuracy_by_gene_architecture"), row="measure_label",
        row_order=list(MEASURES.values()), column="metric_label", column_order=list(_METRICS.values()), x="bin_label", row_x_order=row_x_order,
        series="cohort", series_order=list(PATIENT_BENCHMARK_COHORTS),
        title="Held-out accuracy by gene architecture (95% CI, patients resampled)",
    )
    matched = int(architecture[MOUSE_READS].notna().sum())
    return [f"{matched:,} of {len(architecture):,} reference genes have a cross-species read count; {int((architecture[MOUSE_READS] == 0).sum()):,} of them have none"]
