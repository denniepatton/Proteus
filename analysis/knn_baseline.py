"""Deployable cfDNA nearest-neighbour baseline for the patient benchmark (Fig. 2c).

    python -m analysis.knn_baseline --datasets CRPC-WCDT BLCA-RA

A query cfDNA sample is described by the regional Triton scalars of every gene
(12 TSS-window and 12 gene-body features; the reference scalars are constant
across samples and carry no neighbour information). Its predicted expression
is the equal-weight mean tumor RNA profile of the ``K_NEIGHBOURS`` nearest
biological units of the TDS training bank. Unlike the RNA-space neighbour of
Fig. 2a, nothing from the query's own RNA is used.

* Bank: every sample of the TDS split. A xenograft line and its PHT mixtures
  are one unit with one vote; the unit's distance is that of its closest member.
* Features: fixed from the bank alone. A (gene, feature) column is kept when
  it is finite in every bank sample and varies across them, and is
  standardised with the bank mean and s.d.
* Distance: root mean squared difference of the standardised features that
  are finite in the query, so a query missing some features is compared on
  the rest and is not penalised for their number.
* A unit that is the query itself or its parent is never a neighbour.

Writes results_holdout/kNN_cfDNA/<dataset>/predictions_tumor.tsv (same layout
as the XGBoost comparator) and neighbours.tsv, and
results_holdout/kNN_cfDNA/bank.tsv and feature_set.json once.
"""

from __future__ import annotations

import argparse
import json
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from analysis.cohorts import parse_condition, phs_parent
from analysis.XGBoost.data import Rows, load_rows, load_tds
from proteus.data.store import SCALAR_FEATURES, dataset_zarr_dir
from proteus.paths import PROJECT_ROOT, resolve_location

__all__ = ["K_NEIGHBOURS", "RESULT_NAME", "standardise_bank", "nearest_units", "main"]

K_NEIGHBOURS = 3
RESULT_NAME = "kNN_cfDNA"
N_REGIONAL = 2 * len(SCALAR_FEATURES)
SAMPLES_PER_BATCH = 32


def _sample_matrices(rows: Rows, genes: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(samples, genes x regional features) inputs, (samples, genes) tumor RNA and the gene order used."""
    genes = rows.genes if genes is None else genes
    position = pd.Index(genes).get_indexer(rows.genes[rows.gene_index])
    known = position >= 0
    features = np.full((len(rows.sample_names), len(genes), N_REGIONAL), np.nan, dtype=np.float32)
    features[rows.sample_index[known], position[known]] = rows.features[known, :N_REGIONAL]
    truth = np.full((len(rows.sample_names), len(genes)), np.nan, dtype=np.float32)
    truth[rows.sample_index[known], position[known]] = rows.truth[known]
    return features.reshape(len(rows.sample_names), -1), truth, genes


def standardise_bank(bank: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bank features standardised on themselves: (z, kept columns, mean, s.d.)."""
    finite = np.isfinite(bank).all(axis=0)
    mean = np.where(finite, bank, 0.0).mean(axis=0)
    scale = np.where(finite, bank, 0.0).std(axis=0, ddof=1)
    kept = finite & (scale > 0)
    return (bank[:, kept] - mean[kept]) / scale[kept], kept, mean[kept], scale[kept]


def nearest_units(
    query: np.ndarray, bank: np.ndarray, bank_units: Sequence[str], excluded_units: Sequence[str] = (), k: int = K_NEIGHBOURS,
) -> List[Tuple[str, int, float, int]]:
    """The ``k`` nearest distinct units: (unit, position of its closest bank sample, distance, features used)."""
    used = np.isfinite(query)
    if not used.any():
        raise ValueError("The query has no finite feature among the bank-defined features.")
    distance = np.sqrt(((bank[:, used] - query[used]) ** 2).mean(axis=1))
    best: dict[str, Tuple[int, float]] = {}
    for position, (unit, value) in enumerate(zip(bank_units, distance)):
        if unit not in excluded_units and (unit not in best or value < best[unit][1]):
            best[unit] = (position, float(value))
    if len(best) < k:
        raise ValueError(f"Only {len(best)} eligible bank units for {k} neighbours.")
    ranked = sorted(best.items(), key=lambda item: item[1][1])[:k]
    return [(unit, position, value, int(used.sum())) for unit, (position, value) in ranked]


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="cfDNA nearest-neighbour baseline from the TDS training bank.")
    parser.add_argument("--datasets", nargs="+", required=True, help="Dataset names under the Zarr directory.")
    parser.add_argument("--zarr-dir", help="Compiled Zarr base directory (default: as for Proteus).")
    args = parser.parse_args(argv)

    _, samples = load_tds(args.zarr_dir)
    bank_rows = load_rows([sample.zarr_path for sample in samples], "scalars", labelled_only=False)
    bank_features, bank_truth, genes = _sample_matrices(bank_rows)
    # The bank holds the training samples with tumor RNA. Healthy donors are trained on for the background
    # only: as neighbours they would vote with no profile, and a diluted query is nearest to exactly them.
    with_tumor_rna = np.isfinite(bank_truth).any(axis=1)
    if not with_tumor_rna.any():
        raise ValueError("No TDS training sample has tumor RNA; the neighbour bank is empty.")
    print(f"Bank: {int(with_tumor_rna.sum())} of {len(samples)} TDS training samples have tumor RNA", flush=True)
    samples = [sample for sample, labelled in zip(samples, with_tumor_rna) if labelled]
    bank_features, bank_truth = bank_features[with_tumor_rna], bank_truth[with_tumor_rna]
    bank, kept, mean, scale = standardise_bank(bank_features)
    units = [sample.pht_parent if sample.is_pht else sample.zarr_path.stem for sample in samples]
    # The tumor RNA of a unit is that of its own library when it has one, else of its first mixture.
    profile_position = {}
    for position, (sample, unit) in enumerate(zip(samples, units)):
        if unit not in profile_position or not sample.is_pht:
            profile_position[unit] = position

    out_root = PROJECT_ROOT / "results_holdout" / RESULT_NAME
    out_root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "sample": [sample.sample for sample in samples], "cohort": [sample.cohort for sample in samples],
        "fold": [sample.fold for sample in samples], "unit": units, "mixture": [sample.is_pht for sample in samples],
    }).to_csv(out_root / "bank.tsv", sep="\t", index=False)
    (out_root / "feature_set.json").write_text(json.dumps({
        "k": K_NEIGHBOURS, "n_bank_samples": len(samples), "n_bank_units": len(set(units)),
        "n_genes": int(len(genes)), "regional_features_per_gene": N_REGIONAL,
        "n_features_total": int(kept.size), "n_features_kept": int(kept.sum()),
        "n_features_dropped_not_finite_in_bank_or_constant": int((~kept).sum()),
        "distance": "root mean squared difference of bank-standardised features finite in the query",
    }, indent=2))

    zarr_dir = resolve_location("zarr_dir", args.zarr_dir)
    for dataset in args.datasets:
        paths = sorted(dataset_zarr_dir(zarr_dir, dataset).glob("*.zarr"))
        if not paths:
            raise FileNotFoundError(f"No compiled stores for {dataset} under {dataset_zarr_dir(zarr_dir, dataset)}.")
        predictions, neighbours = [], []
        for start in range(0, len(paths), SAMPLES_PER_BATCH):
            rows = load_rows(paths[start:start + SAMPLES_PER_BATCH], "scalars", labelled_only=False)
            features, _, _ = _sample_matrices(rows, genes)
            queries = (features[:, kept] - mean) / scale
            for name, query in zip(rows.sample_names, queries):
                parent = parse_condition(name).parent
                nearest = nearest_units(query, bank, units, excluded_units=(name, parent, phs_parent(parent)))
                profiles = bank_truth[[profile_position[unit] for unit, _, _, _ in nearest]]
                with np.errstate(invalid="ignore", divide="ignore"):
                    prediction = np.where(np.isfinite(profiles), profiles, 0.0).sum(axis=0) / np.isfinite(profiles).sum(axis=0)
                if not np.isfinite(prediction).any():
                    raise ValueError(f"{name}: none of its neighbours has tumor RNA for any gene.")
                predictions.append(pd.DataFrame({"sample": name, "prediction": prediction.astype(np.float64)}, index=pd.Index(genes, name="gene")))
                neighbours += [{
                    "sample": name, "rank": rank + 1, "unit": unit, "nearest_member": samples[position].sample,
                    "nearest_member_is_mixture": samples[position].is_pht, "distance": value, "n_features_used": used,
                } for rank, (unit, position, value, used) in enumerate(nearest)]
        out_dir = out_root / dataset
        out_dir.mkdir(parents=True, exist_ok=True)
        pd.concat(predictions).dropna(subset=["prediction"]).to_csv(out_dir / "predictions_tumor.tsv", sep="\t")
        pd.DataFrame(neighbours).to_csv(out_dir / "neighbours.tsv", sep="\t", index=False)
        print(f"{dataset}: {len(paths)} samples -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
