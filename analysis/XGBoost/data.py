"""Inputs for the XGBoost comparator, read from the stores, split and sources of the Proteus TDS experiment.

Two feature sets are built per (gene, sample) row:

* ``scalars``: the 27 scalar inputs of the model (TSS and gene-body region
  features plus the reference scalars);
* ``full``: the scalars plus a fixed-length summary of the remaining model
  inputs. Trees cannot use 2,000 per-base positions, so each signal track is
  averaged in ``BIN_WIDTH``-bp bins across the TSS window (fine enough to
  keep nucleosome positioning), and the sequence is summarised as the base
  composition of each bin plus ``KMER``-mer frequencies over the window.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from itertools import product
from pathlib import Path
from typing import Mapping, Optional, Sequence

import numpy as np

from proteus.data.loaders import available_cpus
from proteus.data.splits import SplitSample, load_split_samples
from proteus.data.store import (
    NUCLEOTIDE_CHANNELS, PROFILE_LENGTH, REFERENCE_SCALARS, SCALAR_FEATURES, SIGNAL_CHANNELS, open_store,
)
from proteus.paths import PROJECT_ROOT, resolve_location
from proteus.training.experiment import Experiment, load_experiment

__all__ = [
    'FEATURE_SETS', 'Rows', 'feature_names', 'load_tds', 'load_rows', 'sampling_weights', 'output_dir',
]

EXPERIMENT = 'configs/experiments/tds.yaml'
FEATURE_SETS = ('scalars', 'full')
BIN_WIDTH = 50
KMER = 3
# Genes read per block when summarising profiles (bounds memory per worker).
GENE_BLOCK = 2048


@dataclass(frozen=True)
class Rows:
    """(gene, sample) rows: ``genes[gene_index]`` and ``sample_names[sample_index]`` name each row."""
    features: np.ndarray
    truth: np.ndarray
    gene_index: np.ndarray
    sample_index: np.ndarray
    genes: np.ndarray
    sample_names: tuple[str, ...]


def feature_names(feature_set: str) -> list[str]:
    names = [f'TSS_{name}' for name in SCALAR_FEATURES] + [f'GB_{name}' for name in SCALAR_FEATURES] + list(REFERENCE_SCALARS)
    if feature_set == 'full':
        bins = range(PROFILE_LENGTH // BIN_WIDTH)
        names += [f'{channel}_bin{index}' for index in bins for channel in SIGNAL_CHANNELS]
        names += [f'{base}_bin{index}' for index in bins for base in NUCLEOTIDE_CHANNELS]
        names += [''.join(kmer) for kmer in product(NUCLEOTIDE_CHANNELS, repeat=KMER)]
    return names


def output_dir(feature_set: str) -> Path:
    return PROJECT_ROOT / 'results_training' / 'tuning_runs' / f'xgboost_{feature_set}'


def load_tds(zarr_dir: Optional[str] = None) -> tuple[Experiment, list[SplitSample]]:
    """The TDS experiment (split, sources, target sources) and its samples."""
    experiment = load_experiment(EXPERIMENT)
    samples = load_split_samples(experiment.data.splits, resolve_location('zarr_dir', zarr_dir), experiment.data.cohorts_by_source)
    return experiment, samples


def _kmer_frequencies(nucleotides: np.ndarray) -> np.ndarray:
    """Frequencies of each k-mer among the window's k-mers without unknown bases, (genes, 4**KMER)."""
    n_genes = nucleotides.shape[0]
    n_windows = PROFILE_LENGTH - KMER + 1
    known = nucleotides.sum(axis=2) == 1
    base = nucleotides.argmax(axis=2)
    code = np.zeros((n_genes, n_windows), dtype=np.int64)
    valid = np.ones((n_genes, n_windows), dtype=bool)
    for offset in range(KMER):
        code = code * len(NUCLEOTIDE_CHANNELS) + base[:, offset:offset + n_windows]
        valid &= known[:, offset:offset + n_windows]
    n_kmers = len(NUCLEOTIDE_CHANNELS) ** KMER
    flat_code = (np.arange(n_genes)[:, None] * n_kmers + code)[valid]
    counts = np.bincount(flat_code, minlength=n_genes * n_kmers).reshape(n_genes, n_kmers)
    return (counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)).astype(np.float32)


def _profile_summary(signals: np.ndarray, nucleotides: np.ndarray) -> np.ndarray:
    n_genes = signals.shape[0]
    n_bins = PROFILE_LENGTH // BIN_WIDTH
    binned_signals = signals.astype(np.float32).reshape(n_genes, n_bins, BIN_WIDTH, -1).mean(axis=2)
    base_fractions = nucleotides.reshape(n_genes, n_bins, BIN_WIDTH, -1).mean(axis=2, dtype=np.float32)
    return np.concatenate(
        [binned_signals.reshape(n_genes, -1), base_fractions.reshape(n_genes, -1), _kmer_frequencies(nucleotides)], axis=1,
    )


def _sample_rows(path: Path, feature_set: str, labelled_only: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    root = open_store(path)
    flat = root['flat']
    truth = flat['tumor_exp'][:].astype(np.float32)
    keep = np.isfinite(truth) if labelled_only else np.ones(truth.shape, dtype=bool)
    blocks = [flat['TSS_features'][:][keep], flat['GB_features'][:][keep], flat['ref_scalars'][:][keep]]
    if feature_set == 'full':
        summaries = []
        for start in range(0, len(truth), GENE_BLOCK):
            rows = keep[start:start + GENE_BLOCK]
            if rows.any():
                summaries.append(_profile_summary(
                    flat['TSS_signals'][start:start + GENE_BLOCK][rows], flat['TSS_nucleotides'][start:start + GENE_BLOCK][rows],
                ))
        blocks.append(np.concatenate(summaries, axis=0))
    features = np.concatenate(blocks, axis=1).astype(np.float32)
    genes = np.array([str(gene) for gene in root['gene_names'][:]], dtype=object)[keep]
    return features, truth[keep], genes, str(root.attrs['sample_name'])


def load_rows(paths: Sequence[Path], feature_set: str, *, labelled_only: bool) -> Rows:
    """Rows of every store in ``paths``; ``labelled_only`` keeps genes with a tumor label (training and CV)."""
    if feature_set not in FEATURE_SETS:
        raise ValueError(f'feature_set must be one of {FEATURE_SETS}, got {feature_set!r}.')
    with ProcessPoolExecutor(max_workers=min(available_cpus(), len(paths))) as pool:
        parts = list(pool.map(partial(_sample_rows, feature_set=feature_set, labelled_only=labelled_only), paths))
    genes, gene_index = np.unique(np.concatenate([part[2] for part in parts]), return_inverse=True)
    return Rows(
        features=np.concatenate([part[0] for part in parts], axis=0),
        truth=np.concatenate([part[1] for part in parts]),
        gene_index=gene_index,
        sample_index=np.repeat(np.arange(len(parts)), [len(part[1]) for part in parts]),
        genes=genes,
        sample_names=tuple(part[3] for part in parts),
    )


def sampling_weights(
    rows: Rows,
    row_subset: np.ndarray,
    samples: Sequence[SplitSample],
    tumor_variance: Mapping[str, float],
    uniform_gene_fraction: float,
    source_temperature: float,
) -> np.ndarray:
    """Row weights (mean 1) equal to how often Proteus's training sampler would draw each row.

    A gene is drawn with probability u / G + (1 - u) * V_g / sum(V); its rows
    go to source s with probability proportional to (label units of s) **
    alpha; within a source every label unit (patient, or PDX origin shared by
    a PDX and its synthetic mixtures) is equally likely, and so is each of
    the unit's samples. Weighting rows this way gives the trees the same
    expected emphasis on variable genes and on sources as the network.
    """
    gene_index = rows.gene_index[row_subset]
    sample_index = rows.sample_index[row_subset]
    variance = np.array([tumor_variance.get(str(gene), 0.0) for gene in rows.genes], dtype=np.float64)
    gene_probability = uniform_gene_fraction / len(variance) + (1.0 - uniform_gene_fraction) * variance / variance.sum()

    units = [sample.pht_parent if sample.is_pht else sample.zarr_path.stem for sample in samples]
    unit_names, unit_of_sample = np.unique(units, return_inverse=True)
    present = np.unique(sample_index)
    source_of_sample = np.array([sample.source for sample in samples], dtype=object)
    source_units = {
        source: len(np.unique(unit_of_sample[present][source_of_sample[present] == source]))
        for source in np.unique(source_of_sample[present])
    }
    total = sum(count ** source_temperature for count in source_units.values())
    # Probability of one label unit of its source: source share / units in the source.
    unit_probability = np.array([
        source_units[source] ** source_temperature / total / source_units[source] if source in source_units else 0.0
        for source in source_of_sample
    ])

    _, gene_unit, rows_per_gene_unit = np.unique(
        gene_index.astype(np.int64) * len(unit_names) + unit_of_sample[sample_index], return_inverse=True, return_counts=True,
    )
    weights = gene_probability[gene_index] * unit_probability[sample_index] / rows_per_gene_unit[gene_unit]
    return (weights / weights.mean()).astype(np.float32)
