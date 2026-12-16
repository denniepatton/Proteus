"""Split TSV parsing, cohort split construction and gene-level label statistics.

A split TSV has ``Cohort``, ``Sample`` and ``Fold`` columns. Folds 1..K are
held out in turn; ``Fold`` 0 marks training-only samples that are never held
out (e.g. PDX lines and synthetic mixtures in leave-one-cohort-out splits).
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from proteus.data.store import dataset_zarr_dir, open_store, zarr_name_for_sample, zarr_path_for_sample

__all__ = [
    'TRAIN_ONLY_FOLD', 'SplitSample', 'GeneStatistics', 'parse_pht_name', 'load_split_samples', 'held_out_folds',
    'build_cohort_splits', 'compute_gene_statistics', 'compute_source_tumor_variance',
]

TRAIN_ONLY_FOLD = 0
_PHT_RE = re.compile(r'^PHT-Fold-\d+_(.+)-(BP[^_]+)(?:_.*)?$')


@dataclass(frozen=True)
class SplitSample:
    cohort: str
    sample: str
    fold: int
    zarr_path: Path
    source: str | None
    is_pht: bool
    pht_parent: str


@dataclass(frozen=True)
class GeneStatistics:
    """Training-fold tumor label statistics.

    ``tumor_variance`` is the equal-source pooled variance that drives gene
    sampling and pooled validation weights; ``source_tumor_variance`` holds
    the per-source variances that weight per-source GVW metrics; and
    ``source_tumor_labels`` (genes x samples per source) holds the labels
    themselves, from which the gene-climatology reference forecast is built.
    """
    tumor_variance: dict[str, float]
    background_variance: dict[str, float]
    source_tumor_variance: dict[str, dict[str, float]]
    source_tumor_labels: dict[str, pd.DataFrame]


def parse_pht_name(sample: str) -> tuple[str, str] | None:
    match = _PHT_RE.match(str(sample))
    if match is None:
        return None
    return match.group(1), match.group(2)


def _invert_source_groups(source_groups: dict[str, list[str]]) -> dict[str, str]:
    cohort_to_source: dict[str, str] = {}
    for source, cohorts in source_groups.items():
        for cohort in cohorts:
            cohort_to_source[cohort] = source
    return cohort_to_source


def load_split_samples(tsv: Path, zarr_dir: Path, source_groups: dict[str, list[str]]) -> list[SplitSample]:
    cohort_to_source = _invert_source_groups(source_groups)
    rows: list[dict[str, str]] = []
    with open(tsv, newline='') as handle:
        reader = csv.DictReader(handle, delimiter='\t')
        required = {'Cohort', 'Sample', 'Fold'}
        if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
            raise ValueError(f'TSV must have columns {sorted(required)}. Found: {reader.fieldnames}')
        for row in reader:
            rows.append({key: str(value) for key, value in row.items()})

    pdx_sample_to_cohort: dict[str, str] = {}
    for row in rows:
        cohort = row['Cohort'].strip()
        sample = row['Sample'].strip()
        if cohort in cohort_to_source:
            pdx_sample_to_cohort[zarr_name_for_sample(sample, cohort)] = cohort

    missing: list[str] = []
    samples: list[SplitSample] = []
    for row in rows:
        cohort = row['Cohort'].strip()
        sample = row['Sample'].strip()
        fold = int(row['Fold'])
        if fold < TRAIN_ONLY_FOLD:
            raise ValueError(f'{tsv}: sample {sample!r} has negative Fold {fold}; use {TRAIN_ONLY_FOLD} for training-only samples.')
        path = zarr_path_for_sample(sample, cohort, Path(zarr_dir))
        if not path.is_dir():
            bare = zarr_name_for_sample(sample, cohort)
            missing.append(f'  {cohort}/zarr_files/{bare}.zarr  (Fold={fold}, TSV sample={sample})')
            continue

        pht_parts = parse_pht_name(sample)
        is_pht = pht_parts is not None
        pht_parent = pht_parts[0] if pht_parts else ''
        if cohort == 'PHT':
            if pht_parts is None:
                raise ValueError(f"Could not parse PDX name from PHT sample: '{sample}'. Expected PHT-Fold-X_<PDX_NAME>-BP...")
            parent_cohort = pdx_sample_to_cohort.get(pht_parent)
            if parent_cohort is None:
                raise ValueError(
                    f"PHT sample '{sample}' has PDX name '{pht_parent}' that does not match any known PDX sample. "
                    f'Known: {sorted(pdx_sample_to_cohort)}'
                )
            source = cohort_to_source[parent_cohort]
        else:
            source = cohort_to_source.get(cohort)
        samples.append(SplitSample(cohort, sample, fold, path, source, is_pht, pht_parent))

    if missing:
        raise FileNotFoundError(f'Missing {len(missing)} Zarr store(s) under {zarr_dir}:\n' + '\n'.join(missing))
    return samples


def held_out_folds(samples: Sequence[SplitSample]) -> list[int]:
    """Folds that are held out in turn (every fold except the training-only fold)."""
    return sorted({sample.fold for sample in samples if sample.fold != TRAIN_ONLY_FOLD})


def _has_label(path: Path) -> bool:
    flat = open_store(path)['flat']
    return bool(np.isfinite(flat['tumor_exp'][:]).any() or np.isfinite(flat['background_exp'][:]).any())


def _labelled_split_names(zarr_dir: Path, cohort: str) -> list[str]:
    """Split-TSV sample names of a cohort's compiled stores that carry tumor or background labels."""
    store_dir = dataset_zarr_dir(Path(zarr_dir), cohort)
    names: list[str] = []
    for path in sorted(store_dir.glob('*.zarr')):
        if not _has_label(path):
            continue
        name = path.name.removesuffix('.zarr')
        # load_split_samples strips a leading '<cohort>_' from TSV names, so a
        # store whose own name carries that prefix needs it written twice.
        names.append(name if zarr_path_for_sample(name, cohort, Path(zarr_dir)) == path else f'{cohort}_{name}')
    if not names:
        raise ValueError(f'No labelled Zarr stores for cohort {cohort!r} under {store_dir}.')
    return names


def build_cohort_splits(zarr_dir: Path, held_out_cohorts: Sequence[str], train_only_cohorts: Sequence[str]) -> pd.DataFrame:
    """Leave-one-cohort-out split table over every labelled store of the given cohorts.

    Held-out cohorts get folds 1..K in the given order; training-only cohorts
    get ``TRAIN_ONLY_FOLD``.
    """
    overlap = sorted(set(held_out_cohorts) & set(train_only_cohorts))
    if overlap:
        raise ValueError(f'Cohorts {overlap} cannot be both held out and training-only.')
    rows: list[tuple[str, str, int]] = []
    for fold, cohort in enumerate(held_out_cohorts, start=1):
        rows += [(cohort, name, fold) for name in _labelled_split_names(zarr_dir, cohort)]
    for cohort in train_only_cohorts:
        rows += [(cohort, name, TRAIN_ONLY_FOLD) for name in _labelled_split_names(zarr_dir, cohort)]
    return pd.DataFrame(rows, columns=['Cohort', 'Sample', 'Fold'])


def _tumor_labels(path: Path) -> pd.Series:
    root = open_store(path)
    return pd.Series(root['flat']['tumor_exp'][:], index=[str(gene) for gene in root['gene_names'][:]], dtype=np.float64)


def _equal_source_variance(labels_by_source: dict[str, pd.DataFrame]) -> dict[str, float]:
    """Variance of the equal-weight mixture of the per-source label distributions.

    For gene g and the sources S_g holding at least two finite labels of g,
    mu_g = mean_s mu_gs and V_g = mean_s [sigma^2_gs + (mu_gs - mu_g)^2] (law of
    total variance with equal source weights, population variances). Between-
    source differences such as lineage markers still count as variability,
    but a cohort's sample count does not decide which genes are variable.
    Genes without an eligible source get 0.
    """
    counts = pd.concat({source: labels.count(axis=1) for source, labels in labels_by_source.items()}, axis=1)
    means = pd.concat({source: labels.mean(axis=1) for source, labels in labels_by_source.items()}, axis=1)
    variances = pd.concat({source: labels.var(axis=1, ddof=0) for source, labels in labels_by_source.items()}, axis=1)
    eligible = counts >= 2
    means, variances = means.where(eligible), variances.where(eligible)
    grand_mean = means.mean(axis=1)
    pooled = (variances + means.sub(grand_mean, axis=0) ** 2).mean(axis=1)
    return {str(gene): float(value) for gene, value in pooled.fillna(0.0).items()}


def _variance_from_expression_table(path: Path) -> dict[str, float]:
    """Per-gene population variance across the columns of a gene x sample expression TSV."""
    table = pd.read_csv(path, sep='\t', index_col=0)
    values = table.to_numpy(dtype=np.float64)
    finite = np.isfinite(values)
    counts = finite.sum(axis=1)
    sums = np.where(finite, values, 0.0).sum(axis=1)
    squares = np.where(finite, values * values, 0.0).sum(axis=1)
    variance: dict[str, float] = {}
    for gene, n, total, total_sq in zip(table.index.astype(str), counts, sums, squares):
        if n == 0:
            continue
        if n < 2:
            variance[gene] = 0.0
            continue
        mean = total / n
        variance[gene] = float(max(0.0, total_sq / n - mean * mean))
    return variance


def _source_tumor_labels(samples: Sequence[SplitSample]) -> dict[str, pd.DataFrame]:
    """Per-source genes x samples tumor labels of non-PHT samples (PHT tumor
    labels duplicate their parent PDX). Sources whose samples carry no tumor
    labels, such as healthy-donor cohorts with background labels only, are omitted."""
    source_samples: dict[str, list[SplitSample]] = {}
    for sample in samples:
        if sample.is_pht or sample.source is None:
            continue
        source_samples.setdefault(sample.source, []).append(sample)

    labels_by_source: dict[str, pd.DataFrame] = {}
    print('Reading per-source tumor labels...')
    for source in sorted(source_samples):
        members = source_samples[source]
        labels = pd.concat({sample.sample: _tumor_labels(sample.zarr_path) for sample in members}, axis=1)
        if not np.isfinite(labels.to_numpy()).any():
            print(f'  Source "{source}": no tumor labels in {len(members)} samples (background-only source)')
            continue
        variances = labels.var(axis=1, ddof=0)
        print(f'  Source "{source}": {labels.notna().any(axis=1).sum()} genes, variance range '
              f'[{variances.min():.3f}, {variances.max():.3f}], {len(members)} samples')
        labels_by_source[source] = labels
    return labels_by_source


def _source_variances(labels_by_source: dict[str, pd.DataFrame]) -> dict[str, dict[str, float]]:
    """Per-source population variance per gene; genes with fewer than two labels get 0."""
    variances: dict[str, dict[str, float]] = {}
    for source, labels in labels_by_source.items():
        variance = labels.var(axis=1, ddof=0).where(labels.count(axis=1) >= 2).fillna(0.0)
        variances[source] = {str(gene): float(value) for gene, value in variance.items()}
    return variances


def compute_source_tumor_variance(samples: Sequence[SplitSample]) -> dict[str, dict[str, float]]:
    """Per-source, per-gene population variance of non-PHT tumor labels."""
    return _source_variances(_source_tumor_labels(samples))


def compute_gene_statistics(train_samples: Sequence[SplitSample], background_expression: Path) -> GeneStatistics:
    """Gene statistics of the training folds for sampling, evaluation weights and the climatology reference.

    Background variance comes from the healthy-donor RNA-seq table itself:
    every PHT background label is a copy of one donor's profile, so donors are
    counted once rather than once per mixture.
    """
    labels_by_source = _source_tumor_labels(train_samples)
    if not labels_by_source:
        raise ValueError('No training source carries tumor labels; tumor gene statistics are undefined.')
    return GeneStatistics(
        tumor_variance=_equal_source_variance(labels_by_source),
        background_variance=_variance_from_expression_table(background_expression),
        source_tumor_variance=_source_variances(labels_by_source),
        source_tumor_labels=labels_by_source,
    )
