"""Zarr store schema, paths, writing, and validation."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
import zarr
from numcodecs import Blosc, VLenUTF8

__all__ = [
    'PROFILE_LENGTH', 'SIGNAL_CHANNELS', 'NUCLEOTIDE_CHANNELS', 'TRITON_SCALAR_FEATURES', 'SCALAR_FEATURES',
    'RELATIVE_DEPTH_FEATURE', 'REFERENCE_SCALARS',
    'dataset_zarr_dir', 'zarr_name_for_sample', 'zarr_path_for_sample', 'open_store', 'feature_name_problems',
    'SIGNAL_ENCODING', 'encode_signal_profile', 'signal_contract_problems', 'write_store', 'verify_store', 'verify_dataset',
]

PROFILE_LENGTH = 2000
# Feature order is part of the model contract: stores record these lists as
# attributes and every reader rejects a store whose recorded order differs.
# The first eight signal channels are Triton's per-position tracks; the last
# marks positions without fragment-length statistics (see SIGNAL_ENCODING).
SIGNAL_CHANNELS = [
    'depth',
    'frag_end_5p_density',
    'frag_end_3p_density',
    'pn_signal',
    'short_fragment_depth',
    'long_fragment_depth',
    'fl_gini_delta',
    'pn_peaks',
    'fl_unavailable',
]
NUCLEOTIDE_CHANNELS = ['A', 'C', 'G', 'T']
# Region-level scalars read from Triton's feature table, per TSS window and gene body.
TRITON_SCALAR_FEATURES = [
    'fl-mean',
    'fl-stdev',
    'fl-skew',
    'fl-kurtosis',
    'fl-subnucleosomal-ratio',
    'fl-entropy',
    'fl-gini-simpson',
    'pn-compaction-score',
    'pn-mean-spacing',
    'pn-mean-amplitude',
    'mean-region-depth',
]
# Stored scalars: the Triton features plus the region depth relative to the
# sample's other regions (log depth z-scored across genes). Raw log depth
# tells the model how much evidence a region holds; relative depth
# approximates its copy-number and dosage state, which raw depth confounds
# with sequencing depth and the flank-normalised depth track cancels.
RELATIVE_DEPTH_FEATURE = 'relative-region-depth'
SCALAR_FEATURES = TRITON_SCALAR_FEATURES + [RELATIVE_DEPTH_FEATURE]
REFERENCE_SCALARS = ['NumExons', 'transcript_length', 'mRNA_size']
FEATURE_NAME_ATTRS = {
    'signal_channels': SIGNAL_CHANNELS,
    'nucleotide_channels': NUCLEOTIDE_CHANNELS,
    'tss_features': SCALAR_FEATURES,
    'gb_features': SCALAR_FEATURES,
    'reference_scalars': REFERENCE_SCALARS,
}
SIGNAL_COUNT = len(SIGNAL_CHANNELS)
NUCLEOTIDE_COUNT = len(NUCLEOTIDE_CHANNELS)
SCALAR_FEATURE_COUNT = len(SCALAR_FEATURES)
REFERENCE_SCALAR_COUNT = len(REFERENCE_SCALARS)

COMPRESSOR = Blosc(cname='zstd', clevel=3, shuffle=Blosc.BITSHUFFLE)
# Stored encoding of each Triton track: (value where undefined, lower clip, upper clip).
# Ratios retain the window's level relative to its flanks (1 = flank level);
# Gini retains its difference from the flank median (0 = flank level).
# Sparse endpoints can legitimately exceed 10 at low depth. Their ceiling
# prevents overflow when preloading as float16, rather than rejecting outliers.
SIGNAL_ENCODING: dict[str, tuple[float, float, float]] = {
    'depth': (1.0, 0.0, 10.0),
    'frag_end_5p_density': (1.0, 0.0, float(np.finfo(np.float16).max)),
    'frag_end_3p_density': (1.0, 0.0, float(np.finfo(np.float16).max)),
    'pn_signal': (1.0, -10.0, 10.0),
    'short_fragment_depth': (1.0, 0.0, 10.0),
    'long_fragment_depth': (1.0, 0.0, 10.0),
    'fl_gini_delta': (0.0, -10.0, 10.0),
    'pn_peaks': (0.0, -1.0, 1.0),
}
# Gini is undefined below Triton's effective-coverage threshold or without a flank reference.
FRAGMENT_LENGTH_TRACKS = ('fl_gini_delta',)
FLAT_ARRAYS = (
    'TSS_signals',
    'TSS_nucleotides',
    'TSS_features',
    'GB_features',
    'ref_scalars',
    'TFX_label',
    'tumor_exp',
    'background_exp',
    'gene_weight',
)
TRAINING_ARRAYS = (
    'TSS_signals',
    'TSS_nucleotides',
    'TSS_features',
    'GB_features',
    'ref_scalars',
    'gene_weight',
)


def dataset_zarr_dir(zarr_dir: Path, dataset: str) -> Path:
    return Path(zarr_dir) / dataset / 'zarr_files'


def zarr_name_for_sample(sample: str, cohort: str) -> str:
    prefix = f'{cohort}_'
    if sample.startswith(prefix):
        return sample[len(prefix):]
    return sample


def zarr_path_for_sample(sample: str, cohort: str, zarr_dir: Path) -> Path:
    return dataset_zarr_dir(Path(zarr_dir), cohort) / f'{zarr_name_for_sample(sample, cohort)}.zarr'


def feature_name_problems(root: zarr.Group) -> list[str]:
    """Differences between the store's recorded feature order and the current schema."""
    problems: list[str] = []
    for attr, names in FEATURE_NAME_ATTRS.items():
        recorded = root.attrs.get(attr)
        if recorded is None:
            problems.append(f'missing feature-name attr {attr!r}')
        elif list(recorded) != list(names):
            problems.append(f'{attr} {list(recorded)} != expected {list(names)}')
    return problems


def open_store(path: Path) -> zarr.Group:
    """Open a store for reading, refusing stores whose feature order is unknown or different."""
    root = zarr.open(str(path), mode='r')
    problems = feature_name_problems(root)
    if problems:
        raise ValueError(
            f'{path} does not match the current feature schema ({"; ".join(problems)}). '
            'Recompile it with `python -m proteus compile`.'
        )
    return root


def write_store(
    path: Path,
    *,
    sample: str,
    gene_names: list[str],
    arrays: Mapping[str, np.ndarray],
    tfx: float,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        shutil.rmtree(path)

    n_genes = len(gene_names)
    root = zarr.open_group(str(path), mode='w')
    root.attrs['sample_name'] = sample
    root.attrs['n_genes'] = n_genes
    root.attrs['tfx'] = tfx
    for attr, names in FEATURE_NAME_ATTRS.items():
        root.attrs[attr] = list(names)
    root.create_dataset(
        'gene_names',
        data=np.array(gene_names, dtype=object),
        dtype=object,
        object_codec=VLenUTF8(),
        compressor=COMPRESSOR,
    )
    flat = root.create_group('flat')
    chunk_genes_large = int(min(256, n_genes))
    chunk_genes_small = int(min(1024, n_genes))
    flat.create_dataset('TSS_signals', data=arrays['TSS_signals'], chunks=(chunk_genes_large, PROFILE_LENGTH, SIGNAL_COUNT), compressor=COMPRESSOR)
    flat.create_dataset('TSS_nucleotides', data=arrays['TSS_nucleotides'], chunks=(chunk_genes_large, PROFILE_LENGTH, NUCLEOTIDE_COUNT), compressor=COMPRESSOR)
    flat.create_dataset('TSS_features', data=arrays['TSS_features'], chunks=(chunk_genes_small, SCALAR_FEATURE_COUNT), compressor=COMPRESSOR)
    flat.create_dataset('GB_features', data=arrays['GB_features'], chunks=(chunk_genes_small, SCALAR_FEATURE_COUNT), compressor=COMPRESSOR)
    flat.create_dataset('ref_scalars', data=arrays['ref_scalars'], chunks=(chunk_genes_small, REFERENCE_SCALAR_COUNT), compressor=COMPRESSOR)
    flat.create_dataset('TFX_label', data=arrays['TFX_label'], chunks=(chunk_genes_small,), compressor=COMPRESSOR)
    flat.create_dataset('tumor_exp', data=arrays['tumor_exp'], chunks=(chunk_genes_small,), compressor=COMPRESSOR)
    flat.create_dataset('background_exp', data=arrays['background_exp'], chunks=(chunk_genes_small,), compressor=COMPRESSOR)
    flat.create_dataset('gene_weight', data=np.ones((n_genes,), dtype=np.float32), chunks=(chunk_genes_small,), compressor=COMPRESSOR)


def encode_signal_profile(tracks: np.ndarray) -> np.ndarray:
    """Encode Triton's (PROFILE_LENGTH, 8) per-position tracks as the stored (PROFILE_LENGTH, 9) signals.

    NaN becomes the track's neutral reference and every track is clipped to
    its SIGNAL_ENCODING range (infinite values clip to the bound); the last
    channel flags positions without fragment-length statistics.
    """
    encoded = np.empty((tracks.shape[0], SIGNAL_COUNT), dtype=np.float32)
    for index, name in enumerate(SIGNAL_CHANNELS[:-1]):
        fill, low, high = SIGNAL_ENCODING[name]
        column = tracks[:, index].astype(np.float32)
        encoded[:, index] = np.clip(np.where(np.isnan(column), fill, column), low, high)
    fl_indices = [SIGNAL_CHANNELS.index(name) for name in FRAGMENT_LENGTH_TRACKS]
    encoded[:, -1] = np.isnan(tracks[:, fl_indices]).any(axis=1)
    return encoded


def signal_contract_problems(signals: np.ndarray) -> list[str]:
    """Departures of a (..., SIGNAL_COUNT) TSS_signals array from the stored encoding."""
    problems: list[str] = []
    if not np.isfinite(signals).all():
        problems.append('TSS_signals contains NaN or Inf')
    for index, name in enumerate(SIGNAL_CHANNELS[:-1]):
        _, low, high = SIGNAL_ENCODING[name]
        values = signals[..., index]
        count = int(np.count_nonzero((values < low) | (values > high)))
        if count:
            problems.append(f'TSS_signals channel {name!r} has {count} values outside [{low:g}, {high:g}]')
    mask = signals[..., -1]
    if np.count_nonzero((mask != 0.0) & (mask != 1.0)):
        problems.append(f'TSS_signals channel {SIGNAL_CHANNELS[-1]!r} is not binary')
    return problems


def verify_store(path: Path) -> list[str]:
    """Schema and finiteness problems of one store (empty when valid).

    Expression labels and TFX may be NaN: NaN encodes a missing label.
    """
    problems: list[str] = []
    try:
        root = zarr.open(str(path), mode='r')
    except (OSError, zarr.errors.PathNotFoundError, ValueError) as exc:
        return [f'cannot open store: {exc}']

    for attr in ('sample_name', 'n_genes', 'tfx'):
        if attr not in root.attrs:
            problems.append(f'missing root attr {attr!r}')
    problems.extend(feature_name_problems(root))
    if 'gene_names' not in root:
        problems.append("missing root array 'gene_names'")
        n_genes = int(root.attrs.get('n_genes', 0))
    else:
        n_genes = len(root['gene_names'])
        attr_n_genes = int(root.attrs.get('n_genes', n_genes))
        if n_genes != attr_n_genes:
            problems.append(f"gene_names length {n_genes} != attr n_genes {attr_n_genes}")
    if 'flat' not in root:
        problems.append("missing group 'flat'")
        return problems

    flat = root['flat']
    expected_shapes = {
        'TSS_signals': (n_genes, PROFILE_LENGTH, SIGNAL_COUNT),
        'TSS_nucleotides': (n_genes, PROFILE_LENGTH, NUCLEOTIDE_COUNT),
        'TSS_features': (n_genes, SCALAR_FEATURE_COUNT),
        'GB_features': (n_genes, SCALAR_FEATURE_COUNT),
        'ref_scalars': (n_genes, REFERENCE_SCALAR_COUNT),
        'TFX_label': (n_genes,),
        'tumor_exp': (n_genes,),
        'background_exp': (n_genes,),
        'gene_weight': (n_genes,),
    }
    for name in FLAT_ARRAYS:
        if name not in flat:
            problems.append(f"missing flat array '{name}'")
            continue
        if tuple(flat[name].shape) != expected_shapes[name]:
            problems.append(f"{name} shape {tuple(flat[name].shape)} != {expected_shapes[name]}")

    for name in TRAINING_ARRAYS:
        if name not in flat:
            continue
        values = flat[name][:]
        if name == 'TSS_signals':
            problems.extend(signal_contract_problems(values))
        elif np.isnan(values).any() or np.isinf(values).any():
            problems.append(f"{name} contains NaN or Inf")
    return problems


def verify_dataset(directory: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(Path(directory).iterdir()):
        if path.name.endswith('.zarr'):
            problems = verify_store(path)
            rows.append({'file': path.name, 'valid': len(problems) == 0, 'problems': problems})
    return pd.DataFrame(rows, columns=['file', 'valid', 'problems'])
