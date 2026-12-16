"""Compile upstream profile outputs into Proteus per-sample Zarr stores."""

from __future__ import annotations

import json
import shutil
import warnings
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from multiprocessing import Pool
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yaml
import zarr

from proteus.data import store
from proteus.data.store import (
    NUCLEOTIDE_CHANNELS,
    PROFILE_LENGTH,
    REFERENCE_SCALARS,
    SCALAR_FEATURES,
    SIGNAL_CHANNELS,
    TRITON_SCALAR_FEATURES,
    encode_signal_profile,
)
from proteus.paths import DATASETS_DIR

__all__ = [
    'DatasetConfig', 'load_dataset_config', 'list_datasets', 'compile_dataset',
    'LOG_ONLY_FEATURES', 'LOG_TRANSFORM_FEATURES', 'MAX_FEATURE_NAN_FRACTION',
]

# Heavy-tailed positive features are log1p-transformed before the per-sample
# z-score. Region depth is stored twice: on its raw log1p scale (not
# z-scored) and, as RELATIVE_DEPTH_FEATURE, z-scored like the other features.
LOG_ONLY_FEATURES = ['mean-region-depth']
LOG_TRANSFORM_FEATURES = ['pn-mean-spacing', 'pn-mean-amplitude']
# Genes missing more than this fraction of their raw TSS features are excluded.
MAX_FEATURE_NAN_FRACTION = 0.5


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    tss_dir: str
    gb_dir: str
    tfx_file: Optional[str]
    tumor_exp_file: Optional[str]
    background_exp_file: Optional[str]


def load_dataset_config(name_or_path: str) -> DatasetConfig:
    path = Path(name_or_path)
    if not path.suffix:
        path = DATASETS_DIR / f'{name_or_path}.yaml'
    if not path.exists():
        raise FileNotFoundError(f'Dataset config not found: {path}')
    with open(path) as handle:
        document = yaml.safe_load(handle) or {}
    if not isinstance(document, dict):
        raise ValueError(f'{path} must contain a mapping.')
    allowed = {'name', 'tss_dir', 'gb_dir', 'labels'}
    unknown = sorted(set(document) - allowed)
    if unknown:
        raise ValueError(f'{path} has unknown keys {unknown}; allowed: {sorted(allowed)}.')
    for key in ('name', 'tss_dir', 'gb_dir'):
        if key not in document:
            raise ValueError(f'{path} missing required field: {key}')
    labels = document.get('labels') or {}
    if not isinstance(labels, dict):
        raise ValueError(f'{path} field labels must be a mapping.')
    label_allowed = {'tfx', 'tumor_exp', 'background_exp'}
    label_unknown = sorted(set(labels) - label_allowed)
    if label_unknown:
        raise ValueError(f'{path} has unknown label keys {label_unknown}; allowed: {sorted(label_allowed)}.')
    return DatasetConfig(
        name=str(document['name']),
        tss_dir=str(document['tss_dir']),
        gb_dir=str(document['gb_dir']),
        tfx_file=labels.get('tfx'),
        tumor_exp_file=labels.get('tumor_exp'),
        background_exp_file=labels.get('background_exp'),
    )


def list_datasets() -> list[str]:
    return sorted(path.stem for path in DATASETS_DIR.glob('*.yaml'))


def _discover_samples(profile_dir: Path) -> list[str]:
    """Sample folders containing a signal-profile or feature file, sorted by name."""
    if not profile_dir.is_dir():
        raise FileNotFoundError(f'Profile directory not found: {profile_dir}')
    samples: list[str] = []
    for item in sorted(profile_dir.iterdir()):
        if not item.is_dir() or item.name.startswith('.'):
            continue
        signal_file = item / f'{item.name}_TritonSignalProfiles.npz'
        features_file = item / f'{item.name}_TritonFeatures.tsv'
        if signal_file.exists() or features_file.exists():
            samples.append(item.name)
    return samples


def _load_signal_profiles(sample_dir: Path, sample: str) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    signal_file = sample_dir / f'{sample}_TritonSignalProfiles.npz'
    if not signal_file.exists():
        return {}, {}
    signals_dict: dict[str, np.ndarray] = {}
    nucleotides_dict: dict[str, np.ndarray] = {}
    with np.load(signal_file, allow_pickle=True) as data:
        for gene in data.files:
            raw_data = data[gene]
            if raw_data.size == 0:
                continue
            if raw_data.shape == (12, PROFILE_LENGTH):
                raw_data = raw_data.T
            elif raw_data.shape != (PROFILE_LENGTH, 12):
                raise ValueError(
                    f'Unexpected signal shape for gene {gene}: {raw_data.shape}. '
                    f'Expected ({PROFILE_LENGTH}, 12) or (12, {PROFILE_LENGTH}).'
                )
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                nucleotides = np.nan_to_num(raw_data[:, 8:12], nan=0.0, posinf=0.0, neginf=0.0).astype(np.uint8)
            signals_dict[gene] = encode_signal_profile(raw_data[:, :len(SIGNAL_CHANNELS) - 1])
            nucleotides_dict[gene] = nucleotides
    return signals_dict, nucleotides_dict


def _load_features(sample_dir: Path, sample: str) -> dict[str, np.ndarray]:
    features_file = sample_dir / f'{sample}_TritonFeatures.tsv'
    if not features_file.exists():
        return {}
    frame = pd.read_csv(features_file, sep='\t')
    legacy_columns = sorted({'central-entropy', 'window-entropy'} & set(frame.columns))
    if legacy_columns:
        raise ValueError(
            f'{features_file} contains legacy Triton columns {legacy_columns}. '
            'Regenerate both TSS and gene-body outputs with the updated Triton before compiling.'
        )
    missing_columns = sorted(set(TRITON_SCALAR_FEATURES) - set(frame.columns))
    if missing_columns:
        raise ValueError(f'{features_file} lacks feature columns {missing_columns}.')
    return dict(zip(frame['site'], frame[TRITON_SCALAR_FEATURES].to_numpy(dtype=np.float32)))


def _transform_features(features_dict: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Raw Triton scalars (TRITON_SCALAR_FEATURES order) to stored scalars (SCALAR_FEATURES order)."""
    if not features_dict:
        return features_dict
    genes = list(features_dict.keys())
    matrix = np.stack([features_dict[gene] for gene in genes])
    feature_indices = {feature: index for index, feature in enumerate(TRITON_SCALAR_FEATURES)}

    # Excess kurtosis can be negative; signed log1p preserves it while compressing the positive tail.
    kurtosis_index = feature_indices['fl-kurtosis']
    kurtosis = matrix[:, kurtosis_index]
    matrix[:, kurtosis_index] = np.sign(kurtosis) * np.log1p(np.abs(kurtosis))

    for feature in LOG_ONLY_FEATURES + LOG_TRANSFORM_FEATURES:
        index = feature_indices[feature]
        column = matrix[:, index].copy()
        transformed = np.full_like(column, np.nan)
        valid = column > 0
        transformed[valid] = np.log1p(column[valid])
        matrix[:, index] = transformed

    depth_index = feature_indices['mean-region-depth']
    matrix = np.concatenate([matrix, matrix[:, depth_index:depth_index + 1]], axis=1)

    for column_index, feature in enumerate(SCALAR_FEATURES):
        if feature in LOG_ONLY_FEATURES:
            continue
        column = matrix[:, column_index]
        column_mean = np.nanmean(column)
        column_std = np.nanstd(column)
        if column_std > 0:
            matrix[:, column_index] = (column - column_mean) / column_std
        else:
            matrix[:, column_index] = 0.0

    for column_index in range(matrix.shape[1]):
        column = matrix[:, column_index]
        missing = np.isnan(column)
        if missing.any():
            column_mean = np.nanmean(column)
            if np.isnan(column_mean):
                column_mean = 0.0
            column[missing] = column_mean
            matrix[:, column_index] = column

    matrix = np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)
    return {gene: matrix[index].astype(np.float32) for index, gene in enumerate(genes)}


def _process_label(path: Optional[Path], sample: str) -> dict[str, float]:
    if path is None:
        return {}
    frame = pd.read_csv(path, sep='\t', index_col=0)
    sample_column = sample
    if sample_column not in frame.columns:
        matches = [column for column in frame.columns if sample in column or column in sample]
        if len(matches) == 1:
            sample_column = matches[0]
        else:
            return {}
    frame = frame[[sample_column]].apply(lambda values: pd.to_numeric(values, errors='coerce'))
    return frame[sample_column].to_dict()


def _process_reference(path: Path) -> dict[str, np.ndarray]:
    frame = pd.read_csv(path, sep='\t')
    frame[REFERENCE_SCALARS] = frame[REFERENCE_SCALARS].apply(lambda values: pd.to_numeric(values, errors='coerce'))
    frame[REFERENCE_SCALARS] = frame[REFERENCE_SCALARS].apply(lambda values: np.log(values))
    column_std = frame[REFERENCE_SCALARS].std()
    column_mean = frame[REFERENCE_SCALARS].mean()
    frame[REFERENCE_SCALARS] = (frame[REFERENCE_SCALARS] - column_mean) / column_std
    return {
        row['symbol']: np.array(row[REFERENCE_SCALARS].values, dtype=np.float32)
        for _, row in frame.iterrows()
    }


def _resolve_tfx(tfx_path: Optional[Path], sample: str) -> tuple[float, Optional[str]]:
    """TFX for ``sample`` (NaN without a TFX file) and a skip reason when the sample is absent."""
    if tfx_path is None:
        return float('nan'), None
    frame = pd.read_csv(tfx_path, sep='\t', index_col='sample')
    if sample in frame.index:
        return float(frame.at[sample, 'tfx']), None
    matches = [index_value for index_value in frame.index if sample in index_value or index_value in sample]
    if len(matches) > 1:
        raise ValueError(f'Sample {sample!r} matches several TFX entries in {tfx_path}: {matches}.')
    if matches:
        return float(frame.at[matches[0], 'tfx']), None
    return float('nan'), 'Not in TFX file'


def _validate_genes(
    tss_signals: dict[str, np.ndarray],
    tss_nucleotides: dict[str, np.ndarray],
    raw_tss_features: dict[str, np.ndarray],
    reference_data: dict[str, np.ndarray],
) -> tuple[list[str], dict[str, int]]:
    """Genes with complete profiles, reference scalars, and mostly observed raw TSS features.

    Missingness is judged on the raw features: after transformation every NaN
    has been imputed, so the threshold would never apply.
    """
    excluded = {'no_signals': 0, 'no_features': 0, 'high_nan': 0, 'no_ref': 0}
    valid_genes: list[str] = []
    for gene in tss_signals:
        if tss_signals[gene].shape != (PROFILE_LENGTH, len(SIGNAL_CHANNELS)):
            excluded['no_signals'] += 1
            continue
        if gene not in tss_nucleotides or tss_nucleotides[gene].shape != (PROFILE_LENGTH, len(NUCLEOTIDE_CHANNELS)):
            excluded['no_signals'] += 1
            continue
        if gene not in raw_tss_features:
            excluded['no_features'] += 1
            continue
        if np.isnan(raw_tss_features[gene]).mean() > MAX_FEATURE_NAN_FRACTION:
            excluded['high_nan'] += 1
            continue
        if gene not in reference_data:
            excluded['no_ref'] += 1
            continue
        valid_genes.append(gene)
    valid_genes.sort()
    return valid_genes, excluded


def _build_arrays(
    valid_genes: list[str],
    tss_signals: dict[str, np.ndarray],
    tss_nucleotides: dict[str, np.ndarray],
    tss_features: dict[str, np.ndarray],
    gb_features: dict[str, np.ndarray],
    reference_data: dict[str, np.ndarray],
    tumor_exp_data: dict[str, float],
    background_exp_data: dict[str, float],
    tfx: float,
) -> dict[str, np.ndarray]:
    n_genes = len(valid_genes)
    arrays = {
        'TSS_signals': np.zeros((n_genes, PROFILE_LENGTH, len(SIGNAL_CHANNELS)), dtype=np.float32),
        'TSS_nucleotides': np.zeros((n_genes, PROFILE_LENGTH, len(NUCLEOTIDE_CHANNELS)), dtype=np.uint8),
        'TSS_features': np.zeros((n_genes, len(SCALAR_FEATURES)), dtype=np.float32),
        'GB_features': np.zeros((n_genes, len(SCALAR_FEATURES)), dtype=np.float32),
        'ref_scalars': np.zeros((n_genes, len(REFERENCE_SCALARS)), dtype=np.float32),
        'TFX_label': np.full((n_genes,), tfx, dtype=np.float32),
        'tumor_exp': np.full((n_genes,), np.nan, dtype=np.float32),
        'background_exp': np.full((n_genes,), np.nan, dtype=np.float32),
    }
    gb_mean = None
    valid_gene_set = set(valid_genes)
    gb_values = [gb_features[gene] for gene in gb_features if gene in valid_gene_set]
    if gb_values:
        gb_mean = np.nan_to_num(np.nanmean(gb_values, axis=0), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    for index, gene in enumerate(valid_genes):
        arrays['TSS_signals'][index] = tss_signals[gene]
        arrays['TSS_nucleotides'][index] = tss_nucleotides[gene]
        arrays['TSS_features'][index] = tss_features[gene]
        if gene in gb_features:
            arrays['GB_features'][index] = gb_features[gene]
        elif gb_mean is not None:
            arrays['GB_features'][index] = gb_mean
        arrays['ref_scalars'][index] = reference_data[gene]
        if gene in tumor_exp_data:
            arrays['tumor_exp'][index] = tumor_exp_data[gene]
        if gene in background_exp_data:
            arrays['background_exp'][index] = background_exp_data[gene]
    for key in ('TSS_features', 'GB_features', 'ref_scalars'):
        arrays[key] = np.nan_to_num(arrays[key], nan=0.0, posinf=0.0, neginf=0.0)
    return arrays


def _existing_store_problems(zarr_path: Path) -> list[str]:
    """Reasons an existing store cannot be reused (unreadable, incomplete, or an older feature schema)."""
    try:
        root = zarr.open(str(zarr_path), mode='r')
    except (OSError, zarr.errors.PathNotFoundError) as exc:
        return [f'cannot open store: {exc}']
    problems = store.feature_name_problems(root)
    if 'gene_names' not in root or 'flat' not in root or 'TSS_signals' not in root['flat']:
        problems.append('incomplete store')
    return problems


def _process_sample(
    sample: str,
    *,
    tss_dir: Path,
    gb_dir: Path,
    reference_path: Path,
    tfx_path: Optional[Path],
    tumor_exp_path: Optional[Path],
    background_exp_path: Optional[Path],
    out_dir: Path,
    overwrite: bool,
) -> tuple[Optional[str], Optional[str], Optional[dict[str, int]]]:
    zarr_path = out_dir / f'{sample}.zarr'
    if zarr_path.exists() and not overwrite:
        problems = _existing_store_problems(zarr_path)
        if not problems:
            return str(zarr_path), None, None
        print(f'  Regenerating {sample}: {"; ".join(problems)}')

    tss_sample_dir = tss_dir / sample
    gb_sample_dir = gb_dir / sample
    if not tss_sample_dir.exists():
        return None, 'TSS directory not found', None
    tfx, tfx_error = _resolve_tfx(tfx_path, sample)
    if tfx_error is not None:
        return None, tfx_error, None

    print(f'Processing sample {sample}...')
    excluded = {'no_signals': 0, 'no_features': 0, 'high_nan': 0, 'no_ref': 0}
    raw_tss_features = _load_features(tss_sample_dir, sample)
    tss_signals, tss_nucleotides = _load_signal_profiles(tss_sample_dir, sample)
    if not tss_signals:
        # Triton skipped every site, so its feature table is all NaN and has no within-sample scale to z-score.
        return None, 'No TSS signal data (Triton skipped every site; check the input alignment)', excluded
    tss_features = _transform_features(raw_tss_features)
    gb_features = _transform_features(_load_features(gb_sample_dir, sample)) if gb_sample_dir.exists() else {}
    reference_data = _process_reference(reference_path)
    tumor_exp_data = _process_label(tumor_exp_path, sample) if tumor_exp_path else {}
    background_exp_data = _process_label(background_exp_path, sample) if background_exp_path else {}

    if tumor_exp_path and not tumor_exp_data:
        print(f'  WARNING: tumor_exp file provided but sample "{sample}" not matched in {tumor_exp_path.name}')
    if background_exp_path and not background_exp_data:
        print(f'  WARNING: background_exp file provided but sample "{sample}" not matched in {background_exp_path.name}')

    valid_genes, validation_excluded = _validate_genes(tss_signals, tss_nucleotides, raw_tss_features, reference_data)
    for key, count in validation_excluded.items():
        excluded[key] = excluded.get(key, 0) + count
    if sum(excluded.values()) > 0:
        print(f'  Excluded {sum(excluded.values())} genes: {excluded}')
    if not valid_genes:
        return None, f'No valid genes (excluded: {excluded})', excluded

    arrays = _build_arrays(
        valid_genes,
        tss_signals,
        tss_nucleotides,
        tss_features,
        gb_features,
        reference_data,
        tumor_exp_data,
        background_exp_data,
        tfx,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    store.write_store(zarr_path, sample=sample, gene_names=valid_genes, arrays=arrays, tfx=tfx)
    problems = store.verify_store(zarr_path)
    if problems:
        if zarr_path.exists():
            shutil.rmtree(zarr_path)
        return None, f"Write verification failed: {'; '.join(problems)}", excluded
    print(f'  -> {sample}: {len(valid_genes)} genes')
    return str(zarr_path), None, excluded


def _preflight_label_matches(samples: list[str], label_path: Optional[Path], label_tag: str) -> None:
    if label_path is None:
        return
    label_columns = set(pd.read_csv(label_path, sep='\t', index_col=0, nrows=0).columns)
    exact_hits = sum(1 for sample in samples if sample in label_columns)
    fuzzy_hits = sum(
        1
        for sample in samples
        if sample not in label_columns and len([column for column in label_columns if sample in column or column in sample]) == 1
    )
    if exact_hits == 0 and fuzzy_hits == 0:
        raise ValueError(
            f'Label file {label_path.name} ({label_tag}) has {len(label_columns)} columns but NONE match any '
            f'of the {len(samples)} discovered samples. First 3 samples: {samples[:3]}, '
            f'first 3 columns: {sorted(label_columns)[:3]}. This is almost certainly a naming mismatch.'
        )
    if exact_hits == 0 and fuzzy_hits > 0:
        print(f'  Note: {label_tag} labels matched {fuzzy_hits}/{len(samples)} samples via fuzzy (substring) matching.')


def compile_dataset(
    config: DatasetConfig,
    *,
    input_dir: Path,
    labels_dir: Path,
    reference_path: Path,
    zarr_dir: Path,
    overwrite: bool,
    workers: int,
) -> list[Path]:
    tss_dir = Path(input_dir) / config.tss_dir
    gb_dir = Path(input_dir) / config.gb_dir
    out_dir = store.dataset_zarr_dir(Path(zarr_dir), config.name)
    samples = _discover_samples(tss_dir)
    print(f'Found {len(samples)} samples in {tss_dir}')
    if not samples:
        raise FileNotFoundError(f'No sample folders with profile outputs in {tss_dir} (dataset {config.name}).')

    out_dir.mkdir(parents=True, exist_ok=True)
    tfx_path = Path(labels_dir) / config.tfx_file if config.tfx_file else None
    tumor_exp_path = Path(labels_dir) / config.tumor_exp_file if config.tumor_exp_file else None
    background_exp_path = Path(labels_dir) / config.background_exp_file if config.background_exp_file else None
    print(f'  TSS dir: {tss_dir}')
    print(f'  GB dir: {gb_dir}')
    print(f'  TFX: {tfx_path}')
    print(f'  Tumor exp: {tumor_exp_path}')
    print(f'  Background exp: {background_exp_path}')
    print(f'  Output: {out_dir}')
    _preflight_label_matches(samples, tumor_exp_path, 'tumor_exp')
    _preflight_label_matches(samples, background_exp_path, 'background_exp')

    worker = partial(
        _process_sample,
        tss_dir=tss_dir,
        gb_dir=gb_dir,
        reference_path=Path(reference_path),
        tfx_path=tfx_path,
        tumor_exp_path=tumor_exp_path,
        background_exp_path=background_exp_path,
        out_dir=out_dir,
        overwrite=overwrite,
    )
    if workers <= 1:
        results = [worker(sample) for sample in samples]
    else:
        with Pool(workers) as pool:
            results = pool.map(worker, samples)

    created_paths: list[Path] = []
    skipped: dict[str, str] = {}
    gene_exclusions: dict[str, dict[str, int]] = {}
    for sample, (path, reason, excluded) in zip(samples, results):
        if path:
            created_paths.append(Path(path))
            if excluded and sum(excluded.values()) > 0:
                gene_exclusions[sample] = excluded
        elif reason:
            skipped[sample] = reason
            if excluded:
                gene_exclusions[sample] = excluded

    aggregate = {'no_signals': 0, 'no_features': 0, 'high_nan': 0, 'no_ref': 0}
    for sample_counts in gene_exclusions.values():
        for reason, count in sample_counts.items():
            aggregate[reason] = aggregate.get(reason, 0) + count
    manifest = {
        'dataset': config.name,
        'timestamp': datetime.now().isoformat(),
        'paths': {
            'tss_dir': str(tss_dir),
            'gb_dir': str(gb_dir),
            'tfx_file': str(tfx_path),
            'tumor_exp_file': str(tumor_exp_path),
            'background_exp_file': str(background_exp_path),
            'zarr_output_dir': str(out_dir),
        },
        'counts': {
            'total_discovered': len(samples),
            'successfully_processed': len(created_paths),
            'skipped': len(skipped),
        },
        'skipped_samples': skipped,
        'gene_exclusions': {
            'per_sample': gene_exclusions,
            'aggregate': aggregate,
            'total_excluded': sum(aggregate.values()),
        },
    }
    manifest_path = out_dir / 'processing_manifest.json'
    with open(manifest_path, 'w') as handle:
        json.dump(manifest, handle, indent=2)

    print(f'\nProcessed {len(created_paths)} / {len(samples)} samples for {config.name}')
    if skipped:
        print(f'  Skipped {len(skipped)} samples:')
        reasons: dict[str, list[str]] = {}
        for sample, reason in skipped.items():
            reasons.setdefault(reason, []).append(sample)
        for reason, reason_samples in reasons.items():
            print(f'    - {reason}: {len(reason_samples)} samples')
    total_excluded = sum(aggregate.values())
    if total_excluded > 0:
        print('  Gene exclusions (aggregate across all samples):')
        for reason, count in aggregate.items():
            if count > 0:
                print(f'    - {reason}: {count:,} genes')
        print(f'    Total: {total_excluded:,} genes excluded')
    print(f'  Manifest: {manifest_path}')
    return created_paths
