"""Data layer: profile compilation, Zarr schema, split handling, and loaders."""

from proteus.data.compile import DatasetConfig, compile_dataset, list_datasets, load_dataset_config
from proteus.data.loaders import MultiSourceBatchDataset, available_cpus, inference_loader, training_loader, validation_loader
from proteus.data.splits import (
    TRAIN_ONLY_FOLD,
    GeneStatistics,
    SplitSample,
    build_cohort_splits,
    compute_gene_statistics,
    compute_source_tumor_variance,
    held_out_folds,
    load_split_samples,
    parse_pht_name,
)
from proteus.data.store import (
    NUCLEOTIDE_CHANNELS,
    PROFILE_LENGTH,
    REFERENCE_SCALARS,
    SCALAR_FEATURES,
    SIGNAL_CHANNELS,
    dataset_zarr_dir,
    open_store,
    verify_dataset,
    verify_store,
    zarr_name_for_sample,
    zarr_path_for_sample,
)

__all__ = [
    'DatasetConfig', 'compile_dataset', 'list_datasets', 'load_dataset_config',
    'MultiSourceBatchDataset', 'available_cpus', 'inference_loader', 'training_loader', 'validation_loader',
    'GeneStatistics', 'SplitSample', 'compute_gene_statistics', 'load_split_samples', 'parse_pht_name',
    'TRAIN_ONLY_FOLD', 'build_cohort_splits', 'compute_source_tumor_variance', 'held_out_folds',
    'NUCLEOTIDE_CHANNELS', 'PROFILE_LENGTH', 'REFERENCE_SCALARS', 'SCALAR_FEATURES', 'SIGNAL_CHANNELS',
    'dataset_zarr_dir', 'open_store', 'verify_dataset', 'verify_store', 'zarr_name_for_sample', 'zarr_path_for_sample',
]
