"""PyTorch datasets and loader factories for Proteus Zarr stores."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import zarr
from torch.utils.data import DataLoader, Dataset, IterableDataset

from proteus.data.splits import SplitSample
from proteus.data.store import open_store

__all__ = ['MultiSourceBatchDataset', 'available_cpus', 'training_loader', 'validation_loader', 'inference_loader']

CHUNK_SIZE = 256
VALIDATION_GENES_PER_BATCH = 32
TRAINING_BATCH_SIZE = 64


def available_cpus() -> int:
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:
        return max(1, os.cpu_count() or 1)


def _collate_identity(batch: list[Any]) -> Any:
    return batch[0]


def _gene_sampling_probabilities(variance: np.ndarray, uniform_fraction: float) -> np.ndarray:
    """p(gene) = u / G + (1 - u) * variance / sum(variance).

    The uniform share u guarantees every gene, silent and stable ones
    included, is drawn regularly so its level is learned; the remainder
    emphasises genes that vary across patients. Emphasis lives in the sampler
    rather than as loss weights, which gives the same expected emphasis with
    lower gradient variance.
    """
    uniform = np.full(variance.shape, 1.0 / variance.size)
    total = float(variance.sum())
    if total <= 0.0:
        if uniform_fraction < 1.0:
            raise ValueError('No training gene has positive tumor variance; variance-weighted gene sampling is undefined.')
        return uniform
    return uniform_fraction * uniform + (1.0 - uniform_fraction) * variance / total


def _source_probabilities(units: np.ndarray, temperature: float) -> np.ndarray:
    """p(source) proportional to n_s ** alpha over sources with labelled units.

    alpha = 0 shares rows equally between sources, alpha = 1 weights every
    independent label unit (patient, or PDX origin of synthetic mixtures)
    equally, and values between temper small cohorts' over-sampling.
    """
    weights = np.where(units > 0, units.astype(np.float64) ** temperature, 0.0)
    return weights / weights.sum()


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    torch.manual_seed(worker_seed)


def _single_item_loader(dataset: Dataset | IterableDataset, *, seed: int, num_workers: int, prefetch_factor: int) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=_collate_identity,
        persistent_workers=num_workers > 0,
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
        worker_init_fn=_seed_worker if num_workers > 0 else None,
        generator=generator,
        drop_last=False,
        pin_memory=True,
    )


class MultiSourceBatchDataset(IterableDataset):
    def __init__(
        self,
        samples_by_source: dict[str, list[SplitSample]],
        gene_variance: dict[str, float],
        steps_per_epoch: int,
        genes_per_batch: int,
        uniform_gene_fraction: float,
        source_temperature: float,
        seed: int,
        subsample_frac: float | None,
    ):
        super().__init__()
        if genes_per_batch <= 0 or TRAINING_BATCH_SIZE % genes_per_batch:
            raise ValueError(f'genes_per_batch must be a positive divisor of the batch size {TRAINING_BATCH_SIZE}, got {genes_per_batch}.')
        if not 0.0 <= uniform_gene_fraction <= 1.0:
            raise ValueError(f'uniform_gene_fraction must lie in [0, 1], got {uniform_gene_fraction}.')
        if source_temperature < 0.0:
            raise ValueError(f'source_temperature must be non-negative, got {source_temperature}.')
        self.source_temperature = float(source_temperature)
        self.samples_by_source = {source: list(samples) for source, samples in samples_by_source.items()}
        self.sample_paths_by_source = {
            source: [str(sample.zarr_path) for sample in samples]
            for source, samples in self.samples_by_source.items()
        }
        self.source_names = sorted(self.sample_paths_by_source)
        self.steps_per_epoch = int(steps_per_epoch)
        self.seed = int(seed)
        self.subsample_frac = subsample_frac
        self.genes_per_batch = int(genes_per_batch)
        self.batch_size = TRAINING_BATCH_SIZE
        self._epoch_counter = 0
        all_paths = [path for source in self.source_names for path in self.sample_paths_by_source[source]]
        if not all_paths:
            raise ValueError('No sample paths provided to MultiSourceBatchDataset')
        if self.steps_per_epoch <= 0:
            raise ValueError('steps_per_epoch must be > 0')

        self._sample_by_path = {
            str(sample.zarr_path): sample
            for samples in self.samples_by_source.values()
            for sample in samples
        }
        source_gene_sets: dict[str, set[str]] = {}
        for source in self.source_names:
            genes: set[str] = set()
            for path in self.sample_paths_by_source[source]:
                root = open_store(path)
                genes.update(str(gene) for gene in root['gene_names'][:])
            source_gene_sets[source] = genes
        self._union_genes = sorted(set.union(*source_gene_sets.values()))
        gene_to_index = {gene: index for index, gene in enumerate(self._union_genes)}
        n_genes = len(self._union_genes)
        self._source_gene_mask: dict[str, np.ndarray] = {}
        for source in self.source_names:
            mask = np.zeros(n_genes, dtype=np.bool_)
            for gene in source_gene_sets[source]:
                mask[gene_to_index[gene]] = True
            self._source_gene_mask[source] = mask
        self._all_sample_paths = sorted(set(all_paths))
        self._preloaded: dict[str, dict[str, np.ndarray]] = {}
        self._preload_all_samples(all_paths, gene_to_index)
        self._build_sampling_groups()
        self._gene_sampling_probs = _gene_sampling_probabilities(
            np.array([gene_variance.get(gene, 0.0) for gene in self._union_genes], dtype=np.float64),
            float(uniform_gene_fraction),
        )
        self._source_units = np.array([
            len({self._synthetic_origin_key(path) for path in self.sample_paths_by_source[source]})
            for source in self.source_names
        ])
        shares = _source_probabilities(self._source_units, self.source_temperature)
        print('  [MultiSource] source shares at temperature {:g}: {}'.format(
            self.source_temperature,
            ', '.join(f'{source} {share:.2f} ({units} units)' for source, share, units
                      in zip(self.source_names, shares, self._source_units) if units),
        ))
        self._n_batches = self.steps_per_epoch
        if subsample_frac is not None and 0.0 < subsample_frac < 1.0:
            self._n_batches = max(1, int(self._n_batches * subsample_frac))
        print(
            f'  [MultiSource] {n_genes} union genes, {len(self.source_names)} sources, '
            f'batch={self.batch_size} ({self.genes_per_batch}g × {self.batch_size // self.genes_per_batch}sps), '
            f'{self._n_batches} batches/epoch'
        )

    def __len__(self) -> int:
        return self._n_batches

    def _preload_all_samples(self, all_paths: list[str], gene_to_index: dict[str, int]) -> None:
        from concurrent.futures import ThreadPoolExecutor, as_completed

        n_union = len(self._union_genes)
        path_to_source = {
            path: source
            for source, paths in self.sample_paths_by_source.items()
            for path in paths
        }

        def load_one(path: str) -> tuple[str, dict[str, np.ndarray]]:
            root = open_store(path)
            gene_names = [str(gene) for gene in root['gene_names'][:]]
            local_to_union = np.array([gene_to_index[gene] for gene in gene_names], dtype=np.intp)
            flat = root['flat']
            local_signals = flat['TSS_signals'][:].astype(np.float16)
            local_nucleotides = flat['TSS_nucleotides'][:]
            local_tss = flat['TSS_features'][:].astype(np.float32)
            local_gb = flat['GB_features'][:].astype(np.float32)
            local_ref = flat['ref_scalars'][:].astype(np.float32)
            local_tumor = flat['tumor_exp'][:].astype(np.float32)
            local_background = flat['background_exp'][:].astype(np.float32)
            local_tfx = flat['TFX_label'][:].astype(np.float32)

            arrays = {
                'TSS_signals': np.zeros((n_union,) + local_signals.shape[1:], dtype=np.float16),
                'TSS_nucleotides': np.zeros((n_union,) + local_nucleotides.shape[1:], dtype=local_nucleotides.dtype),
                'TSS_features': np.zeros((n_union,) + local_tss.shape[1:], dtype=np.float32),
                'GB_features': np.zeros((n_union,) + local_gb.shape[1:], dtype=np.float32),
                'ref_scalars': np.zeros((n_union,) + local_ref.shape[1:], dtype=np.float32),
                'tumor_exp': np.zeros(n_union, dtype=np.float32),
                'background_exp': np.zeros(n_union, dtype=np.float32),
                'TFX_label': np.zeros(n_union, dtype=np.float32),
                'available_mask': np.zeros(n_union, dtype=np.bool_),
            }
            arrays['TSS_signals'][local_to_union] = local_signals
            arrays['TSS_nucleotides'][local_to_union] = local_nucleotides
            arrays['TSS_features'][local_to_union] = local_tss
            arrays['GB_features'][local_to_union] = local_gb
            arrays['ref_scalars'][local_to_union] = local_ref
            arrays['tumor_exp'][local_to_union] = local_tumor
            arrays['background_exp'][local_to_union] = local_background
            arrays['TFX_label'][local_to_union] = local_tfx
            arrays['available_mask'][local_to_union] = True
            return path, arrays

        unique_paths = sorted(set(all_paths))
        per_sample_mb = (
            n_union * 2000 * 9 * 2
            + n_union * 2000 * 4
            + n_union * (11 + 11 + 3 + 1 + 1 + 1) * 4
        ) / (1024 ** 2)
        total_gb = per_sample_mb * len(unique_paths) / 1024
        print(f'  [MultiSource] Preloading {len(unique_paths)} samples ({n_union} union genes) into RAM — estimated {total_gb:.1f} GB...')
        self._sample_display_names: dict[str, str] = {}
        self._sample_source_names: dict[str, str] = {}
        self._sample_is_pht: dict[str, bool] = {}
        self._sample_pht_parent: dict[str, str] = {}
        max_threads = min(4, len(unique_paths))
        with ThreadPoolExecutor(max_workers=max_threads) as executor:
            futures = {executor.submit(load_one, path): path for path in unique_paths}
            done = 0
            for future in as_completed(futures):
                path, arrays = future.result()
                split_sample = self._sample_by_path[path]
                self._preloaded[path] = arrays
                self._sample_display_names[path] = split_sample.sample
                self._sample_source_names[path] = path_to_source[path]
                self._sample_is_pht[path] = split_sample.is_pht
                self._sample_pht_parent[path] = split_sample.pht_parent
                done += 1
                if done % 20 == 0 or done == len(unique_paths):
                    print(f'    ... loaded {done}/{len(unique_paths)} samples')
        print(f'  [MultiSource] Preload complete ({total_gb:.1f} GB in RAM)')

    def _build_sampling_groups(self) -> None:
        self._source_real_paths = {source: [] for source in self.source_names}
        self._source_pht_paths = {source: [] for source in self.source_names}
        for source in self.source_names:
            for path in self.sample_paths_by_source[source]:
                if self._sample_is_pht.get(path, False):
                    self._source_pht_paths[source].append(path)
                else:
                    self._source_real_paths[source].append(path)
        for source in self.source_names:
            print(
                f"  [MultiSource] source '{source}': "
                f"{len(self._source_real_paths[source])} real + {len(self._source_pht_paths[source])} PHT samples"
            )

    def _valid_paths_for_gene(self, paths: list[str], gene_index: int) -> list[str]:
        return [path for path in paths if bool(self._preloaded[path]['available_mask'][gene_index])]

    def _sample_unique_paths(self, candidates: list[str], n_draws: int, rng: random.Random) -> list[str]:
        if not candidates or n_draws <= 0:
            return []
        if len(candidates) <= n_draws:
            drawn = list(candidates)
            rng.shuffle(drawn)
            return drawn
        return rng.sample(candidates, n_draws)

    def _synthetic_origin_key(self, path: str) -> str:
        if self._sample_is_pht.get(path, False) and self._sample_pht_parent.get(path, ''):
            return f"origin:{self._sample_pht_parent[path]}"
        return f"origin:{Path(path).stem.replace('.zarr', '')}"

    def _draw_synthetic_paths(self, source: str, gene_index: int, n_draws: int, rng: random.Random) -> list[str]:
        combined = self._valid_paths_for_gene(self.sample_paths_by_source[source], gene_index)
        if n_draws <= 0 or not combined:
            return []
        paths_by_origin: dict[str, list[str]] = {}
        for path in combined:
            paths_by_origin.setdefault(self._synthetic_origin_key(path), []).append(path)
        chosen_origins = self._sample_unique_paths(list(paths_by_origin.keys()), n_draws, rng)
        drawn = [rng.choice(paths_by_origin[origin]) for origin in chosen_origins]
        rng.shuffle(drawn)
        return drawn

    def _sample_gene_indices(
        self, population: list[int], probabilities: list[float], rng: random.Random, np_rng: np.random.Generator,
    ) -> list[int]:
        if not population:
            return []
        if len(population) <= self.genes_per_batch:
            drawn = list(population)
            rng.shuffle(drawn)
            return drawn
        drawn = np_rng.choice(
            np.asarray(population, dtype=np.int64),
            size=self.genes_per_batch,
            replace=False,
            p=np.asarray(probabilities, dtype=np.float64),
        )
        return [int(index) for index in drawn.tolist()]

    def _draw_source_paths(self, source: str, gene_index: int, n_draws: int, rng: random.Random) -> list[str]:
        if n_draws <= 0:
            return []
        if self._valid_paths_for_gene(self._source_pht_paths[source], gene_index):
            return self._draw_synthetic_paths(source, gene_index, n_draws, rng)
        return self._sample_unique_paths(self._valid_paths_for_gene(self._source_real_paths[source], gene_index), n_draws, rng)

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is None:
            worker_id = 0
            num_workers = 1
        else:
            worker_id = int(worker_info.id)
            num_workers = int(worker_info.num_workers)
        self._epoch_counter += 1
        rng = random.Random(self.seed + self._epoch_counter * 997 + worker_id * 31)
        gene_population = list(range(len(self._union_genes)))
        gene_sampling_probs = self._gene_sampling_probs.tolist()
        worker_batches = self._n_batches // num_workers
        if worker_id < (self._n_batches % num_workers):
            worker_batches += 1
        items_per_gene = self.batch_size // self.genes_per_batch

        for _batch_index in range(worker_batches):
            feature_lists: dict[str, list[torch.Tensor]] = {key: [] for key in ('TSS_signals', 'TSS_nucleotides', 'TSS_features', 'GB_features', 'ref_scalars')}
            tumor_values: list[float] = []
            background_values: list[float] = []
            tfx_values: list[float] = []
            sample_names: list[str] = []
            gene_names: list[str] = []
            source_names: list[str] = []

            np_rng = np.random.default_rng(rng.randrange(2**32))
            for gene_index in self._sample_gene_indices(gene_population, gene_sampling_probs, rng, np_rng):
                gene_name = self._union_genes[gene_index]
                available = [
                    index for index, source in enumerate(self.source_names)
                    if self._source_gene_mask[source][gene_index]
                    and self._valid_paths_for_gene(self.sample_paths_by_source[source], gene_index)
                ]
                if not available:
                    continue
                probabilities = _source_probabilities(self._source_units[available], self.source_temperature)
                for index, n_draws in zip(available, np_rng.multinomial(items_per_gene, probabilities)):
                    source = self.source_names[index]
                    for path in self._draw_source_paths(source, gene_index, int(n_draws), rng):
                        arrays = self._preloaded[path]
                        feature_lists['TSS_signals'].append(torch.from_numpy(arrays['TSS_signals'][gene_index].astype(np.float32)))
                        feature_lists['TSS_nucleotides'].append(torch.from_numpy(arrays['TSS_nucleotides'][gene_index].astype(np.float32)))
                        feature_lists['TSS_features'].append(torch.from_numpy(arrays['TSS_features'][gene_index]))
                        feature_lists['GB_features'].append(torch.from_numpy(arrays['GB_features'][gene_index]))
                        feature_lists['ref_scalars'].append(torch.from_numpy(arrays['ref_scalars'][gene_index]))
                        tumor_values.append(float(arrays['tumor_exp'][gene_index]))
                        background_values.append(float(arrays['background_exp'][gene_index]))
                        tfx_values.append(float(arrays['TFX_label'][gene_index]))
                        sample_names.append(self._sample_display_names[path])
                        gene_names.append(gene_name)
                        source_names.append(source)
            if not feature_lists['TSS_signals']:
                continue
            features: dict[str, Any] = {key: torch.stack(value) for key, value in feature_lists.items()}
            features['sample_name'] = sample_names
            features['gene_name'] = gene_names
            features['source_name'] = source_names
            labels = {
                'tumor_exp': torch.tensor(tumor_values, dtype=torch.float32).unsqueeze(-1),
                'background_exp': torch.tensor(background_values, dtype=torch.float32).unsqueeze(-1),
                'TFX_label': torch.tensor(tfx_values, dtype=torch.float32).unsqueeze(-1),
            }
            yield features, labels


class _ValidationChunkDataset(IterableDataset):
    def __init__(self, samples: Sequence[SplitSample], *, seed: int, subsample_frac: float | None):
        super().__init__()
        self.samples = list(samples)
        self.seed = int(seed)
        self.subsample_frac = subsample_frac
        self._chunks = self._build_chunks()
        if subsample_frac is not None and subsample_frac < 1.0:
            n_keep = max(1, int(len(self._chunks) * subsample_frac))
            indices = sorted(random.Random(self.seed + 999).sample(range(len(self._chunks)), n_keep))
            self._chunks = [self._chunks[index] for index in indices]
        self._n_batches = sum(max(0, (end - start) // VALIDATION_GENES_PER_BATCH) for _sample, start, end in self._chunks)
        self._store_cache: dict[str, zarr.Group] = {}
        self._gene_cache: dict[str, list[str]] = {}

    def _build_chunks(self) -> list[tuple[SplitSample, int, int]]:
        chunks: list[tuple[SplitSample, int, int]] = []
        for sample in self.samples:
            root = open_store(sample.zarr_path)
            n_genes = int(root['flat']['TSS_signals'].shape[0])
            for start in range(0, n_genes, CHUNK_SIZE):
                chunks.append((sample, start, min(start + CHUNK_SIZE, n_genes)))
        random.Random(self.seed).shuffle(chunks)
        return chunks

    def __len__(self) -> int:
        return self._n_batches

    def _root(self, sample: SplitSample) -> zarr.Group:
        key = str(sample.zarr_path)
        if key not in self._store_cache:
            self._store_cache[key] = open_store(sample.zarr_path)
        return self._store_cache[key]

    def _genes(self, sample: SplitSample) -> list[str]:
        key = str(sample.zarr_path)
        if key not in self._gene_cache:
            self._gene_cache[key] = [str(gene) for gene in self._root(sample)['gene_names'][:]]
        return self._gene_cache[key]

    def _chunk_batches(self, sample: SplitSample, start: int, end: int, rng: random.Random):
        root = self._root(sample)
        flat = root['flat']
        tss_signals = torch.from_numpy(flat['TSS_signals'][start:end])
        tss_nucleotides = torch.from_numpy(flat['TSS_nucleotides'][start:end].astype(np.float32))
        tss_features = torch.from_numpy(flat['TSS_features'][start:end])
        gb_features = torch.from_numpy(flat['GB_features'][start:end])
        ref_scalars = torch.from_numpy(flat['ref_scalars'][start:end])
        tumor_exp = torch.from_numpy(flat['tumor_exp'][start:end]).to(torch.float32).reshape(-1)
        background_exp = torch.from_numpy(flat['background_exp'][start:end]).to(torch.float32).reshape(-1)
        tfx = torch.from_numpy(flat['TFX_label'][start:end]).to(torch.float32).reshape(-1)
        genes = self._genes(sample)
        offsets = [
            offset
            for offset in range(0, int(end - start), VALIDATION_GENES_PER_BATCH)
            if offset + VALIDATION_GENES_PER_BATCH <= int(end - start)
        ]
        rng.shuffle(offsets)
        batches = []
        for offset in offsets:
            batch_end = offset + VALIDATION_GENES_PER_BATCH
            data_slice = slice(offset, batch_end)
            features = {
                'TSS_signals': tss_signals[data_slice],
                'TSS_nucleotides': tss_nucleotides[data_slice],
                'TSS_features': tss_features[data_slice],
                'GB_features': gb_features[data_slice],
                'ref_scalars': ref_scalars[data_slice],
                'sample_name': [sample.sample] * VALIDATION_GENES_PER_BATCH,
                'gene_name': [str(gene) for gene in genes[start + offset:start + batch_end]],
            }
            labels = {
                'tumor_exp': tumor_exp[data_slice].unsqueeze(-1),
                'background_exp': background_exp[data_slice].unsqueeze(-1),
                'TFX_label': tfx[data_slice].unsqueeze(-1),
            }
            batches.append((features, labels))
        return batches

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is None:
            worker_id = 0
            num_workers = 1
        else:
            worker_id = int(worker_info.id)
            num_workers = int(worker_info.num_workers)
        active_chunks = list(self._chunks)
        random.Random(self.seed + 997).shuffle(active_chunks)
        rng = random.Random(self.seed + 997 + 104729 * (worker_id + 1))
        buffer: list[tuple[dict[str, Any], dict[str, torch.Tensor]]] = []
        shuffle_buffer_batches = max(16, 2 * (CHUNK_SIZE // VALIDATION_GENES_PER_BATCH))
        for chunk_index in range(worker_id, len(active_chunks), num_workers):
            sample, start, end = active_chunks[chunk_index]
            buffer.extend(self._chunk_batches(sample, start, end, rng))
            while len(buffer) >= shuffle_buffer_batches:
                yield buffer.pop(rng.randrange(len(buffer)))
        while buffer:
            yield buffer.pop(rng.randrange(len(buffer)))


class _InferenceDataset(Dataset):
    def __init__(self, zarr_path: Path):
        self.zarr_path = Path(zarr_path)
        self.root = open_store(self.zarr_path)
        self.gene_names = [str(gene) for gene in self.root['gene_names'][:]]
        self.n_genes = int(self.root.attrs['n_genes'])
        flat = self.root['flat']
        self._tss_signals = flat['TSS_signals'][:]
        self._tss_nucleotides = flat['TSS_nucleotides'][:]
        self._tss_features = flat['TSS_features'][:]
        self._gb_features = flat['GB_features'][:]
        self._ref_scalars = flat['ref_scalars'][:]

    def __len__(self) -> int:
        return self.n_genes

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            'TSS_signals': torch.from_numpy(self._tss_signals[index]),
            'TSS_nucleotides': torch.from_numpy(self._tss_nucleotides[index].astype(np.float32)),
            'TSS_features': torch.from_numpy(self._tss_features[index]),
            'GB_features': torch.from_numpy(self._gb_features[index]),
            'ref_scalars': torch.from_numpy(self._ref_scalars[index]),
        }


def _collate_inference(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    return {
        'TSS_signals': torch.stack([item['TSS_signals'] for item in batch]),
        'TSS_nucleotides': torch.stack([item['TSS_nucleotides'] for item in batch]),
        'TSS_features': torch.stack([item['TSS_features'] for item in batch]),
        'GB_features': torch.stack([item['GB_features'] for item in batch]),
        'ref_scalars': torch.stack([item['ref_scalars'] for item in batch]),
    }


def training_loader(dataset: MultiSourceBatchDataset, *, seed: int, num_workers: int) -> DataLoader:
    return _single_item_loader(dataset, seed=seed, num_workers=num_workers, prefetch_factor=2)


def validation_loader(
    samples: Sequence[SplitSample],
    *,
    seed: int,
    num_workers: int,
    subsample_frac: float | None,
) -> DataLoader:
    dataset = _ValidationChunkDataset(samples, seed=seed, subsample_frac=subsample_frac)
    return _single_item_loader(dataset, seed=seed, num_workers=num_workers, prefetch_factor=4)


def inference_loader(zarr_path: Path, num_workers: int) -> tuple[DataLoader, list[str]]:
    dataset = _InferenceDataset(zarr_path)
    loader = DataLoader(
        dataset,
        batch_size=64,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=_collate_inference,
        pin_memory=True,
    )
    return loader, dataset.gene_names
