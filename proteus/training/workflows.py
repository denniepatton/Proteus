"""Cross-validation and full-data training runs."""

from __future__ import annotations

import json
import random
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from proteus.data.loaders import MultiSourceBatchDataset, available_cpus, training_loader, validation_loader
from proteus.data.splits import (
    TRAIN_ONLY_FOLD,
    GeneStatistics,
    SplitSample,
    compute_gene_statistics,
    compute_source_tumor_variance,
    held_out_folds,
    load_split_samples,
)
from proteus.model import BioDVN, BioDVNLoss
from proteus.training.evaluation import (
    EvaluationContext,
    GeneClimatology,
    ValidationMetrics,
    summarize_cv,
    write_fold_predictions,
    write_training_curves,
)
from proteus.training.experiment import Experiment, RunConfig
from proteus.training.trainer import EpochCallback, Trainer

FINAL_WEIGHTS = 'final_model.pt'
MODEL_CONFIG = 'model_config.json'
RUN_CONFIG = 'run_config.json'

__all__ = ['train_cv', 'train_fold', 'train_full', 'load_samples', 'evaluation_context', 'FINAL_WEIGHTS', 'MODEL_CONFIG']


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def training_device() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError('Training requires a CUDA GPU.')
    # Fixed input shapes make cuDNN autotuning worthwhile; it makes kernel
    # choice, and therefore exact results, non-deterministic across runs.
    torch.backends.cudnn.benchmark = True
    return torch.device('cuda')


def load_samples(experiment: Experiment, zarr_dir: Path) -> List[SplitSample]:
    samples = load_split_samples(experiment.data.splits, zarr_dir, experiment.data.cohorts_by_source)
    unassigned = sorted({sample.cohort for sample in samples if sample.source is None})
    if unassigned:
        raise ValueError(
            f'Cohorts {unassigned} in {experiment.data.splits} belong to no data.source_groups entry '
            f'of {experiment.path}; every training cohort must be assigned to a source.'
        )
    return samples


def _samples_by_source(experiment: Experiment, samples: Sequence[SplitSample]) -> Dict[str, List[SplitSample]]:
    grouped: Dict[str, List[SplitSample]] = {name: [] for name in experiment.data.source_groups}
    for sample in samples:
        grouped[sample.source].append(sample)
    return grouped


def _build_model(experiment: Experiment, run_config: RunConfig) -> BioDVN:
    model = BioDVN(run_config.model)
    if experiment.init_weights is not None:
        print(f'Initialising from {experiment.init_weights}')
        model.load_state_dict(torch.load(experiment.init_weights, map_location='cpu', weights_only=True))
    return model


def _build_loss(run_config: RunConfig) -> BioDVNLoss:
    return BioDVNLoss(run_config.loss, sequence_only=run_config.model.sequence_only)


def _write_json(path: Path, payload: Any) -> None:
    with open(path, 'w') as handle:
        json.dump(payload, handle, indent=2)


def _write_run_metadata(out_dir: Path, experiment: Experiment, run_config: RunConfig) -> None:
    _write_json(out_dir / MODEL_CONFIG, asdict(run_config.model))
    _write_json(out_dir / RUN_CONFIG, {
        'experiment': experiment.name,
        'experiment_file': str(experiment.path),
        'model': asdict(run_config.model),
        'loss': asdict(run_config.loss),
        'training': asdict(run_config.training),
    })


def _training_loader(
    experiment: Experiment,
    run_config: RunConfig,
    samples: Sequence[SplitSample],
    statistics: GeneStatistics,
    subsample_frac: Optional[float],
) -> torch.utils.data.DataLoader:
    dataset = MultiSourceBatchDataset(
        _samples_by_source(experiment, samples),
        statistics.tumor_variance,
        steps_per_epoch=experiment.data.steps_per_epoch,
        genes_per_batch=run_config.training.genes_per_batch,
        uniform_gene_fraction=run_config.training.uniform_gene_fraction,
        source_temperature=run_config.training.source_temperature,
        seed=experiment.data.seed,
        subsample_frac=subsample_frac,
    )
    return training_loader(dataset, seed=experiment.data.seed, num_workers=available_cpus())


def evaluation_context(
    experiment: Experiment,
    samples: Sequence[SplitSample],
    statistics: GeneStatistics,
    val_samples: Sequence[SplitSample],
) -> EvaluationContext:
    """Validation context; a source with no training samples (leave-one-cohort-out)
    gets GVW weights from its own held-out label variance, a reporting weight
    that never reaches training, and its climatology reference from the pooled
    training target sources."""
    source_variance = dict(statistics.source_tumor_variance)
    held_out_only = [sample for sample in val_samples if sample.source not in source_variance]
    for source, variance in compute_source_tumor_variance(held_out_only).items():
        print(f'  Source "{source}" has no training samples; its GVW weights use held-out label variance.')
        source_variance[source] = variance
    return EvaluationContext(
        tumor_variance=statistics.tumor_variance,
        background_variance=statistics.background_variance,
        source_tumor_variance=source_variance,
        sample_to_cohort={sample.sample: sample.cohort for sample in samples},
        sample_to_source={sample.sample: sample.source for sample in samples},
        climatology=GeneClimatology(statistics.source_tumor_labels, experiment.data.target_sources),
        target_sources=experiment.data.target_sources,
    )


def train_fold(
    experiment: Experiment,
    run_config: RunConfig,
    samples: Sequence[SplitSample],
    fold: int,
    out_dir: Path,
    *,
    subsample_frac: Optional[float],
    epoch_end_callback: Optional[EpochCallback] = None,
) -> Dict[str, Any]:
    """Train on all folds but ``fold`` and write out-of-fold predictions for ``fold``.

    Gene statistics come from the training folds only. The fixed schedule's
    final EMA weights are used and validation is diagnostic only, so the
    held-out fold never influences training.
    ``epoch_end_callback`` receives every validation round.
    """
    if fold == TRAIN_ONLY_FOLD:
        raise ValueError(f'Fold {TRAIN_ONLY_FOLD} marks training-only samples and is never held out.')
    device = training_device()
    seed_everything(experiment.data.seed + fold)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f'\nFold {fold}: training on {sum(s.fold != fold for s in samples)} samples, '
          f'validating on {sum(s.fold == fold for s in samples)}')

    train_samples = [sample for sample in samples if sample.fold != fold]
    val_samples = [sample for sample in samples if sample.fold == fold]
    if not val_samples:
        raise ValueError(f'Fold {fold} has no samples in {experiment.data.splits}.')
    statistics = compute_gene_statistics(train_samples, experiment.data.background_expression)
    train_loader = _training_loader(experiment, run_config, train_samples, statistics, subsample_frac)
    val_loader = validation_loader(
        val_samples,
        seed=experiment.data.seed,
        num_workers=available_cpus(),
        subsample_frac=subsample_frac,
    )
    context = evaluation_context(experiment, samples, statistics, val_samples)

    model = _build_model(experiment, run_config)
    _write_run_metadata(out_dir, experiment, run_config)
    loss = _build_loss(run_config)
    trainer = Trainer(model, run_config.training, loss, device, make_validation_metrics=lambda: ValidationMetrics(context))
    history = trainer.fit(train_loader, val_loader, epoch_end_callback=epoch_end_callback)
    trainer.save_weights(out_dir / FINAL_WEIGHTS)
    _write_json(out_dir / 'training_history.json', history)
    write_training_curves(history, out_dir)
    return write_fold_predictions(model, val_loader, out_dir, fold, device, context)


def train_cv(
    experiment: Experiment,
    zarr_dir: Path,
    *,
    folds: Optional[Sequence[int]] = None,
    subsample_frac: Optional[float] = None,
) -> None:
    """Fixed-schedule cross-validation; writes ``<output_dir>/CV-fold_<k>/``."""
    run_config = experiment.build()
    samples = load_samples(experiment, zarr_dir)
    all_folds = held_out_folds(samples)
    unknown = sorted(set(folds or []) - set(all_folds))
    if unknown:
        raise ValueError(f'Folds {unknown} are not in {experiment.data.splits} (folds: {all_folds}).')
    for fold in folds or all_folds:
        train_fold(
            experiment, run_config, samples, fold, experiment.output_dir / f'CV-fold_{fold}',
            subsample_frac=subsample_frac,
        )
    if folds is None:
        summarize_cv(
            experiment.output_dir,
            all_folds,
            {sample.sample: sample.source for sample in samples},
            [sample.sample for sample in samples if sample.is_pht],
            experiment.data.target_sources,
        )


def train_full(experiment: Experiment, zarr_dir: Path, *, subsample_frac: Optional[float] = None) -> Path:
    """Fixed-schedule training on every sample; writes ``<output_dir>/full_train/``."""
    run_config = experiment.build()
    device = training_device()
    seed_everything(experiment.data.seed)
    out_dir = experiment.output_dir / 'full_train'
    out_dir.mkdir(parents=True, exist_ok=True)

    samples = load_samples(experiment, zarr_dir)
    statistics = compute_gene_statistics(samples, experiment.data.background_expression)
    train_loader = _training_loader(experiment, run_config, samples, statistics, subsample_frac)
    model = _build_model(experiment, run_config)
    _write_run_metadata(out_dir, experiment, run_config)
    loss = _build_loss(run_config)
    trainer = Trainer(model, run_config.training, loss, device)
    history = trainer.fit(train_loader)
    weights_path = out_dir / FINAL_WEIGHTS
    trainer.save_weights(weights_path)
    _write_json(out_dir / 'training_history.json', history)
    write_training_curves(history, out_dir)
    print(f'Saved {weights_path}')
    return weights_path
