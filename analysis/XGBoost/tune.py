"""Hyperparameter search for the XGBoost comparator on the Proteus TDS folds.

Each trial trains one squared-error regressor per held-out fold and is scored
as Proteus's sweeps are: the soft maximum over target sources of
(model CRPS / gene-climatology CRPS) on pooled out-of-fold predictions. A
point forecast's CRPS is its absolute error. Early stopping on the held-out
target rows chooses the number of boosting rounds, which the search treats as
a tuned hyperparameter; the final models (train.py) then use that fixed
number, so nothing held out touches them.

    python -m analysis.XGBoost.tune --features scalars --hours 24
    python -m analysis.XGBoost.tune --features full --hours 48

Rerunning a command resumes its study. Several processes may run the same
command at once with different ``--worker`` numbers (tune_parallel.sh); they
share the study.
"""

from __future__ import annotations

import argparse
import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import optuna
import xgboost as xgb
from optuna.exceptions import ExperimentalWarning

from proteus.data.loaders import available_cpus
from proteus.data.splits import SplitSample, compute_gene_statistics, held_out_folds
from proteus.training.evaluation import GeneClimatology, gvw_r, skill_objective
from proteus.training.experiment import Experiment

from .data import FEATURE_SETS, Rows, load_rows, load_tds, output_dir, sampling_weights

__all__ = ['FIXED_PARAMS', 'MAX_BIN', 'SAMPLER_PARAMS', 'Fold', 'prepare_folds', 'pooled_skill', 'storage_url']

MAX_BIN = 256
FIXED_PARAMS: Dict[str, Any] = {'objective': 'reg:squarederror', 'tree_method': 'hist', 'device': 'cuda', 'verbosity': 0}
# Trial parameters that set row weights rather than booster behaviour.
SAMPLER_PARAMS = ('uniform_gene_fraction', 'source_temperature')
MAX_ROUNDS = 6000
EARLY_STOPPING_ROUNDS = 50
PRUNER_STARTUP_TRIALS = 10
# Fold matrices kept on the GPU between trials. A full-feature training fold
# takes about 1.7 GB there and tree histograms up to 2 GB more, so an 11 GB
# card holds one fold at a time; the scalar folds are 0.1 GB each.
CACHED_FOLDS = {'scalars': 5, 'full': 1}


@dataclass(frozen=True)
class Fold:
    """Row indices of one held-out fold with its training-fold gene statistics.

    ``reference`` is the gene-climatology CRPS of each held-out row, built
    from the training folds only.
    """
    number: int
    train: np.ndarray
    held_out: np.ndarray
    sources: np.ndarray
    reference: np.ndarray
    tumor_variance: Dict[str, float]


def storage_url(feature_set: str) -> str:
    return f'sqlite:///{output_dir(feature_set) / "optuna.db"}'


def prepare_folds(experiment: Experiment, samples: Sequence[SplitSample], rows: Rows) -> List[Fold]:
    sample_fold = np.array([sample.fold for sample in samples])
    sample_source = np.array([sample.source for sample in samples], dtype=object)
    row_fold = sample_fold[rows.sample_index]
    folds: List[Fold] = []
    for number in held_out_folds(samples):
        statistics = compute_gene_statistics(
            [sample for sample in samples if sample.fold != number], experiment.data.background_expression,
        )
        climatology = GeneClimatology(statistics.source_tumor_labels, experiment.data.target_sources)
        held_out = np.flatnonzero(row_fold == number)
        sources = sample_source[rows.sample_index[held_out]]
        folds.append(Fold(
            number=int(number),
            train=np.flatnonzero(row_fold != number),
            held_out=held_out,
            sources=sources,
            reference=climatology.crps(sources, rows.genes[rows.gene_index[held_out]], rows.truth[held_out]),
            tumor_variance=statistics.tumor_variance,
        ))
    return folds


def pooled_skill(
    truth: np.ndarray, prediction: np.ndarray, reference: np.ndarray, sources: np.ndarray, target_sources: Sequence[str],
) -> tuple[float, Dict[str, float]]:
    """Skill objective and per-target-source (absolute error / climatology CRPS) ratios over the given rows."""
    error = np.abs(prediction.astype(np.float64) - truth)
    ratios: Dict[str, float] = {}
    for source in target_sources:
        rows = (sources == source) & np.isfinite(reference)
        if rows.any():
            ratios[source] = float(error[rows].sum() / reference[rows].sum())
    return skill_objective(ratios), ratios


def _suggest(trial: optuna.Trial) -> Dict[str, Any]:
    return {
        'max_depth': trial.suggest_int('max_depth', 4, 14),
        'learning_rate': trial.suggest_float('learning_rate', 0.02, 0.3, log=True),
        'min_child_weight': trial.suggest_float('min_child_weight', 1.0, 300.0, log=True),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.3, 1.0),
        'reg_lambda': trial.suggest_float('reg_lambda', 1e-2, 100.0, log=True),
        'reg_alpha': trial.suggest_float('reg_alpha', 1e-3, 10.0, log=True),
        'gamma': trial.suggest_float('gamma', 1e-3, 5.0, log=True),
    }


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description='Tune the XGBoost comparator on the TDS folds.')
    parser.add_argument('--features', choices=FEATURE_SETS, required=True)
    parser.add_argument('--hours', type=float, default=24.0, help='Stop starting new trials after this long.')
    parser.add_argument('--trials', type=int, help='Stop after this many trials (default: time limit only).')
    parser.add_argument('--zarr-dir', help='Compiled Zarr base directory (default: as for Proteus).')
    parser.add_argument('--cached-folds', type=int,
                        help='Fold matrices kept on the GPU between trials (default: 5 for scalars, 1 for full).')
    parser.add_argument('--seed', type=int, default=23)
    parser.add_argument('--worker', type=int, default=0,
                        help='Index of this process among parallel workers; offsets the sampler seed so workers propose different trials.')
    args = parser.parse_args(argv)

    cached_folds = args.cached_folds or CACHED_FOLDS[args.features]
    experiment, samples = load_tds(args.zarr_dir)
    targets = experiment.data.target_sources
    print(f'Loading {len(samples)} samples ({args.features} features)...', flush=True)
    rows = load_rows([sample.zarr_path for sample in samples], args.features, labelled_only=True)
    folds = prepare_folds(experiment, samples, rows)
    target_rows = [np.isin(fold.sources, targets) for fold in folds]
    print(f'{rows.features.shape[0]:,} rows x {rows.features.shape[1]} features; folds {[fold.number for fold in folds]}', flush=True)

    threads = available_cpus()
    matrices: Dict[int, tuple[xgb.QuantileDMatrix, xgb.QuantileDMatrix]] = {}
    weights: Dict[tuple[int, float, float], np.ndarray] = {}

    def fold_matrices(index: int) -> tuple[xgb.QuantileDMatrix, xgb.QuantileDMatrix]:
        if index not in matrices:
            while len(matrices) >= cached_folds:
                del matrices[next(iter(matrices))]
            fold = folds[index]
            train = xgb.QuantileDMatrix(rows.features[fold.train], label=rows.truth[fold.train], max_bin=MAX_BIN, nthread=threads)
            held_out = fold.held_out[target_rows[index]]
            matrices[index] = (train, xgb.QuantileDMatrix(rows.features[held_out], label=rows.truth[held_out], ref=train, nthread=threads))
        return matrices[index]

    def fold_weights(index: int, uniform_gene_fraction: float, source_temperature: float) -> np.ndarray:
        key = (index, uniform_gene_fraction, source_temperature)
        if key not in weights:
            weights[key] = sampling_weights(
                rows, folds[index].train, samples, folds[index].tumor_variance, uniform_gene_fraction, source_temperature,
            )
        return weights[key]

    def objective(trial: optuna.Trial) -> float:
        params = {**FIXED_PARAMS, **_suggest(trial), 'eval_metric': 'mae', 'seed': args.seed, 'nthread': threads}
        uniform_gene_fraction = trial.suggest_categorical('uniform_gene_fraction', [0.5, 0.75, 1.0])
        source_temperature = trial.suggest_categorical('source_temperature', [0.5, 1.0])
        rounds: List[int] = []
        truth, prediction, reference, sources, genes = [], [], [], [], []
        for index, fold in enumerate(folds):
            train, held_out = fold_matrices(index)
            train.set_weight(fold_weights(index, uniform_gene_fraction, source_temperature))
            booster = xgb.train(
                params, train, num_boost_round=MAX_ROUNDS, evals=[(held_out, 'held_out')],
                early_stopping_rounds=EARLY_STOPPING_ROUNDS, verbose_eval=False,
            )
            rounds.append(booster.best_iteration + 1)
            held_out_rows = fold.held_out[target_rows[index]]
            truth.append(rows.truth[held_out_rows])
            prediction.append(booster.predict(held_out, iteration_range=(0, booster.best_iteration + 1)))
            reference.append(fold.reference[target_rows[index]])
            sources.append(fold.sources[target_rows[index]])
            genes.append(rows.genes[rows.gene_index[held_out_rows]])
            score, ratios = pooled_skill(
                np.concatenate(truth), np.concatenate(prediction), np.concatenate(reference), np.concatenate(sources), targets,
            )
            trial.report(score, index)
            if trial.should_prune():
                raise optuna.TrialPruned()

        trial.set_user_attr('rounds', rounds)
        pooled_truth, pooled_prediction = np.concatenate(truth), np.concatenate(prediction)
        pooled_sources, pooled_genes = np.concatenate(sources), np.concatenate(genes)
        for source in targets:
            member = pooled_sources == source
            trial.set_user_attr(f'crps_ratio_{source}', ratios[source])
            trial.set_user_attr(f'gvw_r_{source}', gvw_r(pooled_truth[member], pooled_prediction[member], pooled_genes[member]))
        return score

    output_dir(args.features).mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message=r'Argument ``constant_liar``', category=ExperimentalWarning)
        # The constant liar keeps parallel workers from proposing the point another worker is still evaluating.
        sampler = optuna.samplers.TPESampler(seed=args.seed + args.worker, constant_liar=True)
    # Parallel workers share one SQLite file; wait for its write lock instead of failing.
    storage = optuna.storages.RDBStorage(storage_url(args.features), engine_kwargs={'connect_args': {'timeout': 300}})
    study = optuna.create_study(
        study_name=f'xgboost_{args.features}', storage=storage, direction='minimize', load_if_exists=True,
        sampler=sampler, pruner=optuna.pruners.MedianPruner(n_startup_trials=PRUNER_STARTUP_TRIALS),
    )
    study.optimize(objective, n_trials=args.trials, timeout=args.hours * 3600.0, gc_after_trial=True)

    best = study.best_trial
    print(f'\nBest trial {best.number}: skill objective {best.value:.4f}, rounds per fold {best.user_attrs["rounds"]}')
    for key, value in {**best.params, **{k: v for k, v in best.user_attrs.items() if k != 'rounds'}}.items():
        print(f'  {key}: {value}')


if __name__ == '__main__':
    main()
