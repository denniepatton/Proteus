"""Optuna hyperparameter search for Proteus.

Coordinated cross-validation: ``ask`` proposes configurations (multivariate
TPE with a constant liar over running trials), every held-out fold trains on
the fixed schedule (``run_trial_fold``) and records its intermediate
validation scores, and ``tell`` scores the trial on its pooled out-of-fold
predictions: GVW-CRPS; skill alone; skill and balanced GVW-r; or balanced
within-gene deviation R^2 and GVW-r. ``abandon`` records trials that failed
or that the GPU-pool driver (scripts/slurm/tune_pool.py) pruned.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import time
import warnings
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import optuna
from optuna.exceptions import ExperimentalWarning
from sqlalchemy.exc import OperationalError as SQLAlchemyOperationalError

from proteus.data.splits import TRAIN_ONLY_FOLD, SplitSample
from proteus.model import BioDVNConfig, LossConfig
from proteus.model.biodvn import PROFILE_LENGTH, reduction_output_length
from proteus.training.diagnostics import PROBE_FILE, write_latent_probe
from proteus.training.evaluation import FOLD_OBJECTIVE_KEY, pooled_cv_metrics
from proteus.training.experiment import Experiment, RunConfig
from proteus.training.trainer import TrainingConfig
from proteus.training.tuning_report import COHORT_PROBE_KEY, POOLED_GVW_CRPS_KEY, POOLED_GVW_R_KEY, write_study_report
from proteus.training.workflows import FINAL_WEIGHTS, load_samples, train_fold

__all__ = [
    'default_storage', 'status', 'ask', 'run_trial_fold', 'tell', 'abandon', 'report',
    'held_out_folds_of', 'pending_trials', 'asked_trials', 'failed_trials', 'trial_dir', 'fold_dir', 'fold_metrics_path',
    'read_intermediate_values', 'INTERMEDIATE_FILENAME', 'POOLED_OBJECTIVE_KEY', 'POOLED_GVW_R_KEY',
    'POOLED_GVW_CRPS_KEY', 'POOLED_DEVIATION_R2_KEY',
]

TRIAL_CONFIG_FILENAME = 'trial_config.json'
PENDING_FILENAME = 'coordinated_pending.json'
ABANDONED_FILENAME = 'abandoned.json'
INTERMEDIATE_FILENAME = 'intermediate_values.json'
OBJECTIVE_FILENAME = 'cv_objective.json'

# Trials are scored on their configured pooled out-of-fold objectives.
POOLED_OBJECTIVE_KEY = 'pooled_tumor_skill_objective'
POOLED_DEVIATION_R2_KEY = 'pooled_tumor_balanced_deviation_r2'
# `gvw_crps` is the equal mean over target sources of the gene-variance-weighted CRPS of the pooled
# out-of-fold predictions: the score the loss optimises, weighted towards the genes that vary between
# patients, with no climatology reference and no emphasis on the worst (in practice the smallest) source.
OBJECTIVE_KEYS = {
    'skill': POOLED_OBJECTIVE_KEY,
    'deviation_r2': POOLED_DEVIATION_R2_KEY,
    'gvw_r': POOLED_GVW_R_KEY,
    'gvw_crps': POOLED_GVW_CRPS_KEY,
}
OBJECTIVE_DIRECTIONS = {'skill': 'minimize', 'deviation_r2': 'maximize', 'gvw_r': 'maximize', 'gvw_crps': 'minimize'}
_ABANDON_STATES = {'fail': optuna.trial.TrialState.FAIL, 'pruned': optuna.trial.TrialState.PRUNED}


def default_storage(experiment: Experiment) -> str:
    return f'sqlite:///{(experiment.output_dir / "optuna.db").resolve()}'


def status(experiment: Experiment, *, storage: str, study_name: str) -> int:
    """Create the study if absent and return its number of completed trials.

    Launchers call this once before submitting parallel workers so the workers
    never race to create the SQLite schema.
    """
    experiment.output_dir.mkdir(parents=True, exist_ok=True)
    study = _create_study(experiment, storage, study_name, _tpe_sampler(0))
    return sum(trial.state == optuna.trial.TrialState.COMPLETE for trial in study.trials)


def ask(
    experiment: Experiment,
    *,
    n_configs: int,
    storage: str,
    study_name: str,
    sampler_seed: int,
) -> list[int]:
    """Propose ``n_configs`` new coordinated trials, each marked pending until told or abandoned."""
    tuning = _require_tuning(experiment)
    n_existing = _existing_trial_count(storage, study_name)
    sampler = _tpe_sampler(int(sampler_seed) + n_existing, n_startup_trials=tuning.n_startup_trials)
    study = _create_study(experiment, storage, study_name, sampler)
    existing_hashes = _existing_config_hashes(experiment.output_dir)

    trial_numbers: List[int] = []
    for _ in range(int(n_configs)):
        accepted = False
        for _attempt in range(32):
            trial = study.ask()
            try:
                run_config = _build_run_config(experiment, trial)
                _prune_collapsed_architecture(run_config.model)
            except optuna.TrialPruned:
                study.tell(trial, state=optuna.trial.TrialState.PRUNED)
                continue

            config_hash = _config_hash(run_config.flat())
            if config_hash in existing_hashes:
                study.tell(trial, state=optuna.trial.TrialState.PRUNED)
                continue

            trial.set_user_attr('config_hash', config_hash)
            run_dir = trial_dir(experiment.output_dir, trial.number)
            run_dir.mkdir(parents=True, exist_ok=True)
            _write_trial_config(run_dir, trial.number, trial.params, run_config, config_hash)
            _write_json_atomic(run_dir / PENDING_FILENAME, {'trial_number': int(trial.number), 'status': 'pending'})
            existing_hashes.add(config_hash)
            trial_numbers.append(int(trial.number))
            accepted = True
            print(f'[Tune-ask] Asked trial {trial.number:05d} -> {run_dir}', flush=True)
            break
        if not accepted:
            print('[Tune-ask] Exhausted attempts to find a non-duplicate config.', flush=True)
    return trial_numbers


def run_trial_fold(
    experiment: Experiment,
    zarr_dir: Path,
    *,
    trial_number: int,
    fold: int,
    subsample_frac: float | None,
) -> None:
    """Train one fold of an asked trial on the fixed schedule.

    Every validation round's selection score is written to
    ``intermediate_values.json`` so the pool driver can prune poor trials early;
    ``tell`` later scores the finished trial. The fold's weights are then
    probed for what the latents encode about the sample (``latent_probe.json``),
    which ``tell`` reports beside the objective.
    """
    _require_tuning(experiment)
    run_dir = trial_dir(experiment.output_dir, trial_number)
    run_config = _load_run_config(run_dir)
    samples = load_samples(experiment, zarr_dir)
    effective_subsample = experiment.data.subsample_frac if subsample_frac is None else subsample_frac
    out_dir = fold_dir(run_dir, int(fold))
    intermediate_path = out_dir / INTERMEDIATE_FILENAME
    intermediate: Dict[str, float] = {}

    def record(epoch: int, val_metrics: Mapping[str, float], score: float) -> None:
        intermediate[str(int(epoch))] = float(score)
        _write_json_atomic(intermediate_path, intermediate)

    print(f'[Tune-fold] Training trial {trial_number:05d}, fold {fold}', flush=True)
    train_fold(
        experiment,
        run_config,
        samples,
        int(fold),
        out_dir,
        subsample_frac=effective_subsample,
        epoch_end_callback=record,
    )
    probe = write_latent_probe(
        run_config.model, out_dir / FINAL_WEIGHTS, samples, experiment.data.target_sources, experiment.data.seed, out_dir,
    )
    print(f"[Tune-fold] Tumor latent cohort accuracy {probe['tumor']['cohort_balanced_accuracy']:.3f} "
          f"(chance {probe['tumor']['cohort_chance']:.3f})", flush=True)


def tell(
    experiment: Experiment,
    zarr_dir: Path,
    *,
    trial_numbers: Optional[Sequence[int]],
    storage: str,
    study_name: str,
) -> list[int]:
    """Score finished coordinated trials (default: every pending trial) on pooled out-of-fold predictions."""
    _require_tuning(experiment)
    study = _create_study(experiment, storage, study_name, _tpe_sampler(0))
    numbers = pending_trials(experiment) if trial_numbers is None else [int(number) for number in trial_numbers]
    folds = held_out_folds_of(experiment)
    samples: Optional[List[SplitSample]] = None
    told: List[int] = []
    for trial_number in numbers:
        run_dir = trial_dir(experiment.output_dir, trial_number)
        if not all(fold_metrics_path(run_dir, fold).exists() for fold in folds):
            print(f'[Tune-tell] Trial {trial_number:05d}: not all folds complete; leaving pending.', flush=True)
            continue
        frozen = _find_trial(study, trial_number)
        if frozen is None:
            raise RuntimeError(f'Trial {trial_number:05d} is not present in study {study_name!r}.')
        if frozen.state == optuna.trial.TrialState.COMPLETE:
            _remove_pending_marker(run_dir)
            told.append(int(trial_number))
            continue
        if frozen.state != optuna.trial.TrialState.RUNNING:
            raise RuntimeError(f'Trial {trial_number:05d} is {frozen.state.name}; only running trials can be told.')

        if samples is None:
            samples = load_samples(experiment, zarr_dir)
        objective = _compute_cv_objective(run_dir, folds, samples, experiment.data.target_sources)
        keys = [OBJECTIVE_KEYS[name] for name in experiment.tuning.objectives]
        values = [objective[key] for key in keys]
        if not all(_finite_number(value) for value in values):
            abandon(
                experiment, trial_number=trial_number, state='fail', storage=storage, study_name=study_name,
                reason=f'non-finite pooled objective {dict(zip(keys, values))!r}',
            )
            continue
        study.tell(trial_number, [float(value) for value in values])
        _remove_pending_marker(run_dir)
        told.append(int(trial_number))
        print(f'[Tune-tell] Trial {trial_number:05d}: '
              + ', '.join(f'{key}={float(value):.6f}' for key, value in zip(keys, values)), flush=True)

    write_study_report(study, experiment.output_dir, folds, experiment.tuning.objectives)
    return told


def abandon(
    experiment: Experiment,
    *,
    trial_number: int,
    state: str,
    reason: str,
    storage: str,
    study_name: str,
) -> None:
    """Close a running coordinated trial as ``'fail'`` or ``'pruned'`` and record why."""
    if state not in _ABANDON_STATES:
        raise ValueError(f'state must be one of {sorted(_ABANDON_STATES)}, got {state!r}.')
    study = _create_study(experiment, storage, study_name, _tpe_sampler(0))
    frozen = _find_trial(study, trial_number)
    if frozen is None:
        raise RuntimeError(f'Trial {trial_number:05d} is not present in study {study_name!r}.')
    if frozen.state == optuna.trial.TrialState.RUNNING:
        study.tell(trial_number, state=_ABANDON_STATES[state])
    run_dir = trial_dir(experiment.output_dir, trial_number)
    _write_json_atomic(run_dir / ABANDONED_FILENAME, {'state': state, 'reason': reason, 'time': time.time()})
    _remove_pending_marker(run_dir)
    print(f'[Tune-abandon] Trial {trial_number:05d} {state}: {reason}', flush=True)


def report(experiment: Experiment, *, storage: str, study_name: str) -> Path:
    """Regenerate ``<output_dir>/report/`` from the study and the trial directories."""
    study = _create_study(experiment, storage, study_name, _tpe_sampler(0))
    write_study_report(study, experiment.output_dir, held_out_folds_of(experiment), _require_tuning(experiment).objectives)
    return experiment.output_dir / 'report'


def held_out_folds_of(experiment: Experiment) -> List[int]:
    """Held-out folds of the experiment's split TSV (training-only fold excluded)."""
    folds: set[int] = set()
    with open(experiment.data.splits, newline='') as handle:
        for row in csv.DictReader(handle, delimiter='\t'):
            fold = int(row['Fold'])
            if fold != TRAIN_ONLY_FOLD:
                folds.add(fold)
    return sorted(folds)


def asked_trials(experiment: Experiment) -> List[int]:
    """Trials with a written configuration (duplicates rejected at ask time are excluded)."""
    return _trial_numbers_with(experiment.output_dir, TRIAL_CONFIG_FILENAME)


def pending_trials(experiment: Experiment) -> List[int]:
    """Asked trials that have been neither told nor abandoned."""
    return _trial_numbers_with(experiment.output_dir, PENDING_FILENAME)


def failed_trials(experiment: Experiment) -> List[int]:
    """Trials abandoned as failed (pruned trials are excluded)."""
    failed: List[int] = []
    for trial in _trial_numbers_with(experiment.output_dir, ABANDONED_FILENAME):
        with open(trial_dir(experiment.output_dir, trial) / ABANDONED_FILENAME) as handle:
            if json.load(handle)['state'] == 'fail':
                failed.append(trial)
    return failed


def trial_dir(output_dir: Path, trial_number: int) -> Path:
    return output_dir / f'trial_{int(trial_number):05d}'


def fold_dir(run_dir: Path, fold: int) -> Path:
    return run_dir / f'CV-fold_{int(fold)}'


def fold_metrics_path(run_dir: Path, fold: int) -> Path:
    return fold_dir(run_dir, fold) / f'validation-fold_{int(fold)}_metrics.json'


def read_intermediate_values(run_dir: Path, fold: int) -> Dict[int, float]:
    path = fold_dir(run_dir, fold) / INTERMEDIATE_FILENAME
    if not path.exists():
        return {}
    with open(path) as handle:
        return {int(epoch): float(value) for epoch, value in json.load(handle).items()}


def _require_tuning(experiment: Experiment):
    if experiment.tuning is None:
        raise ValueError(f'Experiment {experiment.name!r} has no tuning section.')
    return experiment.tuning


def _tpe_sampler(seed: int, n_startup_trials: int | None = None) -> optuna.samplers.TPESampler:
    kwargs: Dict[str, Any] = {
        'seed': int(seed),
        'multivariate': True,
        'constant_liar': True,
        'warn_independent_sampling': False,
    }
    if n_startup_trials is not None:
        kwargs['n_startup_trials'] = int(n_startup_trials)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            'ignore',
            message=r'Argument ``(?:multivariate|constant_liar)`` is an experimental feature',
            category=ExperimentalWarning,
        )
        return optuna.samplers.TPESampler(**kwargs)


def _storage(storage: str) -> Any:
    # Many SLURM workers open the same SQLite file at once; schema creation can
    # transiently report the database as locked, so connection is retried briefly.
    if not storage.startswith('sqlite'):
        return storage
    last_error: SQLAlchemyOperationalError | None = None
    for attempt in range(8):
        try:
            return optuna.storages.RDBStorage(
                url=storage,
                engine_kwargs={'connect_args': {'timeout': 300}, 'pool_pre_ping': True},
            )
        except SQLAlchemyOperationalError as exc:
            text = str(exc).lower()
            if 'database is locked' not in text and 'already exists' not in text:
                raise
            last_error = exc
            time.sleep(2.0 + attempt)
    if last_error is not None:
        raise last_error
    return storage


def _create_study(
    experiment: Experiment,
    storage: str,
    study_name: str,
    sampler: optuna.samplers.BaseSampler,
) -> optuna.Study:
    return optuna.create_study(
        study_name=study_name,
        directions=[OBJECTIVE_DIRECTIONS[name] for name in _require_tuning(experiment).objectives],
        storage=_storage(storage),
        load_if_exists=True,
        sampler=sampler,
        pruner=optuna.pruners.NopPruner(),  # running trials are pruned by the GPU-pool driver
    )


def _existing_trial_count(storage: str, study_name: str) -> int:
    try:
        study = optuna.load_study(study_name=study_name, storage=_storage(storage))
    except KeyError:
        return 0
    return len(study.trials)


def _build_run_config(experiment: Experiment, trial: optuna.Trial) -> RunConfig:
    return experiment.build(lambda name, suggest_spec: _suggest(trial, name, suggest_spec))


def _suggest(trial: optuna.Trial, name: str, spec: Mapping[str, Any]) -> Any:
    suggest = dict(spec)
    suggest_type = str(suggest.get('type', '')).strip().lower()
    if suggest_type == 'categorical':
        choices = suggest.get('choices')
        if not isinstance(choices, list) or not choices:
            raise ValueError(f"Param {name!r}: categorical requires non-empty list 'choices'.")
        return trial.suggest_categorical(name, choices)
    if suggest_type == 'int':
        low = suggest.get('low')
        high = suggest.get('high')
        if low is None or high is None:
            raise ValueError(f"Param {name!r}: int requires 'low' and 'high'.")
        return trial.suggest_int(
            name,
            int(low),
            int(high),
            step=int(suggest.get('step', 1)),
            log=bool(suggest.get('log', False)),
        )
    if suggest_type == 'float':
        low = suggest.get('low')
        high = suggest.get('high')
        if low is None or high is None:
            raise ValueError(f"Param {name!r}: float requires 'low' and 'high'.")
        step = suggest.get('step')
        if step is not None:
            return trial.suggest_float(name, float(low), float(high), step=float(step))
        return trial.suggest_float(name, float(low), float(high), log=bool(suggest.get('log', False)))
    raise ValueError(f"Param {name!r}: unsupported suggest.type {suggest_type!r}.")


def _prune_collapsed_architecture(config: BioDVNConfig) -> None:
    """Prune sampled geometries whose reductions collapse the promoter profile."""
    if not config.uses_promoter:
        return
    length = reduction_output_length(
        PROFILE_LENGTH - int(config.first_layer_ksize) + 1,
        int(config.interaction_ksize), int(config.reduction_dilation), int(config.n_reductions),
    )
    if length <= 0:
        raise optuna.TrialPruned(f'Architecture collapses the promoter profile to length {length}')


def _trial_config_path(run_dir: Path) -> Path:
    return run_dir / TRIAL_CONFIG_FILENAME


def _write_trial_config(
    run_dir: Path,
    trial_number: int,
    params: Mapping[str, Any],
    run_config: RunConfig,
    config_hash: str,
) -> None:
    _write_json_atomic(
        _trial_config_path(run_dir),
        {
            'trial_number': int(trial_number),
            'params': dict(params),
            'config_hash': config_hash,
            'model': asdict(run_config.model),
            'loss': asdict(run_config.loss),
            'training': asdict(run_config.training),
            'flat': run_config.flat(),
        },
    )


def _run_config_from_payload(payload: Mapping[str, Any]) -> RunConfig:
    return RunConfig(
        model=BioDVNConfig(**dict(payload['model'])),
        loss=LossConfig(**dict(payload['loss'])),
        training=TrainingConfig(**dict(payload['training'])),
    )


def _load_run_config(run_dir: Path) -> RunConfig:
    """Configuration written by ``ask``; fold jobs never resample hyperparameters."""
    with open(_trial_config_path(run_dir)) as handle:
        return _run_config_from_payload(json.load(handle))


def _config_hash(values: Mapping[str, Any]) -> str:
    canonical = json.dumps(dict(values), sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


def _existing_config_hashes(output_dir: Path) -> set[str]:
    hashes: set[str] = set()
    if not output_dir.exists():
        return hashes
    for trial_dir in output_dir.iterdir():
        if not trial_dir.is_dir() or not trial_dir.name.startswith('trial_'):
            continue
        config_path = _trial_config_path(trial_dir)
        if not config_path.exists():
            continue
        with open(config_path) as handle:
            hashes.add(str(json.load(handle)['config_hash']))
    return hashes


def _trial_numbers_with(output_dir: Path, filename: str) -> List[int]:
    if not output_dir.exists():
        return []
    return sorted(
        int(path.name.removeprefix('trial_')) for path in output_dir.glob('trial_*')
        if path.is_dir() and (path / filename).exists()
    )


def _read_json(path: Path) -> Dict[str, Any]:
    with open(path) as handle:
        return json.load(handle)


def _balanced_target_metric(
    per_source: Mapping[str, Mapping[str, Any]],
    target_sources: Sequence[str],
    key: str,
) -> float:
    values = [float(per_source.get(source, {}).get(key, float('nan'))) for source in target_sources]
    if not values or not all(math.isfinite(value) for value in values):
        return float('nan')
    return float(sum(values) / len(values))


def _mean_cohort_probe(run_dir: Path, folds: Sequence[int]) -> float:
    """Mean over folds of the tumor latent's cohort accuracy; NaN, with a note, when a fold was not probed."""
    values: List[float] = []
    for fold in folds:
        path = fold_dir(run_dir, fold) / PROBE_FILE
        if not path.exists():
            print(f'[Tune-tell] {path} is missing; the latent probe of this trial is not reported.', flush=True)
            return float('nan')
        values.append(float(_read_json(path)['tumor']['cohort_balanced_accuracy']))
    return float(sum(values) / len(values))


def _compute_cv_objective(
    run_dir: Path,
    folds: Sequence[int],
    samples: Sequence[SplitSample],
    target_sources: Sequence[str],
) -> Dict[str, Any]:
    """Pooled out-of-fold objective of a finished trial, with fold-level diagnostics."""
    fold_objectives = {
        str(fold): float(_read_json(fold_metrics_path(run_dir, fold)).get(FOLD_OBJECTIVE_KEY, float('nan')))
        for fold in folds
    }
    pooled = pooled_cv_metrics(
        {fold: fold_dir(run_dir, fold) / f'validation-fold_{fold}_predictions_tumor.tsv' for fold in folds},
        {sample.sample: sample.source for sample in samples},
        [sample.sample for sample in samples if sample.is_pht],
        target_sources,
    )
    objective: Dict[str, Any] = {
        POOLED_OBJECTIVE_KEY: pooled[FOLD_OBJECTIVE_KEY],
        # Every target source must contribute; a missing one leaves the objective undefined (NaN).
        POOLED_GVW_R_KEY: _balanced_target_metric(pooled['per_source'], target_sources, 'gvw_r'),
        POOLED_GVW_CRPS_KEY: _balanced_target_metric(pooled['per_source'], target_sources, 'gvw_crps'),
        COHORT_PROBE_KEY: _mean_cohort_probe(run_dir, folds),
        POOLED_DEVIATION_R2_KEY: _balanced_target_metric(
            pooled['per_source'], target_sources, 'deviation_r2',
        ),
        'pooled_per_source': pooled['per_source'],
        'fold_objectives': fold_objectives,
        'fold_objective_mean': _nanmean(list(fold_objectives.values())),
        'fold_objective_std': _nanstd(list(fold_objectives.values())),
    }
    _write_json_atomic(run_dir / OBJECTIVE_FILENAME, objective)
    return objective


def _objective_value(metrics: Mapping[str, Any], key: str) -> float:
    value = metrics.get(key)
    if not _finite_number(value):
        raise ValueError(f'Metrics are missing finite objective {key!r}.')
    return float(value)


def _finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def _nanmean(values: Sequence[float]) -> float:
    finite = [float(value) for value in values if math.isfinite(float(value))]
    if not finite:
        return float('nan')
    return float(sum(finite) / len(finite))


def _nanstd(values: Sequence[float]) -> float:
    finite = [float(value) for value in values if math.isfinite(float(value))]
    if len(finite) < 2:
        return 0.0
    mean = sum(finite) / len(finite)
    return float(math.sqrt(sum((value - mean) ** 2 for value in finite) / (len(finite) - 1)))


def _remove_pending_marker(run_dir: Path) -> None:
    pending = run_dir / PENDING_FILENAME
    try:
        pending.unlink()
    except FileNotFoundError:
        return


def _find_trial(study: optuna.Study, trial_number: int) -> optuna.trial.FrozenTrial | None:
    for trial in study.trials:
        if int(trial.number) == int(trial_number):
            return trial
    return None


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.name}.tmp')
    with open(tmp, 'w') as handle:
        json.dump(payload, handle, indent=2)
    os.replace(tmp, path)
