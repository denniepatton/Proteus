"""Experiment specification: the single source of model, loss and training settings.

An experiment YAML has the sections ``data``, ``model``, ``loss`` and
``training`` (plus ``tuning`` for hyperparameter searches). Every field of the
three hyperparameter sections must be present; each value is either fixed or
an Optuna search space ``{suggest: {type: ..., ...}}``. Training commands
require fully fixed experiments; tuning resolves search spaces per trial.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Type, TypeVar, get_type_hints

import yaml

from proteus.model import BioDVNConfig, LossConfig
from proteus.paths import project_path
from proteus.training.trainer import TrainingConfig

ConfigT = TypeVar('ConfigT')
# Draws one value for a named search space, e.g. from an Optuna trial.
Sampler = Callable[[str, Mapping[str, Any]], Any]


__all__ = ['SourceGroup', 'DataSpec', 'TuningSpec', 'RunConfig', 'Experiment', 'load_experiment']


class ExperimentError(ValueError):
    pass


def _require_mapping(value: Any, context: str) -> Dict[str, Any]:
    if not isinstance(value, dict):
        raise ExperimentError(f'{context} must be a mapping, got {type(value).__name__}.')
    return value


def _check_keys(document: Mapping[str, Any], required: set[str], optional: set[str], context: str) -> None:
    missing = sorted(required - set(document))
    unknown = sorted(set(document) - required - optional)
    if missing:
        raise ExperimentError(f'{context} is missing required keys {missing}.')
    if unknown:
        raise ExperimentError(f'{context} has unknown keys {unknown}.')


@dataclass(frozen=True)
class SourceGroup:
    """Cohorts evaluated as one source.

    ``target`` marks sources of the deployment population (patient tumors);
    only they enter the skill objective and act as the climatology fallback.
    Synthetic and PDX sources are teaching data: trained on and reported, but
    not optimised for.
    """
    cohorts: tuple[str, ...]
    target: bool


@dataclass(frozen=True)
class DataSpec:
    splits: Path
    background_expression: Path
    seed: int
    steps_per_epoch: int
    subsample_frac: Optional[float]
    source_groups: Dict[str, SourceGroup]

    @property
    def cohorts_by_source(self) -> Dict[str, list[str]]:
        return {name: list(group.cohorts) for name, group in self.source_groups.items()}

    @property
    def target_sources(self) -> tuple[str, ...]:
        return tuple(name for name, group in self.source_groups.items() if group.target)

    @staticmethod
    def parse(document: Any) -> 'DataSpec':
        document = _require_mapping(document, 'data')
        _check_keys(
            document, {'splits', 'background_expression', 'seed', 'steps_per_epoch', 'source_groups'},
            {'subsample_frac'}, 'data',
        )
        subsample_frac = document.get('subsample_frac')
        if subsample_frac is not None and not 0.0 < float(subsample_frac) <= 1.0:
            raise ExperimentError(f'data.subsample_frac must be in (0, 1], got {subsample_frac}.')
        groups: Dict[str, SourceGroup] = {}
        for name, group in _require_mapping(document['source_groups'], 'data.source_groups').items():
            group = _require_mapping(group, f'data.source_groups.{name}')
            _check_keys(group, {'cohorts', 'target'}, set(), f'data.source_groups.{name}')
            if not isinstance(group['target'], bool):
                raise ExperimentError(f'data.source_groups.{name}.target must be true or false.')
            groups[str(name)] = SourceGroup(tuple(str(cohort) for cohort in group['cohorts']), group['target'])
        if not any(group.target for group in groups.values()):
            raise ExperimentError('data.source_groups must mark at least one source as target: true.')
        if int(document['steps_per_epoch']) <= 0:
            raise ExperimentError('data.steps_per_epoch must be positive.')
        return DataSpec(
            splits=project_path(document['splits']),
            background_expression=project_path(document['background_expression']),
            seed=int(document['seed']),
            steps_per_epoch=int(document['steps_per_epoch']),
            subsample_frac=None if subsample_frac is None else float(subsample_frac),
            source_groups=groups,
        )


@dataclass(frozen=True)
class TuningSpec:
    """Search settings. ``n_trials`` is the trial budget of the coordinated
    study; the TPE sampler draws the first
    ``n_startup_trials`` configurations at random before modelling.
    ``objectives`` is ``[gvw_crps]``, ``[skill]``, ``[skill, gvw_r]`` or
    ``[deviation_r2, gvw_r]``. Two-objective studies are Pareto searches. In
    them and in ``[gvw_crps]`` studies the report selects the highest-GVW-r
    trial within a fixed tolerance of the best primary objective."""
    n_trials: int
    n_startup_trials: int
    objectives: tuple[str, ...]

    @staticmethod
    def parse(document: Any) -> 'TuningSpec':
        document = _require_mapping(document, 'tuning')
        _check_keys(document, {'n_trials', 'n_startup_trials', 'objectives'}, set(), 'tuning')
        objectives = tuple(str(name) for name in document['objectives'])
        if objectives not in (('gvw_crps',), ('skill',), ('skill', 'gvw_r'), ('deviation_r2', 'gvw_r')):
            raise ExperimentError(
                'tuning.objectives must be [gvw_crps], [skill], [skill, gvw_r] or '
                f'[deviation_r2, gvw_r], got {list(objectives)}.'
            )
        n_startup_trials = int(document['n_startup_trials'])
        if n_startup_trials < 1:
            raise ExperimentError(f'tuning.n_startup_trials must be at least 1, got {n_startup_trials}.')
        return TuningSpec(
            n_trials=int(document['n_trials']), n_startup_trials=n_startup_trials, objectives=objectives,
        )


@dataclass(frozen=True)
class SearchSpace:
    spec: Dict[str, Any]


@dataclass(frozen=True)
class RunConfig:
    model: BioDVNConfig
    loss: LossConfig
    training: TrainingConfig

    def flat(self) -> Dict[str, Any]:
        """All resolved hyperparameters keyed by field name (names are unique across sections)."""
        values: Dict[str, Any] = {}
        for section in (self.model, self.loss, self.training):
            values.update({field.name: getattr(section, field.name) for field in fields(section)})
        return values


def _parse_section(document: Any, config_type: Type[Any], context: str) -> Dict[str, Any]:
    document = _require_mapping(document, context)
    names = {field.name for field in fields(config_type)}
    _check_keys(document, names, set(), context)
    parsed: Dict[str, Any] = {}
    for name, value in document.items():
        if isinstance(value, dict):
            _check_keys(value, {'suggest'}, set(), f'{context}.{name}')
            parsed[name] = SearchSpace(_require_mapping(value['suggest'], f'{context}.{name}.suggest'))
        else:
            parsed[name] = value
    return parsed


def _coerce(value: Any, expected: type, context: str) -> Any:
    if expected is bool:
        if not isinstance(value, bool):
            raise ExperimentError(f'{context} must be true or false, got {value!r}.')
        return value
    if expected is int:
        if isinstance(value, bool) or not float(value).is_integer():
            raise ExperimentError(f'{context} must be an integer, got {value!r}.')
        return int(value)
    if expected is float:
        if isinstance(value, bool):
            raise ExperimentError(f'{context} must be a number, got {value!r}.')
        return float(value)
    if expected is str:
        return str(value)
    raise ExperimentError(f'{context} has unsupported type {expected!r}.')


def _build(config_type: Type[ConfigT], section: Mapping[str, Any], context: str, sampler: Optional[Sampler]) -> ConfigT:
    types = get_type_hints(config_type)
    values: Dict[str, Any] = {}
    for field in fields(config_type):
        raw = section[field.name]
        if isinstance(raw, SearchSpace):
            if sampler is None:
                raise ExperimentError(f'{context}.{field.name} is a search space; run `proteus tune` or fix its value.')
            raw = sampler(field.name, raw.spec)
        values[field.name] = _coerce(raw, types[field.name], f'{context}.{field.name}')
    return config_type(**values)


@dataclass(frozen=True)
class Experiment:
    name: str
    path: Path
    output_dir: Path
    init_weights: Optional[Path]
    data: DataSpec
    model: Dict[str, Any]
    loss: Dict[str, Any]
    training: Dict[str, Any]
    tuning: Optional[TuningSpec]

    @property
    def has_search_space(self) -> bool:
        sections = (self.model, self.loss, self.training)
        return any(isinstance(value, SearchSpace) for section in sections for value in section.values())

    def build(self, sampler: Optional[Sampler] = None) -> RunConfig:
        """Resolve all hyperparameters; ``sampler`` draws values for search spaces."""
        return RunConfig(
            model=_build(BioDVNConfig, self.model, 'model', sampler),
            loss=_build(LossConfig, self.loss, 'loss', sampler),
            training=_build(TrainingConfig, self.training, 'training', sampler),
        )


def load_experiment(path: str | Path) -> Experiment:
    path = project_path(path)
    with open(path) as handle:
        document = _require_mapping(yaml.safe_load(handle), str(path))
    _check_keys(
        document,
        {'name', 'output_dir', 'data', 'model', 'loss', 'training'},
        {'init_weights', 'tuning'},
        str(path),
    )
    init_weights = document.get('init_weights')
    tuning = document.get('tuning')
    return Experiment(
        name=str(document['name']),
        path=path,
        output_dir=project_path(document['output_dir']),
        init_weights=None if init_weights is None else project_path(init_weights),
        data=DataSpec.parse(document['data']),
        model=_parse_section(document['model'], BioDVNConfig, 'model'),
        loss=_parse_section(document['loss'], LossConfig, 'loss'),
        training=_parse_section(document['training'], TrainingConfig, 'training'),
        tuning=None if tuning is None else TuningSpec.parse(tuning),
    )
