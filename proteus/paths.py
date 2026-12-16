"""Filesystem locations used by Proteus.

Each location resolves, in order, from an explicit argument, an environment
variable, ``configs/paths.yaml``, and finally a repository-local default.
Relative paths are interpreted relative to the repository root so behaviour
does not depend on the working directory.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Optional

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / 'configs'
DATASETS_DIR = CONFIG_DIR / 'datasets'
PATHS_FILE = CONFIG_DIR / 'paths.yaml'
TRAINED_MODELS_DIR = PROJECT_ROOT / 'trained_models'
DEFAULT_MODEL = 'production_model'

# name -> (environment variable, repository default)
_LOCATIONS: Dict[str, tuple[str, Path]] = {
    'zarr_dir': ('PROTEUS_ZARR_DIR', PROJECT_ROOT / 'data' / 'zarr'),
    'input_dir': ('PROTEUS_INPUT_DIR', PROJECT_ROOT / 'data' / 'inputs'),
    'labels_dir': ('PROTEUS_LABELS_DIR', PROJECT_ROOT / 'labels'),
    'reference_path': (
        'PROTEUS_REFERENCE',
        PROJECT_ROOT / 'reference' / 'MANE.GRCh38.v1.3.UniversalReference.tsv',
    ),
}

__all__ = [
    'PROJECT_ROOT', 'CONFIG_DIR', 'DATASETS_DIR', 'TRAINED_MODELS_DIR', 'DEFAULT_MODEL',
    'project_path', 'model_weights_path', 'resolve_location',
]


def project_path(value: str | os.PathLike[str]) -> Path:
    """Expand ``~``/``$VARS`` and anchor relative paths at the repository root."""
    path = Path(os.path.expandvars(os.path.expanduser(str(value))))
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def model_weights_path(model: str) -> Path:
    """Weights file of ``model``: a path ending in ``.pt``, or the name of a released model in ``trained_models/``."""
    if model.endswith('.pt'):
        return project_path(model)
    return TRAINED_MODELS_DIR / f'{model}.pt'


def _configured_locations() -> Dict[str, str]:
    if not PATHS_FILE.exists():
        return {}
    with open(PATHS_FILE) as handle:
        document = yaml.safe_load(handle) or {}
    if not isinstance(document, dict):
        raise ValueError(f'{PATHS_FILE} must contain a mapping of location names to paths.')
    unknown = sorted(set(document) - set(_LOCATIONS))
    if unknown:
        raise ValueError(f'{PATHS_FILE} has unknown keys {unknown}; allowed: {sorted(_LOCATIONS)}.')
    return {key: str(value) for key, value in document.items() if value is not None}


def resolve_location(name: str, explicit: Optional[str | os.PathLike[str]] = None) -> Path:
    """Resolve one named location (``zarr_dir``, ``input_dir``, ``labels_dir``, ``reference_path``)."""
    if name not in _LOCATIONS:
        raise KeyError(f'Unknown location {name!r}; expected one of {sorted(_LOCATIONS)}.')
    if explicit:
        return project_path(explicit)
    env_var, default = _LOCATIONS[name]
    if os.environ.get(env_var):
        return project_path(os.environ[env_var])
    configured = _configured_locations().get(name)
    if configured:
        return project_path(configured)
    return default
