"""Predict tumor and background expression distributions with trained BioDVN weights."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Sequence

import pandas as pd
import torch

from proteus.data.loaders import inference_loader
from proteus.model import BioDVN, BioDVNConfig, mixture_quantile
from proteus.paths import TRAINED_MODELS_DIR

PREDICTION_COLUMNS = (
    'prediction_mean', 'ci_q5', 'ci_q95',
    'pi_delta', 'pi_gamma', 'gamma_beta', 'pi_normal', 'normal_mean', 'normal_stdev',
)

__all__ = ['load_model', 'predict', 'default_device']


def default_device() -> torch.device:
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def load_model(weights: Path, device: torch.device) -> BioDVN:
    """Load the state dict ``weights`` into a BioDVN built from the architecture JSON beside it (same stem)."""
    config_path = weights.with_suffix('.json')
    if not weights.is_file() or not config_path.is_file():
        released = sorted(path.stem for path in TRAINED_MODELS_DIR.glob('*.pt'))
        raise FileNotFoundError(
            f'A model needs its weights {weights} and architecture config {config_path}. '
            f'Released models in {TRAINED_MODELS_DIR}: {released}.'
        )
    with open(config_path) as handle:
        config = BioDVNConfig(**json.load(handle))
    model = BioDVN(config)
    model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
    return model.to(device).eval()


def _head_columns(outputs: Dict, head: str) -> Dict[str, torch.Tensor]:
    mdn = outputs[f'{head}_mdn']
    quantiles = mixture_quantile(mdn, quantiles=(0.05, 0.95))
    pi = mdn['log_pi'].exp()
    return {
        'prediction_mean': outputs[f'{head}_exp'],
        'ci_q5': quantiles[:, 0],
        'ci_q95': quantiles[:, 1],
        'pi_delta': pi[:, 0],
        'pi_gamma': pi[:, 1],
        'gamma_beta': mdn['gamma_beta'],
        'pi_normal': pi[:, 2],
        'normal_mean': mdn['normal_mu'],
        'normal_stdev': mdn['normal_sigma'],
    }


@torch.no_grad()
def predict(model: BioDVN, zarr_paths: Sequence[Path], out_dir: Path, device: torch.device, workers: int = 0) -> None:
    """Write ``predictions_tumor.tsv`` and ``predictions_background.tsv`` (rows: gene, one block per sample).

    ``workers`` is the number of data-loader processes reading each store
    (0, the default, reads in the calling process); it changes the speed
    of prediction, not its values.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    columns: Dict[str, Dict[str, list]] = {
        head: {name: [] for name in PREDICTION_COLUMNS} for head in ('tumor', 'background')
    }
    genes: List[str] = []
    samples: List[str] = []
    started = time.perf_counter()
    for index, zarr_path in enumerate(zarr_paths, 1):
        sample = zarr_path.name.removesuffix('.zarr')
        loader, gene_names = inference_loader(zarr_path, workers)
        for features in loader:
            outputs = model({key: value.to(device) for key, value in features.items()})
            for head, head_columns in columns.items():
                for name, values in _head_columns(outputs, head).items():
                    head_columns[name].extend(values.detach().cpu().numpy().ravel())
        genes.extend(str(gene) for gene in gene_names)
        samples.extend([sample] * len(gene_names))
        print(f'[{index}/{len(zarr_paths)}] {sample}: {len(gene_names)} genes')
    if zarr_paths:
        elapsed = time.perf_counter() - started
        print(f'Predicted {len(zarr_paths)} samples in {elapsed:.0f} s ({elapsed / len(zarr_paths):.1f} s per sample)')

    for head, head_columns in columns.items():
        frame = pd.DataFrame({**head_columns, 'sample': samples}, index=genes)
        frame.to_csv(out_dir / f'predictions_{head}.tsv', sep='\t')
    print(f'Wrote predictions for {len(zarr_paths)} samples to {out_dir}')
