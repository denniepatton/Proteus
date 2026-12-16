"""Predict compiled cohorts with a trained XGBoost comparator.

    python -m analysis.XGBoost.predict --features scalars --datasets PHS CRPC-WCDT BLCA-RA

Writes results_holdout/<XGBoost_scalars | XGBoost_full>/<dataset>/predictions_tumor.tsv
(gene index; ``sample`` and ``prediction`` columns) for every store of each dataset.
"""

from __future__ import annotations

import argparse
from typing import List, Optional

import numpy as np
import pandas as pd
import xgboost as xgb

from proteus.data.loaders import available_cpus
from proteus.data.store import dataset_zarr_dir
from proteus.paths import PROJECT_ROOT, resolve_location

from .data import FEATURE_SETS, load_rows, output_dir
from .train import MODEL_FILE

__all__ = ['RESULT_NAMES']

RESULT_NAMES = {'scalars': 'XGBoost_scalars', 'full': 'XGBoost_full'}
# Samples featurised at once; the full feature set takes about 40 MB per sample.
SAMPLES_PER_BATCH = 32


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description='Predict datasets with the XGBoost comparator.')
    parser.add_argument('--features', choices=FEATURE_SETS, required=True)
    parser.add_argument('--datasets', nargs='+', required=True, help='Dataset names under the Zarr directory.')
    parser.add_argument('--zarr-dir', help='Compiled Zarr base directory (default: as for Proteus).')
    args = parser.parse_args(argv)

    booster = xgb.Booster()
    booster.load_model(output_dir(args.features) / MODEL_FILE)
    zarr_dir = resolve_location('zarr_dir', args.zarr_dir)
    for dataset in args.datasets:
        paths = sorted(dataset_zarr_dir(zarr_dir, dataset).glob('*.zarr'))
        if not paths:
            raise FileNotFoundError(f'No compiled stores for {dataset} under {dataset_zarr_dir(zarr_dir, dataset)}.')
        out_dir = PROJECT_ROOT / 'results_holdout' / RESULT_NAMES[args.features] / dataset
        out_dir.mkdir(parents=True, exist_ok=True)
        tables = []
        for start in range(0, len(paths), SAMPLES_PER_BATCH):
            rows = load_rows(paths[start:start + SAMPLES_PER_BATCH], args.features, labelled_only=False)
            prediction = booster.predict(xgb.DMatrix(rows.features, nthread=available_cpus()))
            tables.append(pd.DataFrame(
                {'sample': np.array(rows.sample_names, dtype=object)[rows.sample_index], 'prediction': prediction.astype(np.float64)},
                index=pd.Index(rows.genes[rows.gene_index], name='gene'),
            ))
        pd.concat(tables).to_csv(out_dir / 'predictions_tumor.tsv', sep='\t')
        print(f'{dataset}: {len(paths)} samples -> {out_dir / "predictions_tumor.tsv"}', flush=True)


if __name__ == '__main__':
    main()
