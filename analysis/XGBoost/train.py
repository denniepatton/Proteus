"""Final XGBoost comparator models from the tuned hyperparameters.

Runs the TDS cross-validation and then trains on every TDS sample, both for
the fixed number of boosting rounds chosen during tuning (the median over
folds of the best trial), so no held-out or validation rows influence either.

    python -m analysis.XGBoost.train --features scalars

Writes to results_training/tuning_runs/xgboost_<features>/: CV-fold_<k>/ out-of-fold
prediction TSVs, cv_summary.json, model.ubj and model_config.json.
"""

from __future__ import annotations

import argparse
import json
from typing import Any, Dict, List, Optional

import numpy as np
import optuna
import pandas as pd
import xgboost as xgb

from proteus.data.loaders import available_cpus
from proteus.data.splits import compute_gene_statistics
from proteus.training.evaluation import gvw_r

from .data import FEATURE_SETS, feature_names, load_rows, load_tds, output_dir, sampling_weights
from .tune import FIXED_PARAMS, MAX_BIN, SAMPLER_PARAMS, pooled_skill, prepare_folds, storage_url

__all__ = ['MODEL_FILE', 'MODEL_CONFIG_FILE']

MODEL_FILE = 'model.ubj'
MODEL_CONFIG_FILE = 'model_config.json'


def _fit(features: np.ndarray, truth: np.ndarray, weight: np.ndarray, params: Dict[str, Any], rounds: int) -> xgb.Booster:
    matrix = xgb.QuantileDMatrix(features, label=truth, weight=weight, max_bin=MAX_BIN, nthread=params['nthread'])
    return xgb.train(params, matrix, num_boost_round=rounds)


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description='Cross-validate and train the tuned XGBoost comparator.')
    parser.add_argument('--features', choices=FEATURE_SETS, required=True)
    parser.add_argument('--zarr-dir', help='Compiled Zarr base directory (default: as for Proteus).')
    parser.add_argument('--seed', type=int, default=23)
    args = parser.parse_args(argv)

    out_dir = output_dir(args.features)
    best = optuna.load_study(study_name=f'xgboost_{args.features}', storage=storage_url(args.features)).best_trial
    rounds = int(np.median(best.user_attrs['rounds']))
    sampler = {name: best.params[name] for name in SAMPLER_PARAMS}
    params = {
        **FIXED_PARAMS, **{name: value for name, value in best.params.items() if name not in SAMPLER_PARAMS},
        'seed': args.seed, 'nthread': available_cpus(),
    }
    print(f'Trial {best.number} (skill objective {best.value:.4f}): {rounds} rounds, {best.params}', flush=True)

    experiment, samples = load_tds(args.zarr_dir)
    targets = experiment.data.target_sources
    rows = load_rows([sample.zarr_path for sample in samples], args.features, labelled_only=True)
    sample_names = np.array(rows.sample_names, dtype=object)

    pooled: Dict[str, List[np.ndarray]] = {key: [] for key in ('truth', 'prediction', 'reference', 'sources', 'genes')}
    for fold in prepare_folds(experiment, samples, rows):
        weight = sampling_weights(rows, fold.train, samples, fold.tumor_variance, **sampler)
        booster = _fit(rows.features[fold.train], rows.truth[fold.train], weight, params, rounds)
        prediction = booster.predict(xgb.DMatrix(rows.features[fold.held_out], nthread=params['nthread']))
        genes = rows.genes[rows.gene_index[fold.held_out]]
        fold_dir = out_dir / f'CV-fold_{fold.number}'
        fold_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {'truth': rows.truth[fold.held_out], 'prediction': prediction, 'sample': sample_names[rows.sample_index[fold.held_out]]},
            index=pd.Index(genes, name='gene'),
        ).to_csv(fold_dir / f'validation-fold_{fold.number}_predictions_tumor.tsv', sep='\t')
        for key, values in zip(pooled, (rows.truth[fold.held_out], prediction, fold.reference, fold.sources, genes)):
            pooled[key].append(values)
        print(f'Fold {fold.number}: {len(fold.held_out):,} held-out rows', flush=True)

    truth, prediction, reference, sources, genes = (np.concatenate(pooled[key]) for key in pooled)
    objective, ratios = pooled_skill(truth, prediction, reference, sources, targets)
    summary = {
        'trial': best.number, 'rounds': rounds, 'params': best.params, 'tumor_skill_objective': objective,
        'per_source': {
            str(source): {
                'crps_skill': 1.0 - ratios[source] if source in ratios else None,
                'gvw_r': gvw_r(truth[sources == source], prediction[sources == source], genes[sources == source]),
            }
            for source in np.unique(sources)
        },
    }
    with open(out_dir / 'cv_summary.json', 'w') as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2), flush=True)

    all_rows = np.arange(len(rows.truth))
    statistics = compute_gene_statistics(samples, experiment.data.background_expression)
    weight = sampling_weights(rows, all_rows, samples, statistics.tumor_variance, **sampler)
    _fit(rows.features, rows.truth, weight, params, rounds).save_model(out_dir / MODEL_FILE)
    with open(out_dir / MODEL_CONFIG_FILE, 'w') as handle:
        json.dump({'features': args.features, 'feature_names': feature_names(args.features), 'rounds': rounds,
                   'params': best.params, 'n_samples': int(np.unique(rows.sample_index).size)}, handle, indent=2)
    print(f'Saved {out_dir / MODEL_FILE}')


if __name__ == '__main__':
    main()
