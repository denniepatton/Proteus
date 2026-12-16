"""Command-line interface: ``python -m proteus <command>`` (or the ``proteus`` script)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional, Sequence

from proteus.paths import DEFAULT_MODEL, model_weights_path, resolve_location

__all__ = ['main']


def _parse_int_list(text: str) -> List[int]:
    return [int(item) for item in text.split(',') if item.strip()]


def _add_zarr_dir(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--zarr-dir', help='Compiled Zarr base directory (default: PROTEUS_ZARR_DIR, configs/paths.yaml, data/zarr).')


def _add_subsample(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--subsample', type=float, help="Fraction of each epoch's batches to run (sanity checks); overrides data.subsample_frac.")


def _add_study(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--storage', help='Optuna storage URL (default: sqlite database in the experiment output_dir).')
    parser.add_argument('--study-name', help='Optuna study name (default: experiment name).')


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog='proteus', description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)

    compile_parser = commands.add_parser('compile', help='Compile precomputed TSS/gene-body profiles into per-sample Zarr stores.')
    compile_parser.add_argument('dataset', help="Dataset YAML path, a name under configs/datasets/, or 'all'.")
    compile_parser.add_argument('--input-dir', help='Base directory for the dataset tss_dir/gb_dir entries.')
    compile_parser.add_argument('--labels-dir', help='Directory containing label TSVs.')
    compile_parser.add_argument('--reference', help='Gene reference TSV.')
    compile_parser.add_argument('--workers', type=int, help='Parallel sample workers (default: available CPUs).')
    compile_parser.add_argument('--overwrite', action='store_true', help='Recompile existing stores.')
    _add_zarr_dir(compile_parser)

    verify_parser = commands.add_parser('verify', help='Validate the compiled Zarr stores of a dataset.')
    verify_parser.add_argument('dataset', help='Dataset YAML path or name under configs/datasets/.')
    _add_zarr_dir(verify_parser)

    predict_parser = commands.add_parser('predict', help='Predict expression distributions with trained weights.')
    predict_parser.add_argument(
        '--model', default=DEFAULT_MODEL,
        help=f'Released model name in trained_models/ (default: {DEFAULT_MODEL}), '
             'or a path to a weights .pt file with its architecture .json beside it.',
    )
    source = predict_parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--dataset', help='Predict every compiled store of this dataset.')
    source.add_argument('--zarr', nargs='+', help='Predict these Zarr stores.')
    predict_parser.add_argument('--out', required=True, help='Output directory for predictions_{tumor,background}.tsv.')
    predict_parser.add_argument('--device', choices=('cpu', 'cuda'), help='Default: cuda when available, otherwise cpu.')
    predict_parser.add_argument('--workers', type=int, help='Data-loader worker processes (default: available CPUs).')
    _add_zarr_dir(predict_parser)

    train_parser = commands.add_parser('train', help='Fixed-schedule cross-validation (one fold or all).')
    train_parser.add_argument('experiment', help='Experiment YAML.')
    train_parser.add_argument('--fold', type=int, help='Train only this held-out fold (one GPU job per fold).')
    _add_zarr_dir(train_parser)
    _add_subsample(train_parser)

    full_parser = commands.add_parser('train-full', help='Fixed-schedule training on all samples (release weights).')
    full_parser.add_argument('experiment', help='Experiment YAML.')
    _add_zarr_dir(full_parser)
    _add_subsample(full_parser)

    diagnose_parser = commands.add_parser(
        'diagnose', help='Input reliance, latent sample-type probe and stem scale of one trained fold.',
    )
    diagnose_parser.add_argument('experiment', help='Experiment YAML.')
    diagnose_parser.add_argument('--fold', type=int, required=True, help='Held-out fold whose weights are diagnosed.')
    diagnose_parser.add_argument('--weights', help='Weights file (default: <output_dir>/CV-fold_<fold>/final_model.pt).')
    _add_zarr_dir(diagnose_parser)

    compare_parser = commands.add_parser('compare', help='Tabulate fold scores and diagnostics of several experiments against a baseline.')
    compare_parser.add_argument('experiments', nargs='+', help='Experiment YAMLs to tabulate.')
    compare_parser.add_argument('--baseline', required=True, help='Experiment YAML that differences are taken against.')
    compare_parser.add_argument('--out', required=True, help='Output TSV.')

    tune_parser = commands.add_parser('tune', help='Optuna hyperparameter search.')
    tune_commands = tune_parser.add_subparsers(dest='tune_command', required=True)
    status = tune_commands.add_parser('status', help='Create the study if needed; print its locations and completed-trial count.')
    status.add_argument('experiment')
    _add_study(status)
    ask = tune_commands.add_parser('ask', help='Propose configurations for a coordinated full-CV round.')
    ask.add_argument('experiment')
    ask.add_argument('--n-configs', type=int, required=True)
    ask.add_argument('--sampler-seed', type=int, default=42)
    _add_study(ask)
    fold = tune_commands.add_parser('fold', help='Train one fold of one coordinated trial.')
    fold.add_argument('experiment')
    fold.add_argument('--trial', type=int, required=True)
    fold.add_argument('--fold', type=int, required=True)
    _add_zarr_dir(fold)
    _add_subsample(fold)
    tell = tune_commands.add_parser('tell', help='Score finished coordinated trials on pooled out-of-fold predictions.')
    tell.add_argument('experiment')
    tell.add_argument('--trials', type=_parse_int_list, help='Comma-separated trial numbers (default: all pending).')
    _add_study(tell)
    _add_zarr_dir(tell)
    report = tune_commands.add_parser('report', help='Regenerate <output_dir>/report/ (trial table and figures).')
    report.add_argument('experiment')
    _add_study(report)

    splits_parser = commands.add_parser(
        'splits', help='Write a leave-one-cohort-out split TSV over every labelled compiled store of the given cohorts.',
    )
    splits_parser.add_argument('--held-out', nargs='+', required=True, help='Cohorts held out in turn (folds 1..K in this order).')
    splits_parser.add_argument('--train-only', nargs='*', default=[], help='Cohorts always in training (Fold 0).')
    splits_parser.add_argument('--out', required=True, help='Output split TSV.')
    _add_zarr_dir(splits_parser)
    return parser


def _compile(args: argparse.Namespace) -> None:
    from proteus.data.compile import compile_dataset, list_datasets, load_dataset_config

    names = list_datasets() if args.dataset == 'all' else [args.dataset]
    for name in names:
        compile_dataset(
            load_dataset_config(name),
            input_dir=resolve_location('input_dir', args.input_dir),
            labels_dir=resolve_location('labels_dir', args.labels_dir),
            reference_path=resolve_location('reference_path', args.reference),
            zarr_dir=resolve_location('zarr_dir', args.zarr_dir),
            overwrite=args.overwrite,
            workers=args.workers or _cpus(),
        )


def _cpus() -> int:
    from proteus.data.loaders import available_cpus

    return available_cpus()


def _verify(args: argparse.Namespace) -> None:
    from proteus.data.compile import load_dataset_config
    from proteus.data.store import dataset_zarr_dir, verify_dataset

    config = load_dataset_config(args.dataset)
    report = verify_dataset(dataset_zarr_dir(resolve_location('zarr_dir', args.zarr_dir), config.name))
    invalid = report[~report['valid']]
    print(f'{len(report) - len(invalid)}/{len(report)} stores valid')
    if len(invalid):
        print(invalid.to_string(index=False))
        sys.exit(1)


def _predict(args: argparse.Namespace) -> None:
    import torch

    from proteus.data.compile import load_dataset_config
    from proteus.data.store import dataset_zarr_dir
    from proteus.inference import default_device, load_model, predict

    if args.dataset:
        store_dir = dataset_zarr_dir(resolve_location('zarr_dir', args.zarr_dir), load_dataset_config(args.dataset).name)
        zarr_paths = sorted(store_dir.glob('*.zarr'))
        if not zarr_paths:
            raise FileNotFoundError(f'No Zarr stores in {store_dir}; run `proteus compile {args.dataset}` first.')
    else:
        zarr_paths = [Path(path).resolve() for path in args.zarr]
    device = torch.device(args.device) if args.device else default_device()
    weights = model_weights_path(args.model)
    workers = _cpus() if args.workers is None else args.workers
    if workers < 0:
        raise ValueError(f'--workers must be 0 or more, got {workers}.')
    print(f'Predicting with {weights} on {device} using {workers} data-loader workers')
    model = load_model(weights, device)
    predict(model, zarr_paths, Path(args.out).resolve(), device, workers)


def _train(args: argparse.Namespace) -> None:
    from proteus.training.experiment import load_experiment
    from proteus.training.workflows import train_cv, train_full

    experiment = load_experiment(args.experiment)
    zarr_dir = resolve_location('zarr_dir', args.zarr_dir)
    subsample = args.subsample if args.subsample is not None else experiment.data.subsample_frac
    if args.command == 'train':
        train_cv(experiment, zarr_dir, folds=None if args.fold is None else [args.fold], subsample_frac=subsample)
    else:
        train_full(experiment, zarr_dir, subsample_frac=subsample)


def _diagnose(args: argparse.Namespace) -> None:
    from proteus.paths import project_path
    from proteus.training.diagnostics import diagnose_fold
    from proteus.training.experiment import load_experiment

    diagnose_fold(
        load_experiment(args.experiment), resolve_location('zarr_dir', args.zarr_dir), args.fold,
        weights=None if args.weights is None else project_path(args.weights),
    )


def _compare(args: argparse.Namespace) -> None:
    from proteus.training.diagnostics import compare_experiments
    from proteus.training.experiment import load_experiment

    table = compare_experiments(
        [load_experiment(path) for path in args.experiments], load_experiment(args.baseline), Path(args.out).resolve(),
    )
    means = table[table['fold'] == 'mean'].drop(columns=['fold'])
    print(means.to_string(index=False, float_format=lambda value: f'{value:.4f}'))
    print(f'Wrote {Path(args.out).resolve()}')


def _splits(args: argparse.Namespace) -> None:
    from proteus.data.splits import build_cohort_splits

    table = build_cohort_splits(resolve_location('zarr_dir', args.zarr_dir), args.held_out, args.train_only)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, sep='\t', index=False)
    summary = table.groupby(['Fold', 'Cohort']).size()
    print(f'Wrote {len(table)} samples to {out}\n{summary.to_string()}')


def _tune(args: argparse.Namespace) -> None:
    from proteus.training import tuning
    from proteus.training.experiment import load_experiment

    experiment = load_experiment(args.experiment)
    storage = getattr(args, 'storage', None) or tuning.default_storage(experiment)
    study_name = getattr(args, 'study_name', None) or experiment.name
    subsample = getattr(args, 'subsample', None)
    if subsample is None:
        subsample = experiment.data.subsample_frac
    if args.tune_command == 'status':
        completed = tuning.status(experiment, storage=storage, study_name=study_name)
        print(f'OUTPUT_DIR={experiment.output_dir}\nSTORAGE={storage}\nSTUDY_NAME={study_name}\nCOMPLETED_TRIALS={completed}', flush=True)
    elif args.tune_command == 'ask':
        trials = tuning.ask(experiment, n_configs=args.n_configs, storage=storage, study_name=study_name, sampler_seed=args.sampler_seed)
        print(f"TRIAL_NUMBERS={','.join(map(str, trials))}", flush=True)
    elif args.tune_command == 'fold':
        tuning.run_trial_fold(
            experiment, resolve_location('zarr_dir', args.zarr_dir), trial_number=args.trial, fold=args.fold,
            subsample_frac=subsample,
        )
    elif args.tune_command == 'tell':
        told = tuning.tell(
            experiment, resolve_location('zarr_dir', args.zarr_dir), trial_numbers=args.trials,
            storage=storage, study_name=study_name,
        )
        print(f"TOLD_TRIAL_NUMBERS={','.join(map(str, told))}", flush=True)
    else:
        print(f'Report written to {tuning.report(experiment, storage=storage, study_name=study_name)}', flush=True)


def main(argv: Optional[Sequence[str]] = None) -> None:
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
    args = _build_parser().parse_args(argv)
    handlers = {
        'compile': _compile, 'verify': _verify, 'predict': _predict,
        'train': _train, 'train-full': _train, 'tune': _tune, 'splits': _splits,
        'diagnose': _diagnose, 'compare': _compare,
    }
    handlers[args.command](args)
