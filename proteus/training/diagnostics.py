"""Diagnostics of one trained fold, and a table comparing experiments.

Two questions that the accuracy metrics do not answer:

* Which inputs does the model rely on (``input_permutation``)? Each input
  group is exchanged between genes of the same sample, which keeps its
  distribution and the sample's technical character but breaks its link to
  the gene, and the held-out fold is scored again. The loss of accuracy is
  what the model draws from that group.
* What do the latents say about the sample (``latent_probe``)? A linear probe
  reads cohort and tumor fraction from single-gene latents of samples it was
  not fitted on. The tumor latent should describe the gene's state in the
  tumor, so cohort accuracy above chance, or a recoverable tumor fraction,
  means it also carries the type of sample the gene came from.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from proteus.data.loaders import available_cpus, validation_loader
from proteus.data.splits import SplitSample, compute_gene_statistics
from proteus.data.store import open_store
from proteus.model import BioDVN, BioDVNConfig
from proteus.model.mdn import mixture_crps_rows
from proteus.training.evaluation import EvaluationContext, gvw_r, pearson_r
from proteus.training.experiment import Experiment
from proteus.training.workflows import FINAL_WEIGHTS, evaluation_context, load_samples

DIAGNOSTICS_FILE = 'diagnostics.json'
PROBE_FILE = 'latent_probe.json'
# Input groups exchanged between genes, with the feature arrays that move together.
INPUT_GROUPS: Dict[str, Tuple[str, ...]] = {
    'signals': ('TSS_signals',),
    'sequence': ('TSS_nucleotides',),
    'cfdna_scalars': ('TSS_features', 'GB_features'),
    'reference_scalars': ('ref_scalars',),
}
# Probe set: the same number of genes from every sample, and at most this many samples per
# cohort, so that no cohort or sample dominates the fit.
PROBE_SAMPLES_PER_COHORT = 12
PROBE_GENE_BLOCKS = 2
PROBE_BLOCK_GENES = 128
PROBE_BATCH_ROWS = 64
PROBE_FOLDS = 4
# L2 penalty of both probes on standardised latents, per training row.
PROBE_PENALTY = 1e-2

__all__ = [
    'DIAGNOSTICS_FILE', 'PROBE_FILE', 'INPUT_GROUPS', 'input_permutation', 'linear_probe', 'latent_probe', 'write_latent_probe',
    'diagnose_fold', 'compare_experiments',
]


def _used_groups(config: BioDVNConfig) -> List[str]:
    used = {
        'signals': config.uses_signals,
        'sequence': config.uses_sequence,
        'cfdna_scalars': config.uses_tss_scalars or config.uses_gene_body_scalars,
        'reference_scalars': config.uses_reference_scalars,
    }
    return [name for name in INPUT_GROUPS if used[name]]


def _source_scores(
    truth: np.ndarray, prediction: np.ndarray, crps: np.ndarray, genes: np.ndarray, variance: Optional[Mapping[str, float]],
) -> Dict[str, float]:
    labelled = np.isfinite(truth)
    return {
        'crps': float(np.mean(crps[labelled])),
        'mae': float(np.mean(np.abs(prediction[labelled] - truth[labelled]))),
        'gvw_r': gvw_r(truth, prediction, genes, external_var=variance),
    }


@torch.no_grad()
def input_permutation(
    model: BioDVN, loader: DataLoader, context: EvaluationContext, device: torch.device, seed: int,
) -> Dict[str, Any]:
    """Held-out tumor scores with each input group exchanged between genes of the same sample.

    Validation batches hold genes of one sample, so rolling a group by a
    random non-zero shift gives every gene another gene's values from the
    same sample and leaves none in place. Returns, for the intact inputs and
    each exchanged group, per-source CRPS, MAE and GVW-r, their equal mean
    over target sources, and each group's cost against the intact inputs.
    """
    model.eval()
    variants = ['intact', *_used_groups(model.config)]
    predictions: Dict[str, List[np.ndarray]] = {variant: [] for variant in variants}
    row_crps: Dict[str, List[np.ndarray]] = {variant: [] for variant in variants}
    truth: List[np.ndarray] = []
    genes: List[str] = []
    samples: List[str] = []
    generator = torch.Generator().manual_seed(seed)
    for features, labels in loader:
        tensors = {key: value.to(device) for key, value in features.items() if isinstance(value, torch.Tensor)}
        target = labels['tumor_exp'].to(device)
        n_rows = target.shape[0]
        if n_rows < 2:
            raise ValueError('Input permutation needs at least two genes per validation batch.')
        shift = int(torch.randint(1, n_rows, (1,), generator=generator))
        for variant in variants:
            inputs = dict(tensors)
            for key in INPUT_GROUPS.get(variant, ()):
                inputs[key] = torch.roll(tensors[key], shifts=shift, dims=0)
            outputs = model(inputs)
            predictions[variant].append(outputs['tumor_exp'].float().view(-1).cpu().numpy())
            row_crps[variant].append(mixture_crps_rows(outputs['tumor_mdn'], target).cpu().numpy())
        truth.append(labels['tumor_exp'].float().view(-1).numpy())
        genes.extend(str(gene) for gene in features['gene_name'])
        samples.extend(str(sample) for sample in features['sample_name'])

    truth_all = np.concatenate(truth).astype(np.float64)
    genes_all = np.asarray(genes, dtype=object)
    sources = np.asarray([context.sample_to_source.get(sample) for sample in samples], dtype=object)
    result: Dict[str, Any] = {}
    for variant in variants:
        prediction = np.concatenate(predictions[variant]).astype(np.float64)
        crps = np.concatenate(row_crps[variant]).astype(np.float64)
        per_source = {
            str(source): _source_scores(
                truth_all[sources == source], prediction[sources == source], crps[sources == source],
                genes_all[sources == source], context.source_tumor_variance.get(source),
            )
            for source in sorted({source for source in sources if source is not None})
            if np.isfinite(truth_all[sources == source]).any()
        }
        targets = [per_source[source] for source in context.target_sources if source in per_source]
        if not targets:
            raise ValueError(f'The fold holds out no labelled sample of the target sources {list(context.target_sources)}.')
        result[variant] = {
            'per_source': per_source,
            'target_mean': {key: float(np.mean([scores[key] for scores in targets])) for key in ('crps', 'mae', 'gvw_r')},
        }
    intact = result['intact']['target_mean']
    for variant in variants[1:]:
        exchanged = result[variant]['target_mean']
        result[variant]['crps_increase'] = exchanged['crps'] - intact['crps']
        result[variant]['gvw_r_drop'] = intact['gvw_r'] - exchanged['gvw_r']
    return result


def _probe_samples(samples: Sequence[SplitSample]) -> List[SplitSample]:
    """At most PROBE_SAMPLES_PER_COHORT samples per cohort, evenly spaced in split order."""
    by_cohort: Dict[str, List[SplitSample]] = {}
    for sample in samples:
        by_cohort.setdefault(sample.cohort, []).append(sample)
    chosen: List[SplitSample] = []
    for cohort in sorted(by_cohort):
        members = by_cohort[cohort]
        if len(members) > PROBE_SAMPLES_PER_COHORT:
            positions = np.linspace(0, len(members) - 1, PROBE_SAMPLES_PER_COHORT).round().astype(int)
            members = [members[position] for position in positions]
        chosen.extend(members)
    return chosen


def _read_probe_rows(sample: SplitSample, seed: int) -> Tuple[Dict[str, torch.Tensor], float]:
    """PROBE_GENE_BLOCKS contiguous blocks of genes from one store, and the sample's tumor fraction."""
    flat = open_store(sample.zarr_path)['flat']
    n_genes = int(flat['TSS_signals'].shape[0])
    grid = list(range(0, n_genes - PROBE_BLOCK_GENES + 1, PROBE_BLOCK_GENES))
    if len(grid) < PROBE_GENE_BLOCKS:
        raise ValueError(f'{sample.zarr_path} has {n_genes} genes, too few for the latent probe.')
    starts = sorted(random.Random(seed).sample(grid, PROBE_GENE_BLOCKS))
    features = {
        key: torch.from_numpy(np.concatenate([flat[key][start:start + PROBE_BLOCK_GENES] for start in starts]).astype(np.float32))
        for key in ('TSS_signals', 'TSS_nucleotides', 'TSS_features', 'GB_features', 'ref_scalars')
    }
    return features, float(flat['TFX_label'][starts[0]])


def _standardise(train: np.ndarray, test: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mean = train.mean(axis=0)
    scale = np.maximum(train.std(axis=0), 1e-8)
    return (train - mean) / scale, (test - mean) / scale


def _ridge_predict(train: np.ndarray, target: np.ndarray, test: np.ndarray) -> np.ndarray:
    centre = target.mean()
    gram = train.T @ train + PROBE_PENALTY * len(train) * np.eye(train.shape[1])
    return test @ np.linalg.solve(gram, train.T @ (target - centre)) + centre


def _logistic_predict(train: np.ndarray, classes: np.ndarray, test: np.ndarray, n_classes: int) -> np.ndarray:
    """Predicted class of each test row from a class-balanced multinomial logistic regression."""
    x = torch.from_numpy(train)
    y = torch.from_numpy(classes)
    counts = torch.bincount(y, minlength=n_classes).double()
    # Equal total weight per class, so the fit cannot gain by favouring the cohort with the most rows.
    row_weight = (len(y) / (n_classes * counts))[y]
    weight = torch.zeros((train.shape[1], n_classes), dtype=torch.float64, requires_grad=True)
    bias = torch.zeros(n_classes, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([weight, bias], max_iter=200, line_search_fn='strong_wolfe')

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        log_probability = torch.log_softmax(x @ weight + bias, dim=1)
        loss = -(row_weight * log_probability[torch.arange(len(y)), y]).mean() + 0.5 * PROBE_PENALTY * torch.square(weight).sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    with torch.no_grad():
        return (torch.from_numpy(test) @ weight + bias).argmax(dim=1).numpy()


def linear_probe(
    latents: np.ndarray, row_sample: np.ndarray, sample_cohort: Sequence[str], sample_tfx: Sequence[float],
    sample_is_target: Sequence[bool],
) -> Dict[str, Any]:
    """Cohort and tumor fraction read linearly from single-gene latents of samples left out of the fit.

    ``latents`` is (rows, latent size) and ``row_sample`` the sample index of
    each row. Samples are split into PROBE_FOLDS groups within cohort, so
    every held-out row belongs to a sample the probe never saw. Returns the
    balanced cohort accuracy with its chance level, and the correlation
    between each sample's mean predicted tumor fraction and its estimate,
    over all samples and over target-source samples alone. A latent without
    tumor-fraction information gives a correlation at or below zero, not
    zero: a held-out prediction then sits near the mean of the other
    samples, which is lower the higher the held-out value.
    """
    latents = np.asarray(latents, dtype=np.float64)
    cohorts = np.asarray(sample_cohort, dtype=object)
    tfx = np.asarray(sample_tfx, dtype=np.float64)
    is_target = np.asarray(sample_is_target, dtype=bool)
    n_samples = len(cohorts)
    fold_of_sample = np.zeros(n_samples, dtype=int)
    for cohort in np.unique(cohorts):
        members = np.flatnonzero(cohorts == cohort)
        fold_of_sample[members] = np.arange(len(members)) % PROBE_FOLDS
    # A cohort with one sample cannot be both fitted and held out.
    class_names = [cohort for cohort in sorted(np.unique(cohorts)) if int((cohorts == cohort).sum()) >= 2]
    class_of_sample = np.asarray([class_names.index(cohort) if cohort in class_names else -1 for cohort in cohorts])

    predicted_class = np.full(len(latents), -1, dtype=int)
    predicted_tfx = np.full(len(latents), np.nan)
    row_class = class_of_sample[row_sample]
    row_tfx = tfx[row_sample]
    for fold in range(PROBE_FOLDS):
        held_out = fold_of_sample[row_sample] == fold
        if not held_out.any():
            continue
        train, test = _standardise(latents[~held_out], latents[held_out])
        classed = row_class[~held_out] >= 0
        if len(class_names) >= 2:
            predicted_class[held_out] = _logistic_predict(train[classed], row_class[~held_out][classed], test, len(class_names))
        known = np.isfinite(row_tfx[~held_out])
        predicted_tfx[held_out] = _ridge_predict(train[known], row_tfx[~held_out][known], test)

    result: Dict[str, Any] = {'cohorts': class_names, 'cohort_chance': 1.0 / len(class_names) if len(class_names) >= 2 else float('nan')}
    recalls = [float(np.mean(predicted_class[row_class == index] == index)) for index in range(len(class_names))]
    result['cohort_balanced_accuracy'] = float(np.mean(recalls)) if len(class_names) >= 2 else float('nan')
    sample_prediction = np.asarray([np.nanmean(predicted_tfx[row_sample == index]) for index in range(n_samples)])
    for name, subset in (('tfx_sample_r_all', np.isfinite(tfx)), ('tfx_sample_r_target', np.isfinite(tfx) & is_target)):
        result[name] = pearson_r(tfx[subset], sample_prediction[subset]) if int(subset.sum()) >= 3 else float('nan')
    return result


@torch.no_grad()
def latent_probe(
    model: BioDVN, samples: Sequence[SplitSample], target_sources: Sequence[str], device: torch.device, seed: int,
) -> Dict[str, Any]:
    """``linear_probe`` of the tumor and the background latent over genes from every cohort of the split.

    Training samples are included: the probe describes what the latents
    encode, not how well the model predicts. Each sample contributes the same
    seeded blocks of genes, and each cohort at most PROBE_SAMPLES_PER_COHORT samples.
    """
    model.eval()
    probe_samples = _probe_samples(samples)
    latents: Dict[str, List[np.ndarray]] = {'tumor': [], 'background': []}
    row_sample: List[np.ndarray] = []
    tfx: List[float] = []
    for index, sample in enumerate(probe_samples):
        features, sample_tfx = _read_probe_rows(sample, seed + index)
        tfx.append(sample_tfx)
        n_rows = features['TSS_signals'].shape[0]
        row_sample.append(np.full(n_rows, index))
        for start in range(0, n_rows, PROBE_BATCH_ROWS):
            batch = {key: value[start:start + PROBE_BATCH_ROWS].to(device) for key, value in features.items()}
            tumor_latent, background_latent = model.encode(batch)
            latents['tumor'].append(tumor_latent[0].double().cpu().numpy())
            latents['background'].append(background_latent[0].double().cpu().numpy())
    rows = np.concatenate(row_sample)
    cohorts = [sample.cohort for sample in probe_samples]
    is_target = [sample.source in target_sources for sample in probe_samples]
    probe: Dict[str, Any] = {'n_samples': len(probe_samples), 'n_rows': int(len(rows))}
    for name, parts in latents.items():
        probe[name] = linear_probe(np.concatenate(parts), rows, cohorts, tfx, is_target)
    return probe


def write_latent_probe(
    model_config: BioDVNConfig, weights: Path, samples: Sequence[SplitSample], target_sources: Sequence[str], seed: int, out_dir: Path,
) -> Dict[str, Any]:
    """Run ``latent_probe`` on the weights of one trained fold and write ``<out_dir>/latent_probe.json``."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = BioDVN(model_config)
    model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
    probe = latent_probe(model.to(device), samples, target_sources, device, seed)
    with open(out_dir / PROBE_FILE, 'w') as handle:
        json.dump(probe, handle, indent=2)
    return probe


def diagnose_fold(experiment: Experiment, zarr_dir: Path, fold: int, weights: Optional[Path] = None) -> Path:
    """Write ``<output_dir>/CV-fold_<fold>/diagnostics.json`` for that fold's weights.

    The input permutation scores the fold's held-out samples; the latent probe
    uses genes from every cohort of the split.
    """
    run_config = experiment.build()
    samples = load_samples(experiment, zarr_dir)
    val_samples = [sample for sample in samples if sample.fold == fold]
    if not val_samples:
        raise ValueError(f'Fold {fold} has no samples in {experiment.data.splits}.')
    fold_dir = experiment.output_dir / f'CV-fold_{fold}'
    weights = fold_dir / FINAL_WEIGHTS if weights is None else weights
    if not weights.is_file():
        raise FileNotFoundError(f'No weights at {weights}; train the fold first (`proteus train {experiment.path} --fold {fold}`).')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = BioDVN(run_config.model)
    model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
    model.to(device).eval()
    print(f'Diagnosing {weights} on {device}: {len(val_samples)} held-out samples')

    statistics = compute_gene_statistics([sample for sample in samples if sample.fold != fold], experiment.data.background_expression)
    context = evaluation_context(experiment, samples, statistics, val_samples)
    loader = validation_loader(val_samples, seed=experiment.data.seed, num_workers=available_cpus(), subsample_frac=None)
    permutation = input_permutation(model, loader, context, device, experiment.data.seed)
    probe = latent_probe(model, samples, experiment.data.target_sources, device, experiment.data.seed)

    fold_dir.mkdir(parents=True, exist_ok=True)
    out_path = fold_dir / DIAGNOSTICS_FILE
    with open(out_path, 'w') as handle:
        json.dump({
            'experiment': experiment.name, 'fold': int(fold), 'weights': str(weights),
            'input_permutation': permutation, 'latent_probe': probe,
        }, handle, indent=2)
    intact = permutation['intact']['target_mean']
    print(f"  intact: CRPS {intact['crps']:.4f} | GVW-r {intact['gvw_r']:.4f}")
    for group in _used_groups(run_config.model):
        print(f"  {group} exchanged: CRPS {permutation[group]['crps_increase']:+.4f} | GVW-r {-permutation[group]['gvw_r_drop']:+.4f}")
    tumor_probe = probe['tumor']
    print(f"  tumor latent: cohort accuracy {tumor_probe['cohort_balanced_accuracy']:.3f} (chance {tumor_probe['cohort_chance']:.3f}) | "
          f"tumor-fraction r, target samples {tumor_probe['tfx_sample_r_target']:.3f}")
    print(f'Wrote {out_path}')
    return out_path


def _fold_rows(experiment: Experiment) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for metrics_path in sorted(experiment.output_dir.glob('CV-fold_*/validation-fold_*_metrics.json')):
        with open(metrics_path) as handle:
            metrics = json.load(handle)
        per_source = metrics['per_source']
        missing = [source for source in experiment.data.target_sources if source not in per_source]
        # A leave-one-cohort-out fold holds out one target source; a cross-validation fold holds out all of them.
        targets = [per_source[source]['tumor'] for source in experiment.data.target_sources if source in per_source]
        if not targets:
            raise ValueError(f'{metrics_path} has none of the target sources {missing}.')
        row: Dict[str, Any] = {'experiment': experiment.name, 'fold': int(metrics['fold'])}
        for key in ('gvw_crps', 'crps', 'gvw_r', 'mae'):
            row[key] = float(np.mean([scores[key] for scores in targets]))
        diagnostics_path = metrics_path.parent / DIAGNOSTICS_FILE
        if diagnostics_path.is_file():
            with open(diagnostics_path) as handle:
                diagnostics = json.load(handle)
            probe = diagnostics['latent_probe']
            row['tumor_latent_cohort_accuracy'] = probe['tumor']['cohort_balanced_accuracy']
            row['cohort_chance'] = probe['tumor']['cohort_chance']
            row['tumor_latent_tfx_r_target'] = probe['tumor']['tfx_sample_r_target']
            row['background_latent_cohort_accuracy'] = probe['background']['cohort_balanced_accuracy']
            for group in INPUT_GROUPS:
                if group in diagnostics['input_permutation']:
                    row[f'{group}_crps_increase'] = diagnostics['input_permutation'][group]['crps_increase']
                    row[f'{group}_gvw_r_drop'] = diagnostics['input_permutation'][group]['gvw_r_drop']
        rows.append(row)
    return rows


def compare_experiments(experiments: Sequence[Experiment], baseline: Experiment, out_path: Path) -> pd.DataFrame:
    """One row per experiment and finished fold, with differences from ``baseline`` on the same fold.

    Scores are equal means over the target sources held out in the fold:
    ``gvw_crps`` (gene-variance-weighted CRPS, the selection score; lower is
    better), ``crps``, ``gvw_r`` and ``mae``, with the fold's diagnostics when
    ``proteus diagnose`` has run. A final row per experiment averages its
    folds, the differences over the folds it shares with the baseline.
    """
    baseline_by_fold = {row['fold']: row for row in _fold_rows(baseline)}
    if not baseline_by_fold:
        raise FileNotFoundError(f'The baseline {baseline.name} has no finished fold under {baseline.output_dir}.')
    rows: List[Dict[str, Any]] = []
    for experiment in experiments:
        fold_rows = _fold_rows(experiment)
        if not fold_rows:
            print(f'  {experiment.name}: no finished fold under {experiment.output_dir}; left out of the table.')
            continue
        for row in fold_rows:
            reference = baseline_by_fold.get(row['fold'])
            for key in ('gvw_crps', 'gvw_r'):
                row[f'{key}_vs_baseline'] = row[key] - reference[key] if reference is not None else float('nan')
        frame = pd.DataFrame(fold_rows)
        mean_row = {'experiment': experiment.name, 'fold': 'mean', **frame.drop(columns=['experiment', 'fold']).mean(numeric_only=True).to_dict()}
        rows.extend(fold_rows + [mean_row])
    table = pd.DataFrame(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_path, sep='\t', index=False, float_format='%.5f')
    return table
