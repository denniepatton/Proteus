"""Validation and fold-final evaluation metrics for Proteus training."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from proteus.model.mdn import Y_MAX, mixture_crps, mixture_crps_rows, mixture_quantile

# Temperature of the soft maximum over target sources: a source whose CRPS
# ratio trails the worst by more than ~2 tau barely moves the objective, so
# the search is driven by the weakest target cohort while staying smooth.
SKILL_OBJECTIVE_TAU: float = 0.10
# Fold-final selection objective; validation reports it with a ``val_`` prefix.
FOLD_OBJECTIVE_KEY = 'tumor_skill_objective'
# Rows per CRPS evaluation when scoring prediction tables (bounds peak memory).
POOLED_CRPS_CHUNK_ROWS = 200_000

__all__ = [
    'EvaluationContext', 'GeneClimatology', 'ValidationMetrics', 'write_fold_predictions',
    'write_training_curves', 'summarize_cv', 'skill_objective', 'crps_skill_summary',
    'pooled_source_metrics', 'pooled_cv_metrics', 'FOLD_OBJECTIVE_KEY', 'SKILL_OBJECTIVE_TAU',
    'pearson_r', 'spearman_r', 'compute_regression_metrics', 'gvw_r', 'gvw_rho',
]


@dataclass(frozen=True)
class _Ensemble:
    """Weighted ensemble per gene: ``members`` sorted ascending (0 where
    absent), ``weights`` summing to 1 per gene (0 where absent, all 0 for
    genes without members) and ``half_spread`` = E|X - X'| / 2."""
    gene_index: Mapping[str, int]
    members: np.ndarray
    weights: np.ndarray
    half_spread: np.ndarray

    @staticmethod
    def build(frames: Sequence[pd.DataFrame]) -> '_Ensemble':
        """Each frame (genes x samples) is one source with equal total weight;
        per gene, a source's finite members share its weight equally and
        sources without a finite member of that gene drop out."""
        genes = sorted(set().union(*(frame.index.astype(str) for frame in frames)))
        values, weights = [], []
        for frame in frames:
            block = frame.reindex(genes).to_numpy(dtype=np.float64)
            present = np.isfinite(block)
            count = present.sum(axis=1, keepdims=True)
            values.append(block)
            weights.append(np.where(present, 1.0 / np.maximum(count, 1), 0.0))
        values, weights = np.concatenate(values, axis=1), np.concatenate(weights, axis=1)
        totals = weights.sum(axis=1, keepdims=True)
        weights = np.divide(weights, totals, out=np.zeros_like(weights), where=totals > 0.0)
        present = weights > 0.0
        order = np.argsort(np.where(present, values, np.inf), axis=1, kind='stable')
        members = np.take_along_axis(np.where(present, values, 0.0), order, axis=1)
        weights = np.take_along_axis(weights, order, axis=1)
        # For sorted members with weights w and cumulative weight C before
        # member i: E|X - X'| = 2 * sum_i w_i x_i (2 C_i + w_i - 1).
        before = np.cumsum(weights, axis=1) - weights
        half_spread = np.sum(weights * members * (2.0 * before + weights - 1.0), axis=1)
        half_spread = np.where(totals[:, 0] > 0.0, half_spread, np.nan)
        return _Ensemble({gene: index for index, gene in enumerate(genes)}, members, weights, half_spread)

    def crps(self, genes: Sequence[str], truth: np.ndarray) -> np.ndarray:
        """CRPS = sum_i w_i |x_i - y| - E|X - X'| / 2; NaN for unknown genes or non-finite truth."""
        index = np.fromiter((self.gene_index.get(str(gene), -1) for gene in genes), dtype=np.int64, count=len(genes))
        result = np.full(len(genes), np.nan)
        rows = np.flatnonzero((index >= 0) & np.isfinite(truth))
        for start in range(0, len(rows), POOLED_CRPS_CHUNK_ROWS):
            chunk = rows[start:start + POOLED_CRPS_CHUNK_ROWS]
            gene_rows = index[chunk]
            deviation = np.abs(self.members[gene_rows] - truth[chunk, None])
            result[chunk] = np.sum(self.weights[gene_rows] * deviation, axis=1) - self.half_spread[gene_rows]
        return result


class GeneClimatology:
    """Gene-climatology reference forecast built from training-fold tumor labels.

    The reference for a row of source s is the empirical distribution of its
    gene's training labels in s. A source without training labels (held out
    in leave-one-cohort-out) is referred to the pooled distribution of the
    training target sources, each source weighted equally: what one would
    forecast for a new cohort knowing only typical tumor expression. Model
    skill against this reference is what sample-specific cfDNA evidence adds
    beyond the gene's typical level and spread.
    """

    def __init__(self, source_labels: Mapping[str, pd.DataFrame], target_sources: Sequence[str]):
        self._ensembles = {source: _Ensemble.build([labels]) for source, labels in source_labels.items()}
        training_targets = [source for source in target_sources if source in source_labels]
        self._pooled = _Ensemble.build([source_labels[source] for source in training_targets]) if training_targets else None

    def crps(self, sources: Sequence[Optional[str]], genes: Sequence[str], truth: np.ndarray) -> np.ndarray:
        """Reference CRPS per row; NaN for rows without a source."""
        truth = np.asarray(truth, dtype=np.float64)
        genes = [str(gene) for gene in genes]
        source_array = np.asarray([source if source is not None else '' for source in sources], dtype=object)
        result = np.full(len(genes), np.nan)
        for source in sorted(set(source_array) - {''}):
            ensemble = self._ensembles.get(source, self._pooled)
            if ensemble is None:
                raise ValueError(f'Source {source!r} has no training labels and no training target source '
                                 'provides a pooled climatology.')
            rows = np.flatnonzero(source_array == source)
            result[rows] = ensemble.crps([genes[row] for row in rows], truth[rows])
        return result


def skill_objective(ratio_by_source: Mapping[str, float]) -> float:
    """tau * log sum_s exp(ratio_s / tau): a smooth maximum of the per-source
    model / climatology CRPS ratios (lower is better; < 1 beats climatology)."""
    values = np.asarray(list(ratio_by_source.values()), dtype=np.float64)
    if values.size == 0 or not np.isfinite(values).all():
        return float('nan')
    scaled = values / SKILL_OBJECTIVE_TAU
    peak = float(scaled.max())
    return float(SKILL_OBJECTIVE_TAU * (peak + math.log(float(np.exp(scaled - peak).sum()))))


def _add_crps_sums(
    sums: Dict[str, np.ndarray],
    sources: Sequence[Optional[str]],
    model_crps: np.ndarray,
    reference_crps: np.ndarray,
) -> None:
    """Accumulate (model CRPS sum, reference CRPS sum, rows) per source over rows where both are finite."""
    both = np.isfinite(model_crps) & np.isfinite(reference_crps)
    source_array = np.asarray([source if source is not None else '' for source in sources], dtype=object)
    for source in sorted(set(source_array) - {''}):
        rows = both & (source_array == source)
        totals = sums.setdefault(str(source), np.zeros(3))
        totals += (float(model_crps[rows].sum()), float(reference_crps[rows].sum()), float(rows.sum()))


def crps_skill_summary(
    sums: Mapping[str, np.ndarray],
    target_sources: Sequence[str],
) -> Tuple[Dict[str, Dict[str, float]], float]:
    """Per-source CRPS ratio and skill, plus the skill objective over the target sources present.

    ratio_s = sum CRPS_model / sum CRPS_climatology over all (gene, sample)
    rows of source s, unweighted, so every row counts once: absolute level,
    within-gene dynamics and the spread of the forecast all enter, and genes with no
    sample-specific signal cannot be improved on by memorising their mean.
    skill_s = 1 - ratio_s.
    """
    per_source: Dict[str, Dict[str, float]] = {}
    for source, (model_sum, reference_sum, rows) in sorted(sums.items()):
        if rows <= 0.0 or reference_sum <= 0.0:
            continue
        ratio = float(model_sum / reference_sum)
        per_source[source] = {
            'crps': float(model_sum / rows),
            'climatology_crps': float(reference_sum / rows),
            'crps_ratio': ratio,
            'crps_skill': 1.0 - ratio,
        }
    ratios = {source: per_source[source]['crps_ratio'] for source in target_sources if source in per_source}
    return per_source, skill_objective(ratios)


@dataclass(frozen=True)
class EvaluationContext:
    tumor_variance: Mapping[str, float]
    background_variance: Mapping[str, float]
    source_tumor_variance: Mapping[str, Mapping[str, float]]
    sample_to_cohort: Mapping[str, str]
    sample_to_source: Mapping[str, str]
    climatology: GeneClimatology
    target_sources: Sequence[str]


@dataclass
class _HeadAccumulator:
    pred_mean: List[float] = field(default_factory=list)
    q5: List[float] = field(default_factory=list)
    q95: List[float] = field(default_factory=list)
    truth: List[float] = field(default_factory=list)
    pi_delta: List[float] = field(default_factory=list)
    pi_gamma: List[float] = field(default_factory=list)
    pi_normal: List[float] = field(default_factory=list)
    gamma_beta: List[float] = field(default_factory=list)
    normal_mu: List[float] = field(default_factory=list)
    normal_sigma: List[float] = field(default_factory=list)


class _MaskedR2:
    def __init__(self) -> None:
        self.sum_y = 0.0
        self.sum_y_sq = 0.0
        self.sum_res = 0.0
        self.count = 0.0

    def update(self, prediction: torch.Tensor, truth: torch.Tensor) -> None:
        mask = ~torch.isnan(truth)
        mask_f = mask.float()
        truth_masked = torch.where(mask, truth, torch.zeros_like(truth))
        pred_masked = torch.where(mask, prediction, torch.zeros_like(prediction))
        self.sum_res += (mask_f * torch.square(truth_masked - pred_masked)).sum().item()
        self.sum_y += (mask_f * truth_masked).sum().item()
        self.sum_y_sq += (mask_f * torch.square(truth_masked)).sum().item()
        self.count += mask_f.sum().item()

    def compute(self) -> float:
        if self.count < 1e-8:
            return 0.0
        ss_tot = self.sum_y_sq - (self.sum_y ** 2) / (self.count + 1e-8)
        return float(1.0 - (self.sum_res / (ss_tot + 1e-8)))


class ValidationMetrics:
    """Epoch-level validation metrics; the CRPS skill terms match ``write_fold_predictions``."""

    def __init__(self, context: EvaluationContext):
        self.context = context
        self.tumor_crps_sum = torch.tensor(0.0)
        self.tumor_crps_denom = torch.tensor(0.0)
        self.background_crps_sum = torch.tensor(0.0)
        self.background_crps_denom = torch.tensor(0.0)
        self.group_crps: Dict[str, List[torch.Tensor]] = {}
        self.gvw_r_accum: Dict[str, Dict[str, List[float]]] = {}
        self.skill_sums: Dict[str, np.ndarray] = {}
        self.tumor_r2 = _MaskedR2()

    def update(self, outputs: Mapping[str, Any], labels: Mapping[str, Any], features: Mapping[str, Any]) -> None:
        device = labels['tumor_exp'].device
        gene_names = _names_list(features.get('gene_name'))
        sample_names = _names_list(features.get('sample_name'))

        tumor_weights = _variance_weights(gene_names, self.context.tumor_variance, device)
        crps_sum, crps_denom = mixture_crps(
            outputs['tumor_mdn'], labels['tumor_exp'], sample_weight=tumor_weights,
        )
        self.tumor_crps_sum += crps_sum.cpu()
        self.tumor_crps_denom += crps_denom.cpu()

        if sample_names:
            self._accumulate_source_crps(outputs['tumor_mdn'], labels['tumor_exp'], tumor_weights, sample_names, gene_names)
            self._accumulate_skill(outputs['tumor_mdn'], labels['tumor_exp'], sample_names, gene_names)
        self._accumulate_gvw_r(outputs['tumor_exp'], labels['tumor_exp'], sample_names, gene_names)

        background_weights = _variance_weights(gene_names, self.context.background_variance, device)
        bg_sum, bg_denom = mixture_crps(
            outputs['background_mdn'], labels['background_exp'], sample_weight=background_weights,
        )
        self.background_crps_sum += bg_sum.cpu()
        self.background_crps_denom += bg_denom.cpu()
        self.tumor_r2.update(outputs['tumor_exp'], labels['tumor_exp'])

    def _accumulate_source_crps(
        self,
        mdn_params: Mapping[str, torch.Tensor],
        truth: torch.Tensor,
        default_weights: Optional[torch.Tensor],
        sample_names: Sequence[str],
        gene_names: Sequence[str],
    ) -> None:
        device = truth.device
        group_labels = [self.context.sample_to_source.get(str(sample), 'unknown') for sample in sample_names]
        for group_name in sorted(set(group_labels)):
            if group_name == 'unknown':
                continue
            idx_list = [idx for idx, label in enumerate(group_labels) if label == group_name]
            idx = torch.tensor(idx_list, dtype=torch.long, device=device)
            source_variance = self.context.source_tumor_variance.get(group_name)
            if source_variance is not None and gene_names:
                selected_genes = [str(gene_names[idx_g]) for idx_g in idx_list]
                group_weights = _variance_weights(selected_genes, source_variance, device)
            else:
                group_weights = default_weights[idx] if default_weights is not None else None
            group_mdn = {key: value[idx] for key, value in mdn_params.items()}
            crps_sum, crps_denom = mixture_crps(group_mdn, truth[idx], sample_weight=group_weights)
            if group_name not in self.group_crps:
                self.group_crps[group_name] = [torch.tensor(0.0), torch.tensor(0.0)]
            self.group_crps[group_name][0] += crps_sum.cpu()
            self.group_crps[group_name][1] += crps_denom.cpu()

    def _accumulate_skill(
        self,
        mdn_params: Mapping[str, torch.Tensor],
        truth: torch.Tensor,
        sample_names: Sequence[str],
        gene_names: Sequence[str],
    ) -> None:
        model_crps = mixture_crps_rows(mdn_params, truth).cpu().numpy().astype(np.float64)
        truth_np = truth.detach().view(-1).cpu().numpy().astype(np.float64)
        sources = [self.context.sample_to_source.get(str(sample)) for sample in sample_names]
        reference_crps = self.context.climatology.crps(sources, gene_names, truth_np)
        _add_crps_sums(self.skill_sums, sources, model_crps, reference_crps)

    def _accumulate_gvw_r(
        self,
        prediction: torch.Tensor,
        truth: torch.Tensor,
        sample_names: Sequence[str],
        gene_names: Sequence[str],
    ) -> None:
        if not gene_names:
            return
        truth_np = truth.detach().cpu().float().squeeze(-1).numpy()
        pred_np = prediction.detach().cpu().float().squeeze(-1).numpy()
        group_keys = (
            [self.context.sample_to_source.get(str(sample), 'unknown') for sample in sample_names]
            if sample_names else ['__pooled__'] * len(gene_names)
        )
        for idx, gene_name in enumerate(gene_names):
            truth_value = float(truth_np[idx])
            pred_value = float(pred_np[idx])
            if not (math.isfinite(truth_value) and math.isfinite(pred_value)):
                continue
            group_key = group_keys[idx] if idx < len(group_keys) else '__pooled__'
            keys = ('__pooled__',) if group_key in (None, 'unknown') else (str(group_key), '__pooled__')
            for key in keys:
                gene_stats = self.gvw_r_accum.setdefault(key, {})
                stats = gene_stats.setdefault(str(gene_name), [0, 0.0, 0.0, 0.0, 0.0, 0.0])
                stats[0] += 1
                stats[1] += truth_value
                stats[2] += pred_value
                stats[3] += truth_value * truth_value
                stats[4] += pred_value * pred_value
                stats[5] += truth_value * pred_value

    def compute(self) -> Dict[str, float]:
        metrics: Dict[str, float] = {
            'val_tumor_aggregate_r2': self.tumor_r2.compute(),
            'val_tumor_gvw_crps': _crps_ratio(self.tumor_crps_sum, self.tumor_crps_denom),
            'val_background_gvw_crps': _crps_ratio(self.background_crps_sum, self.background_crps_denom),
        }
        self._add_group_crps(metrics)
        self._add_gvw_r(metrics)
        per_source, objective = crps_skill_summary(self.skill_sums, self.context.target_sources)
        for source, values in per_source.items():
            metrics[f'val_tumor_skill_{source}'] = values['crps_skill']
            metrics[f'val_tumor_crps_ratio_{source}'] = values['crps_ratio']
            metrics[f'val_tumor_source_crps_{source}'] = values['crps']
            metrics[f'val_tumor_climatology_crps_{source}'] = values['climatology_crps']
        metrics[f'val_{FOLD_OBJECTIVE_KEY}'] = objective
        return metrics

    def _add_group_crps(self, metrics: Dict[str, float]) -> None:
        values: List[float] = []
        for group_name, (crps_sum, crps_denom) in sorted(self.group_crps.items()):
            if float(crps_denom.item()) <= 0.0:
                continue
            value = float((crps_sum / crps_denom).item())
            values.append(value)
            metrics[f'val_tumor_gvw_crps_{group_name}'] = value
        if values:
            metrics['val_balanced_tumor_gvw_crps'] = sum(values) / len(values)

    def _gvw_variance_map(self, source_key: str) -> Mapping[str, float]:
        if source_key == '__pooled__':
            return self.context.tumor_variance
        if source_key not in self.context.source_tumor_variance:
            raise KeyError(f'No training-fold tumor variance for validation source {source_key!r}; GVW-r is undefined.')
        return self.context.source_tumor_variance[source_key]

    def _add_gvw_r(self, metrics: Dict[str, float]) -> None:
        # Each gene's r is weighted by its unclipped training-fold variance, as
        # in gvw_r(); genes without positive variance carry no GVW weight.
        source_gvw_r: Dict[str, float] = {}
        for source_key, gene_stats in self.gvw_r_accum.items():
            variance_map = self._gvw_variance_map(source_key)
            r_values: List[float] = []
            variance_weights: List[float] = []
            for gene_name, stats in gene_stats.items():
                n, sx, sy, sx2, sy2, sxy = stats
                if n < 3:
                    continue
                variance = float(variance_map.get(gene_name, 0.0))
                if variance <= 0.0:
                    continue
                x_ss = max(float(n * sx2 - sx * sx), 0.0)
                y_ss = max(float(n * sy2 - sy * sy), 0.0)
                if x_ss <= 1e-12 or y_ss <= 1e-12:
                    continue
                corr = max(min((n * sxy - sx * sy) / math.sqrt(x_ss * y_ss), 1.0), -1.0)
                r_values.append(float(corr))
                variance_weights.append(variance)
            if r_values:
                source_gvw_r[source_key] = sum(r * w for r, w in zip(r_values, variance_weights)) / sum(variance_weights)
            if source_key != '__pooled__' and gene_stats:
                metrics[f'val_n_samples_{source_key}'] = float(max(stats[0] for stats in gene_stats.values()))

        if '__pooled__' in source_gvw_r:
            metrics['val_tumor_gvw_r'] = source_gvw_r['__pooled__']
        per_source_r = [value for key, value in sorted(source_gvw_r.items()) if key != '__pooled__']
        for source_key, value in sorted(source_gvw_r.items()):
            if source_key != '__pooled__':
                metrics[f'val_tumor_gvw_r_{source_key}'] = value
        if per_source_r:
            metrics['val_balanced_tumor_gvw_r'] = sum(per_source_r) / len(per_source_r)
            metrics['val_min_tumor_gvw_r'] = min(per_source_r)


def write_fold_predictions(
    model: nn.Module,
    loader: DataLoader,
    out_dir: Path,
    fold: int,
    device: torch.device,
    context: EvaluationContext,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    (
        tumor, background, all_samples, all_genes,
        tumor_crps_sum, tumor_crps_denom, background_crps_sum, background_crps_denom,
        cohort_crps, source_crps, tfx_labels,
    ) = _run_prediction_inference(model, loader, device, context)

    df_tumor = _build_prediction_df(tumor, all_samples, all_genes)
    df_background = _build_prediction_df(background, all_samples, all_genes)
    sources = [context.sample_to_source.get(str(sample)) for sample in all_samples]
    df_tumor['reference_crps'] = context.climatology.crps(sources, all_genes, df_tumor['truth'].to_numpy(dtype=np.float64))
    df_tumor['tfx'] = tfx_labels
    df_tumor.to_csv(out_dir / f'validation-fold_{fold}_predictions_tumor.tsv', sep='\t')
    df_background.to_csv(out_dir / f'validation-fold_{fold}_predictions_background.tsv', sep='\t')

    metrics: Dict[str, Any] = {
        'fold': int(fold),
        'tumor': _compute_fold_metrics(df_tumor, tumor_crps_sum, tumor_crps_denom),
        'background': _compute_fold_metrics(df_background, background_crps_sum, background_crps_denom),
    }

    per_cohort = _per_group_metrics(
        df_tumor, df_background, all_genes, all_samples,
        context.sample_to_cohort, cohort_crps, context.source_tumor_variance,
    )
    if per_cohort:
        metrics['per_cohort'] = per_cohort

    per_source = _per_group_metrics(
        df_tumor, df_background, all_genes, all_samples,
        context.sample_to_source, source_crps, context.source_tumor_variance,
    )
    skill_sums: Dict[str, np.ndarray] = {}
    _add_crps_sums(skill_sums, sources, _prediction_row_crps(df_tumor), df_tumor['reference_crps'].to_numpy(dtype=np.float64))
    skill_by_source, objective = crps_skill_summary(skill_sums, context.target_sources)
    for source, values in skill_by_source.items():
        per_source[source]['tumor'].update(values)
    metrics[FOLD_OBJECTIVE_KEY] = objective
    metrics['per_source'] = per_source
    metrics.update(_compute_group_summary_metrics(per_source))

    with open(out_dir / f'validation-fold_{fold}_metrics.json', 'w') as handle:
        json.dump(metrics, handle, indent=2)
    _print_fold_summary(fold, metrics, per_source)
    _generate_fold_plots(out_dir, fold, df_tumor, df_background, context.tumor_variance, context.background_variance)
    return metrics


def _series(rows: Sequence[Mapping[str, Any]], key: str) -> np.ndarray:
    return np.asarray([float(row.get(key, float('nan'))) for row in rows], dtype=np.float64)


def _plot_series(axis: Any, x: np.ndarray, y: np.ndarray, label: str, **style: Any) -> bool:
    finite = np.isfinite(x) & np.isfinite(y)
    if not finite.any():
        return False
    axis.plot(x[finite], y[finite], label=label, **style)
    return True


def _finish_axis(axis: Any, title: str, ylabel: str, *, log: bool = False) -> None:
    axis.set_title(title, fontsize=10, loc='left')
    axis.set_xlabel('epoch')
    axis.set_ylabel(ylabel)
    if log:
        axis.set_yscale('log')
    axis.grid(alpha=0.25, linewidth=0.6)
    for side in ('top', 'right'):
        axis.spines[side].set_visible(False)
    if axis.get_legend_handles_labels()[0]:
        axis.legend(frameon=False, fontsize=7)


def write_training_curves(history: Mapping[str, Any], out_dir: Path) -> None:
    """Eight-panel training summary in ``plots/training_curves.png``.

    Top: training objective terms, VAE terms, schedule, train vs validation
    CRPS. Bottom, per validation source: CRPS skill vs gene climatology with
    the selection objective, model vs climatology CRPS, GVW-r and GVW-CRPS.
    """
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    train_rows = list(history.get('train', []))
    if not train_rows:
        return
    epochs = np.asarray(history.get('epoch', range(1, len(train_rows) + 1)), dtype=np.float64)[:len(train_rows)]
    val_rows = list(history.get('validation', []))
    val_epochs = _series(val_rows, 'epoch')
    sources = sorted({
        key.removeprefix('val_tumor_gvw_r_') for row in val_rows for key in row if key.startswith('val_tumor_gvw_r_')
    })
    colors = plt.get_cmap('tab10')

    def source_label(source: str) -> str:
        n_samples = np.nanmax(_series(val_rows, f'val_n_samples_{source}')) if val_rows else float('nan')
        return f'{source} (n={int(n_samples)})' if np.isfinite(n_samples) else source

    fig, axes = plt.subplots(2, 4, figsize=(21, 8.5))
    axis = axes[0, 0]
    for index, (key, label) in enumerate((
        ('loss', 'total'), ('tumor_crps', 'tumor CRPS'), ('background_crps', 'background CRPS'),
    )):
        _plot_series(axis, epochs, _series(train_rows, key), label, color=colors(index), linewidth=1.6)
    _finish_axis(axis, 'Training objective terms', 'loss', log=True)

    axis = axes[0, 1]
    for index, (key, label) in enumerate((
        ('kl_penalty', 'KL penalty (weighted)'), ('kl_loss', 'KL'),
    )):
        _plot_series(axis, epochs, _series(train_rows, key), label, color=colors(index), linewidth=1.4)
    _finish_axis(axis, 'Latent terms', 'loss', log=True)

    axis = axes[0, 2]
    learning_rate = np.asarray(history.get('learning_rate', []), dtype=np.float64)[:len(epochs)]
    _plot_series(axis, epochs[:len(learning_rate)], learning_rate, 'learning rate', color='black', linewidth=1.6)
    _finish_axis(axis, 'Schedule', 'learning rate')
    time_axis = axis.twinx()
    _plot_series(time_axis, epochs, _series(train_rows, 'epoch_time') / 60.0, 'epoch time', color='tab:orange',
                 linewidth=1.0, alpha=0.7)
    time_axis.set_ylabel('epoch time (min)', color='tab:orange')

    axis = axes[0, 3]
    _plot_series(axis, epochs, _series(train_rows, 'tumor_crps'), 'train tumor CRPS (sampled genes)',
                 color='tab:blue', linewidth=1.4)
    _plot_series(axis, val_epochs, _series(val_rows, 'val_tumor_crps'), 'val tumor CRPS', color='tab:blue',
                 linestyle='--', marker='o', markersize=3.5)
    _plot_series(axis, epochs, _series(train_rows, 'background_crps'), 'train background CRPS (sampled genes)',
                 color='tab:green', linewidth=1.4)
    _plot_series(axis, val_epochs, _series(val_rows, 'val_background_crps'), 'val background CRPS', color='tab:green',
                 linestyle='--', marker='o', markersize=3.5)
    _finish_axis(axis, 'Unweighted CRPS: train vs validation', 'CRPS')

    axis = axes[1, 0]
    for index, source in enumerate(sources):
        _plot_series(axis, val_epochs, _series(val_rows, f'val_tumor_skill_{source}'), source_label(source),
                     color=colors(index), marker='o', markersize=3.5)
    _plot_series(axis, val_epochs, 1.0 - _series(val_rows, f'val_{FOLD_OBJECTIVE_KEY}'),
                 '1 - objective (soft-min target skill)', color='black', linewidth=2.0, marker='s', markersize=4)
    axis.axhline(0.0, color='grey', linewidth=0.8, linestyle=':')
    _finish_axis(axis, 'CRPS skill vs gene climatology (> 0 beats it)', 'skill')

    axis = axes[1, 1]
    for index, source in enumerate(sources):
        _plot_series(axis, val_epochs, _series(val_rows, f'val_tumor_source_crps_{source}'), f'{source} model',
                     color=colors(index), marker='o', markersize=3.5)
        _plot_series(axis, val_epochs, _series(val_rows, f'val_tumor_climatology_crps_{source}'), f'{source} climatology',
                     color=colors(index), linestyle=':', linewidth=1.2)
    _finish_axis(axis, 'Validation tumor CRPS: model (solid) vs climatology (dotted)', 'CRPS')

    axis = axes[1, 2]
    for index, source in enumerate(sources):
        _plot_series(axis, val_epochs, _series(val_rows, f'val_tumor_gvw_r_{source}'), source_label(source),
                     color=colors(index), marker='o', markersize=3.5)
    _plot_series(axis, val_epochs, _series(val_rows, 'val_balanced_tumor_gvw_r'), 'balanced', color='black',
                 linewidth=2.0, marker='s', markersize=4)
    _finish_axis(axis, 'Validation GVW-r by source (this fold only)', 'GVW-r')

    axis = axes[1, 3]
    for index, source in enumerate(sources):
        _plot_series(axis, val_epochs, _series(val_rows, f'val_tumor_gvw_crps_{source}'), source,
                     color=colors(index), marker='o', markersize=3.5)
    _finish_axis(axis, 'Validation GVW-CRPS by source', 'GVW-CRPS')

    fig.suptitle(f'Training curves: {out_dir.name}', fontsize=12)
    fig.tight_layout()
    plot_dir = out_dir / 'plots'
    plot_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_dir / 'training_curves.png', dpi=150)
    plt.close(fig)


def _tsv_mdn_params(frame: pd.DataFrame) -> Dict[str, torch.Tensor]:
    """Mixture parameters from the columns of a prediction TSV."""
    def column(name: str) -> torch.Tensor:
        return torch.from_numpy(frame[name].to_numpy(dtype=np.float32)).view(-1, 1)

    pi = torch.from_numpy(frame[['pi_delta', 'pi_gamma', 'pi_normal']].to_numpy(dtype=np.float32))
    return {
        'log_pi': torch.log(pi),
        'gamma_beta': column('gamma_beta'),
        'normal_mu': column('normal_mean'),
        'normal_sigma': column('normal_stdev'),
    }


def _prediction_row_crps(frame: pd.DataFrame) -> np.ndarray:
    crps = np.empty(len(frame), dtype=np.float64)
    for start in range(0, len(frame), POOLED_CRPS_CHUNK_ROWS):
        chunk = frame.iloc[start:start + POOLED_CRPS_CHUNK_ROWS]
        truth = torch.from_numpy(chunk['truth'].to_numpy(dtype=np.float32))
        crps[start:start + len(chunk)] = mixture_crps_rows(_tsv_mdn_params(chunk), truth).numpy()
    return crps


def _within_gene_deviation(group: pd.DataFrame) -> Tuple[float, float]:
    """Deviation R^2 and median SD ratio of within-gene (across-sample) variation.

    Deviation R^2 = 1 - sum (dp - dy)^2 / sum dy^2 over genes with at least two
    samples, where dy and dp are truth and prediction minus their gene means:
    negative values mean the predicted departures from each gene's mean add
    more error than predicting that mean. The SD ratio SD(pred)/SD(truth) per
    gene shows whether predicted within-gene spread is shrunk (< 1) or inflated.
    """
    finite = group[np.isfinite(group['truth']) & np.isfinite(group['prediction_mean'])]
    by_gene = finite.groupby('gene')
    counts = by_gene['truth'].transform('count')
    finite = finite[counts >= 2]
    by_gene = finite.groupby('gene')
    dy = finite['truth'] - by_gene['truth'].transform('mean')
    dp = finite['prediction_mean'] - by_gene['prediction_mean'].transform('mean')
    total = float(np.sum(dy * dy))
    deviation_r2 = 1.0 - float(np.sum((dp - dy) ** 2)) / total if total > 0.0 else float('nan')
    truth_sd = (dy * dy).groupby(finite['gene']).mean() ** 0.5
    pred_sd = (dp * dp).groupby(finite['gene']).mean() ** 0.5
    ratio = (pred_sd / truth_sd)[truth_sd > 0]
    return deviation_r2, float(ratio.median()) if len(ratio) else float('nan')


def pooled_source_metrics(
    predictions: pd.DataFrame,
    sample_to_source: Mapping[str, str],
    pht_samples: Sequence[str],
    target_sources: Sequence[str],
) -> Dict[str, Any]:
    """Per-source metrics and the skill objective over pooled out-of-fold tumor predictions.

    ``predictions`` concatenates fold prediction TSVs (index gene), each
    carrying its fold's ``reference_crps`` (gene-climatology CRPS). The skill
    terms are those of ``crps_skill_summary``. Within a source, GVW weights are
    the population variance of its truth over the source's non-PHT samples
    (PHT truth duplicates the parent PDX): a reporting weight over all held-out
    samples, so per-gene correlations use every out-of-fold sample.
    """
    frame = predictions.copy()
    frame['gene'] = frame.index.astype(str)
    frame['source'] = frame['sample'].map(sample_to_source)
    unknown = sorted(frame.loc[frame['source'].isna(), 'sample'].unique())
    if unknown:
        raise ValueError(f'Prediction samples without a source: {unknown[:5]}')
    frame['crps'] = _prediction_row_crps(frame)
    skill_sums: Dict[str, np.ndarray] = {}
    _add_crps_sums(skill_sums, frame['source'].tolist(), frame['crps'].to_numpy(dtype=np.float64),
                   frame['reference_crps'].to_numpy(dtype=np.float64))
    skill_by_source, objective = crps_skill_summary(skill_sums, target_sources)
    pht = set(pht_samples)

    per_source: Dict[str, Dict[str, float]] = {}
    for source, group in frame.groupby('source'):
        base = group[~group['sample'].isin(pht)]
        counts = base.groupby('gene')['truth'].count()
        variances = base.groupby('gene')['truth'].var(ddof=0)
        variance = {gene: float(value) for gene, value in variances[counts >= 2].items() if value > 0.0}
        weights = group['gene'].map(variance).fillna(0.0).to_numpy(dtype=np.float64)
        crps = group['crps'].to_numpy(dtype=np.float64)
        weighted = np.isfinite(crps) & (weights > 0.0)
        deviation_r2, sd_ratio = _within_gene_deviation(group)
        median_gene_r, median_gene_rho = _median_gene_correlations(group)
        per_source[str(source)] = {
            **skill_by_source.get(str(source), {}),
            'gvw_r': gvw_r(
                group['truth'].to_numpy(), group['prediction_mean'].to_numpy(), group['gene'].tolist(),
                external_var=variance,
            ),
            'gvw_rho': gvw_rho(
                group['truth'].to_numpy(), group['prediction_mean'].to_numpy(), group['gene'].tolist(),
                external_var=variance,
            ),
            'median_gene_r': median_gene_r,
            'median_gene_rho': median_gene_rho,
            'gvw_crps': float(np.sum(crps[weighted] * weights[weighted]) / np.sum(weights[weighted]))
            if weighted.any() else float('nan'),
            'deviation_r2': deviation_r2,
            'sd_ratio': sd_ratio,
            'n_samples': int(group['sample'].nunique()),
            'target': str(source) in target_sources,
        }
    return {FOLD_OBJECTIVE_KEY: objective, 'per_source': per_source}


def pooled_cv_metrics(
    prediction_paths: Mapping[int, Path],
    sample_to_source: Mapping[str, str],
    pht_samples: Sequence[str],
    target_sources: Sequence[str],
) -> Dict[str, Any]:
    """``pooled_source_metrics`` over the tumor prediction TSVs of every held-out fold."""
    predictions = pd.concat(
        [pd.read_csv(path, sep='\t', index_col=0) for _, path in sorted(prediction_paths.items())], axis=0,
    )
    return pooled_source_metrics(predictions, sample_to_source, pht_samples, target_sources)


def summarize_cv(
    out_dir: Path,
    folds: Sequence[int],
    sample_to_source: Mapping[str, str],
    pht_samples: Sequence[str],
    target_sources: Sequence[str],
) -> None:
    """Write ``cv_metrics_summary.tsv`` (per-fold metrics) and ``cv_metrics_summary.json``
    (pooled out-of-fold metrics, the quantity hyperparameter tuning optimises)."""
    rows: List[Dict[str, float]] = []
    for fold in folds:
        with open(out_dir / f'CV-fold_{fold}' / f'validation-fold_{fold}_metrics.json') as handle:
            fold_metrics = json.load(handle)
        row: Dict[str, float] = {'fold': int(fold), FOLD_OBJECTIVE_KEY: float(fold_metrics[FOLD_OBJECTIVE_KEY])}
        for head in ('tumor', 'background'):
            for key in ('n', 'mae', 'rmse', 'r2', 'gvw_crps', 'gene_r2_mean', 'sample_r2_mean', 'quantile_coverage'):
                row[f'{head}_{key}'] = float(fold_metrics[head].get(key, float('nan')))
        for source, values in fold_metrics.get('per_source', {}).items():
            for key in ('crps_skill', 'gvw_r'):
                row[f'{key}_{source}'] = float(values['tumor'].get(key, float('nan')))
        rows.append(row)
    pd.DataFrame(rows).to_csv(out_dir / 'cv_metrics_summary.tsv', sep='\t', index=False)
    pooled = pooled_cv_metrics(
        {fold: out_dir / f'CV-fold_{fold}' / f'validation-fold_{fold}_predictions_tumor.tsv' for fold in folds},
        sample_to_source, pht_samples, target_sources,
    )
    with open(out_dir / 'cv_metrics_summary.json', 'w') as handle:
        json.dump({'pooled': pooled, 'target_sources': list(target_sources)}, handle, indent=2)
    print(f'CV pooled {FOLD_OBJECTIVE_KEY} = {pooled[FOLD_OBJECTIVE_KEY]:.4f}')
    for source, values in pooled['per_source'].items():
        print(f'  {source}: skill={values.get("crps_skill", float("nan")):.4f} gvw_r={values["gvw_r"]:.4f}'
              f'{" (target)" if values["target"] else ""}')


def rankdata(values: np.ndarray) -> np.ndarray:
    return pd.Series(values).rank(method='average').to_numpy(dtype=np.float64)


def pearson_r(truth: np.ndarray, prediction: np.ndarray) -> float:
    truth_centered = truth - float(np.mean(truth))
    pred_centered = prediction - float(np.mean(prediction))
    denom = float(np.sqrt(np.sum(truth_centered * truth_centered) * np.sum(pred_centered * pred_centered)))
    if denom <= 1e-12:
        return float('nan')
    return float(np.clip(np.sum(truth_centered * pred_centered) / denom, -1.0, 1.0))


def spearman_r(truth: np.ndarray, prediction: np.ndarray) -> float:
    return pearson_r(rankdata(truth), rankdata(prediction))


def coverage(truth: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    mask = np.isfinite(truth)
    if mask.sum() == 0:
        return float('nan')
    return float(np.mean((truth[mask] >= lo[mask]) & (truth[mask] <= hi[mask])))


def compute_regression_metrics(truth: np.ndarray, prediction: np.ndarray) -> Dict[str, float]:
    truth = np.asarray(truth, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    mask = np.isfinite(truth) & np.isfinite(prediction)
    if mask.sum() == 0:
        return {'n': 0, 'mae': float('nan'), 'mse': float('nan'), 'rmse': float('nan'), 'r2': float('nan')}
    y = truth[mask]
    yhat = prediction[mask]
    error = yhat - y
    mse = float(np.mean(np.square(error)))
    denom = float(np.sum(np.square(y - float(np.mean(y)))))
    return {
        'n': int(mask.sum()),
        'mae': float(np.mean(np.abs(error))),
        'mse': mse,
        'rmse': float(np.sqrt(mse)),
        'r2': float('nan') if denom <= 1e-12 else float(1.0 - (np.sum(np.square(error)) / denom)),
    }


def gvw_r(
    truth_vec: np.ndarray,
    pred_vec: np.ndarray,
    genes_vec: Sequence[str],
    external_var: Optional[Mapping[str, float]] = None,
) -> float:
    frame = pd.DataFrame({'truth': truth_vec, 'pred': pred_vec, 'gene': genes_vec})
    r_values: List[float] = []
    variances: List[float] = []
    for gene_name, sub_frame in frame.groupby('gene'):
        truth = sub_frame['truth'].to_numpy(dtype=np.float64)
        pred = sub_frame['pred'].to_numpy(dtype=np.float64)
        mask = np.isfinite(truth) & np.isfinite(pred)
        if int(mask.sum()) < 3:
            continue
        r_value = pearson_r(truth[mask], pred[mask])
        variance = float(external_var.get(str(gene_name), 0.0)) if external_var is not None else float(np.var(truth[mask]))
        if not np.isfinite(r_value) and variance > 0.0 and float(np.ptp(pred[mask])) <= 1e-12:
            r_value = 0.0
        if np.isfinite(r_value) and variance > 0.0:
            r_values.append(r_value)
            variances.append(variance)
    if not r_values:
        return float('nan')
    return float(np.average(np.asarray(r_values, dtype=np.float64), weights=np.asarray(variances, dtype=np.float64)))


def gvw_rho(
    truth_vec: np.ndarray,
    pred_vec: np.ndarray,
    genes_vec: Sequence[str],
    external_var: Optional[Mapping[str, float]] = None,
) -> float:
    """Gene-variance-weighted within-gene Spearman correlation."""
    frame = pd.DataFrame({'truth': truth_vec, 'pred': pred_vec, 'gene': genes_vec})
    rho_values: List[float] = []
    variances: List[float] = []
    for gene_name, sub_frame in frame.groupby('gene'):
        truth = sub_frame['truth'].to_numpy(dtype=np.float64)
        pred = sub_frame['pred'].to_numpy(dtype=np.float64)
        mask = np.isfinite(truth) & np.isfinite(pred)
        if int(mask.sum()) < 3:
            continue
        variance = float(external_var.get(str(gene_name), 0.0)) if external_var is not None else float(np.var(truth[mask]))
        if variance <= 0.0:
            continue
        rho = spearman_r(truth[mask], pred[mask])
        if not np.isfinite(rho) and float(np.ptp(pred[mask])) <= 1e-12:
            rho = 0.0
        if np.isfinite(rho):
            rho_values.append(rho)
            variances.append(variance)
    if not rho_values:
        return float('nan')
    return float(np.average(np.asarray(rho_values, dtype=np.float64), weights=np.asarray(variances, dtype=np.float64)))


def _median_gene_correlations(group: pd.DataFrame) -> Tuple[float, float]:
    pearson_values: List[float] = []
    spearman_values: List[float] = []
    for _, gene_rows in group.groupby('gene'):
        truth = gene_rows['truth'].to_numpy(dtype=np.float64)
        pred = gene_rows['prediction_mean'].to_numpy(dtype=np.float64)
        mask = np.isfinite(truth) & np.isfinite(pred)
        if int(mask.sum()) < 3 or float(np.ptp(truth[mask])) <= 1e-12:
            continue
        pearson = pearson_r(truth[mask], pred[mask])
        spearman = spearman_r(truth[mask], pred[mask])
        if not np.isfinite(pearson) and float(np.ptp(pred[mask])) <= 1e-12:
            pearson = 0.0
        if np.isfinite(pearson):
            pearson_values.append(pearson)
        if not np.isfinite(spearman) and float(np.ptp(pred[mask])) <= 1e-12:
            spearman = 0.0
        if np.isfinite(spearman):
            spearman_values.append(spearman)
    return (
        float(np.median(pearson_values)) if pearson_values else float('nan'),
        float(np.median(spearman_values)) if spearman_values else float('nan'),
    )


def _run_prediction_inference(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    context: EvaluationContext,
) -> Tuple[
    _HeadAccumulator, _HeadAccumulator, List[str], List[str],
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    Dict[str, List[torch.Tensor]], Dict[str, List[torch.Tensor]],
    np.ndarray,
]:
    tumor = _HeadAccumulator()
    background = _HeadAccumulator()
    tfx_labels: List[np.ndarray] = []
    all_samples: List[str] = []
    all_genes: List[str] = []
    tumor_crps_sum = torch.tensor(0.0)
    tumor_crps_denom = torch.tensor(0.0)
    background_crps_sum = torch.tensor(0.0)
    background_crps_denom = torch.tensor(0.0)
    cohort_crps: Dict[str, List[torch.Tensor]] = {}
    source_crps: Dict[str, List[torch.Tensor]] = {}

    model.eval()
    with torch.no_grad():
        for features, labels in loader:
            if 'sample_name' not in features or 'gene_name' not in features:
                raise KeyError(
                    "Validation batches are missing 'sample_name'/'gene_name'. "
                    "Pass include_metadata=True when creating the validation DataLoader."
                )
            features_dev = {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in features.items()}
            labels_dev = {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in labels.items()}
            outputs = model(features_dev)
            gene_names = _names_list(features.get('gene_name'))
            sample_names = _names_list(features.get('sample_name'))

            _extend_head_accumulator(tumor, outputs['tumor_mdn'], outputs['tumor_exp'], labels_dev['tumor_exp'])
            _extend_head_accumulator(
                background, outputs['background_mdn'], outputs['background_exp'], labels_dev['background_exp'],
            )
            tumor_weights = _variance_weights(gene_names, context.tumor_variance, device)
            background_weights = _variance_weights(gene_names, context.background_variance, device)
            tumor_sum, tumor_denom = mixture_crps(outputs['tumor_mdn'], labels_dev['tumor_exp'], sample_weight=tumor_weights)
            bg_sum, bg_denom = mixture_crps(
                outputs['background_mdn'], labels_dev['background_exp'], sample_weight=background_weights,
            )
            tumor_crps_sum += tumor_sum.cpu()
            tumor_crps_denom += tumor_denom.cpu()
            background_crps_sum += bg_sum.cpu()
            background_crps_denom += bg_denom.cpu()

            _accumulate_group_crps(
                cohort_crps, sample_names, gene_names, context.sample_to_cohort,
                outputs['tumor_mdn'], labels_dev['tumor_exp'], tumor_weights, device,
                group_var_maps=context.source_tumor_variance,
            )
            _accumulate_group_crps(
                source_crps, sample_names, gene_names, context.sample_to_source,
                outputs['tumor_mdn'], labels_dev['tumor_exp'], None, device,
                group_var_maps=context.source_tumor_variance,
            )
            tfx_labels.append(labels['TFX_label'].float().view(-1).numpy())
            all_samples.extend(sample_names)
            all_genes.extend(gene_names)
    return (
        tumor, background, all_samples, all_genes,
        tumor_crps_sum, tumor_crps_denom, background_crps_sum, background_crps_denom,
        cohort_crps, source_crps, np.concatenate(tfx_labels).astype(np.float64),
    )


def _extend_head_accumulator(
    accumulator: _HeadAccumulator,
    mdn_params: Mapping[str, torch.Tensor],
    prediction_mean: torch.Tensor,
    truth: torch.Tensor,
) -> None:
    quantiles = mixture_quantile(mdn_params, quantiles=(0.05, 0.95))
    pi = mdn_params['log_pi'].exp().cpu().numpy()
    accumulator.pred_mean.extend(prediction_mean.cpu().numpy().flatten())
    accumulator.q5.extend(quantiles[:, 0].cpu().numpy().flatten())
    accumulator.q95.extend(quantiles[:, 1].cpu().numpy().flatten())
    accumulator.truth.extend(truth.cpu().numpy().flatten())
    accumulator.pi_delta.extend(pi[:, 0].flatten())
    accumulator.pi_gamma.extend(pi[:, 1].flatten())
    accumulator.pi_normal.extend(pi[:, 2].flatten())
    accumulator.gamma_beta.extend(mdn_params['gamma_beta'].cpu().numpy().flatten())
    accumulator.normal_mu.extend(mdn_params['normal_mu'].cpu().numpy().flatten())
    accumulator.normal_sigma.extend(mdn_params['normal_sigma'].cpu().numpy().flatten())


def _variance_weights(
    gene_names: Sequence[str],
    variance_map: Mapping[str, float],
    device: torch.device,
) -> Optional[torch.Tensor]:
    if not variance_map or not gene_names:
        return None
    return torch.tensor(
        [float(variance_map.get(str(gene_name), 1.0)) for gene_name in gene_names],
        dtype=torch.float32,
        device=device,
    ).unsqueeze(-1)


def _accumulate_group_crps(
    accumulator: Dict[str, List[torch.Tensor]],
    sample_names: Sequence[str],
    gene_names: Sequence[str],
    group_map: Mapping[str, str],
    mdn_params: Mapping[str, torch.Tensor],
    truth: torch.Tensor,
    default_weights: Optional[torch.Tensor],
    device: torch.device,
    group_var_maps: Mapping[str, Mapping[str, float]],
) -> None:
    if not group_map or not sample_names:
        return
    group_labels = [group_map.get(str(sample), 'unknown') for sample in sample_names]
    for group_name in set(group_labels):
        if group_name == 'unknown':
            continue
        idx_list = [idx for idx, label in enumerate(group_labels) if label == group_name]
        idx = torch.tensor(idx_list, dtype=torch.long, device=device)
        group_variance = group_var_maps.get(group_name)
        if group_variance is not None:
            selected_genes = [str(gene_names[idx_g]) for idx_g in idx_list]
            group_weights = _variance_weights(selected_genes, group_variance, device)
        else:
            group_weights = default_weights[idx] if default_weights is not None else None
        group_mdn = {key: value[idx] for key, value in mdn_params.items()}
        crps_sum, crps_denom = mixture_crps(group_mdn, truth[idx], sample_weight=group_weights)
        if group_name not in accumulator:
            accumulator[group_name] = [torch.tensor(0.0), torch.tensor(0.0)]
        accumulator[group_name][0] += crps_sum.cpu()
        accumulator[group_name][1] += crps_denom.cpu()


def _build_prediction_df(accumulator: _HeadAccumulator, all_samples: Sequence[str], all_genes: Sequence[str]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            'truth': np.asarray(accumulator.truth, dtype=np.float64),
            'prediction_mean': np.asarray(accumulator.pred_mean, dtype=np.float64),
            'ci_q5': np.asarray(accumulator.q5, dtype=np.float64),
            'ci_q95': np.asarray(accumulator.q95, dtype=np.float64),
            'pi_delta': accumulator.pi_delta,
            'pi_gamma': accumulator.pi_gamma,
            'gamma_beta': accumulator.gamma_beta,
            'pi_normal': accumulator.pi_normal,
            'normal_mean': accumulator.normal_mu,
            'normal_stdev': accumulator.normal_sigma,
            'sample': all_samples,
        },
        index=all_genes,
    )


def _compute_fold_metrics(df: pd.DataFrame, crps_sum: torch.Tensor, crps_denom: torch.Tensor) -> Dict[str, Any]:
    metrics = compute_regression_metrics(df['truth'].values, df['prediction_mean'].values)
    metrics['gvw_crps'] = _crps_ratio(crps_sum, crps_denom)
    df_gene = df.copy()
    df_gene['gene'] = df_gene.index.astype(str)
    gene_r2 = _group_spearman_r2(df_gene, 'gene')
    sample_r2 = _group_spearman_r2(df, 'sample')
    metrics['gene_r2_mean'] = float(np.nanmean(gene_r2)) if gene_r2.size else float('nan')
    metrics['gene_r2_median'] = float(np.nanmedian(gene_r2)) if gene_r2.size else float('nan')
    metrics['gene_r2_n'] = int(gene_r2.size)
    metrics['sample_r2_mean'] = float(np.nanmean(sample_r2)) if sample_r2.size else float('nan')
    metrics['sample_r2_median'] = float(np.nanmedian(sample_r2)) if sample_r2.size else float('nan')
    metrics['sample_r2_n'] = int(sample_r2.size)
    metrics['quantile_coverage'] = coverage(df['truth'].values, df['ci_q5'].values, df['ci_q95'].values)
    return metrics


def _per_group_metrics(
    df_tumor: pd.DataFrame,
    df_background: pd.DataFrame,
    all_genes: Sequence[str],
    all_samples: Sequence[str],
    group_map: Mapping[str, str],
    crps_accumulator: Mapping[str, List[torch.Tensor]],
    variance_maps: Mapping[str, Mapping[str, float]],
) -> Dict[str, Dict[str, Any]]:
    if not group_map:
        return {}
    group_arr = np.asarray([group_map.get(str(sample), 'unknown') for sample in all_samples], dtype=object)
    truth_t = df_tumor['truth'].values
    pred_t = df_tumor['prediction_mean'].values
    truth_b = df_background['truth'].values
    pred_b = df_background['prediction_mean'].values
    per_group: Dict[str, Dict[str, Any]] = {}
    for group_name in sorted(set(group_arr)):
        if group_name == 'unknown':
            continue
        mask = group_arr == group_name
        if mask.sum() == 0:
            continue
        tumor_metrics = compute_regression_metrics(truth_t[mask], pred_t[mask])
        background_metrics = compute_regression_metrics(truth_b[mask], pred_b[mask])
        group_genes = [gene for gene, keep in zip(all_genes, mask) if keep]
        tumor_metrics['gvw_r'] = gvw_r(
            truth_t[mask], pred_t[mask], group_genes, external_var=variance_maps.get(str(group_name)),
        )
        background_metrics['gvw_r'] = gvw_r(truth_b[mask], pred_b[mask], group_genes)
        if group_name in crps_accumulator:
            crps_sum, crps_denom = crps_accumulator[str(group_name)]
            tumor_metrics['gvw_crps'] = _crps_ratio(crps_sum, crps_denom)
        per_group[str(group_name)] = {'tumor': tumor_metrics, 'background': background_metrics}
    return per_group


def _compute_group_summary_metrics(per_group: Mapping[str, Mapping[str, Any]]) -> Dict[str, float]:
    crps_values = [float(value['tumor'].get('gvw_crps', float('nan'))) for value in per_group.values()]
    r_values = [float(value['tumor'].get('gvw_r', float('nan'))) for value in per_group.values()]
    finite_crps = [value for value in crps_values if np.isfinite(value)]
    finite_r = [value for value in r_values if np.isfinite(value)]
    return {
        'balanced_tumor_gvw_crps': float(np.mean(finite_crps)) if finite_crps else float('nan'),
        'balanced_tumor_gvw_r': float(np.mean(finite_r)) if finite_r else float('nan'),
        'min_tumor_gvw_r': float(np.min(finite_r)) if finite_r else float('nan'),
    }


def _generate_fold_plots(
    out_dir: Path,
    fold: int,
    df_tumor: pd.DataFrame,
    df_background: pd.DataFrame,
    tumor_variance: Mapping[str, float],
    background_variance: Mapping[str, float],
) -> None:
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plot_dir = out_dir / 'plots'
    plot_dir.mkdir(parents=True, exist_ok=True)
    for head, frame, variance_map in (
        ('tumor', df_tumor, tumor_variance),
        ('background', df_background, background_variance),
    ):
        _plot_true_vs_pred(plt, frame['truth'].values, frame['prediction_mean'].values, head, fold, plot_dir)
        _plot_conditional_means(plt, frame, head, fold, plot_dir)
        _plot_gene_r_hist(plt, frame, variance_map, head, fold, plot_dir)


def _binned_means(x: np.ndarray, y: np.ndarray, edges: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean of x, mean of y and row count per bin of x (bins with rows only)."""
    index = np.digitize(x, edges[1:-1])
    counts = np.bincount(index, minlength=len(edges) - 1)
    keep = counts > 0
    x_mean = np.bincount(index, weights=x, minlength=len(edges) - 1)[keep] / counts[keep]
    y_mean = np.bincount(index, weights=y, minlength=len(edges) - 1)[keep] / counts[keep]
    return x_mean, y_mean, counts[keep]


def _plot_conditional_means(plt: Any, frame: pd.DataFrame, head: str, fold: int, plot_dir: Path) -> None:
    """Conditional means: E[truth | prediction] against the prediction.

    A predicted mean that is unbiased at every level lies on the diagonal in this view even though
    E[prediction | truth] (also drawn, and the shape of a truth-vs-prediction
    scatter) is flattened by regression to the mean whenever the prediction
    explains less than all of the variance; compression is diagnosed here,
    not in the scatter.
    """
    truth = frame['truth'].to_numpy(dtype=np.float64)
    pred = frame['prediction_mean'].to_numpy(dtype=np.float64)
    mask = np.isfinite(truth) & np.isfinite(pred)
    if mask.sum() < 3:
        return
    truth, pred = truth[mask], pred[mask]
    edges = np.arange(0.0, Y_MAX + 0.5, 0.5)
    fig, axis = plt.subplots(figsize=(5.5, 5))
    pred_x, truth_y, counts = _binned_means(pred, truth, edges)
    axis.plot(pred_x, truth_y, marker='o', markersize=3.5, color='tab:blue', label='E[truth | prediction]')
    truth_x, pred_y, _ = _binned_means(truth, pred, edges)
    axis.plot(truth_x, pred_y, marker='s', markersize=3, color='tab:orange', alpha=0.8,
              label='E[prediction | truth] (regression to the mean)')
    upper = float(max(pred_x.max(), truth_x.max())) + 0.5
    axis.plot([0.0, upper], [0.0, upper], color='black', linewidth=1)
    count_axis = axis.twinx()
    count_axis.bar(pred_x, counts, width=0.4, color='grey', alpha=0.2)
    count_axis.set_yscale('log')
    count_axis.set_ylabel('rows per prediction bin', color='grey')
    axis.set_xlim(0.0, upper)
    axis.set_ylim(0.0, upper)
    axis.set_xlabel('prediction (mean) or truth')
    axis.set_ylabel('binned mean')
    axis.set_title(f'Fold {fold} {head}: conditional means of truth and prediction')
    axis.legend(loc='upper left', fontsize=7, frameon=True)
    fig.tight_layout()
    fig.savefig(plot_dir / f'{head}_conditional_means.png', dpi=150)
    plt.close(fig)


def _plot_true_vs_pred(plt: Any, truth: np.ndarray, pred: np.ndarray, head: str, fold: int, plot_dir: Path) -> None:
    mask = np.isfinite(truth) & np.isfinite(pred)
    x_values = truth[mask]
    y_values = pred[mask]
    if x_values.size == 0:
        return
    if x_values.size > 20000:
        idx = np.random.RandomState(0).choice(x_values.size, size=20000, replace=False)
        x_values = x_values[idx]
        y_values = y_values[idx]
    fig = plt.figure(figsize=(5, 5))
    plt.scatter(x_values, y_values, s=3, alpha=0.25, linewidths=0)
    plt.plot([0.0, Y_MAX], [0.0, Y_MAX], color='black', linewidth=1)
    plt.xlim(0.0, Y_MAX)
    plt.ylim(0.0, Y_MAX)
    plt.xlabel('truth')
    plt.ylabel('prediction (mean)')
    plt.title(f'Fold {fold} {head}: true vs pred (mean)')
    stats = _scatter_stats(truth, pred)
    if stats:
        annotation = '\n'.join(f'{key} = {value:.4f}' for key, value in stats.items())
        plt.text(
            0.03, 0.97, annotation, transform=plt.gca().transAxes, fontsize=8,
            verticalalignment='top',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.85, edgecolor='#cccccc'),
            family='monospace',
        )
    plt.tight_layout()
    fig.savefig(plot_dir / f'{head}_true_vs_pred-mean.png', dpi=150)
    plt.close(fig)


def _plot_gene_r_hist(plt: Any, frame: pd.DataFrame, variance_map: Mapping[str, float], head: str, fold: int, plot_dir: Path) -> None:
    frame_tmp = frame.copy()
    frame_tmp['gene'] = frame_tmp.index.astype(str)
    gene_r, gene_names = _group_pearson_r_named(frame_tmp, 'gene')
    if gene_r.size == 0:
        return
    gene_var = np.array([float(variance_map.get(gene, 0.0)) for gene in gene_names], dtype=np.float64)
    groups = [
        (gene_var < 1.0, 'Low [0, 1)', '#3b82f6'),
        ((gene_var >= 1.0) & (gene_var < 3.0), 'Med [1, 3)', '#f59e0b'),
        (gene_var >= 3.0, 'High [3, \u221e)', '#ef4444'),
    ]
    fig, ax = plt.subplots(figsize=(5, 5))
    bins = np.linspace(-1.0, 1.0, 61)
    for mask, label, color in groups:
        r_subset = gene_r[mask]
        if r_subset.size == 0:
            continue
        pct = 100.0 * r_subset.size / gene_r.size
        ax.hist(
            r_subset, bins=bins, alpha=0.55, color=color, density=True,
            label=f'{label} ({pct:.0f}%)', edgecolor='white', linewidth=0.3,
        )
    ax.axvline(0.0, color='black', linestyle='--', linewidth=0.8)
    ax.set_xlim(-1.0, 1.0)
    ax.set_xlabel('gene-level Pearson r')
    ax.set_ylabel('density')
    ax.set_title(f'Fold {fold} {head}: gene Pearson r (mean)')
    ax.legend(loc='upper left', fontsize=8, frameon=True)
    ax.set_box_aspect(1)
    fig.tight_layout()
    fig.savefig(plot_dir / f'{head}-mean_gene_r_hist.png', dpi=150)
    plt.close(fig)


def _group_spearman_r2(frame: pd.DataFrame, group_col: str) -> np.ndarray:
    values: List[float] = []
    for _, sub_frame in frame.groupby(group_col):
        truth = sub_frame['truth'].to_numpy(dtype=np.float64)
        pred = sub_frame['prediction_mean'].to_numpy(dtype=np.float64)
        mask = np.isfinite(truth) & np.isfinite(pred)
        if int(mask.sum()) < 3:
            continue
        r_value = spearman_r(truth[mask], pred[mask])
        if np.isfinite(r_value):
            values.append(r_value * r_value)
    return np.asarray(values, dtype=np.float64)


def _group_pearson_r_named(frame: pd.DataFrame, group_col: str) -> Tuple[np.ndarray, List[str]]:
    names: List[str] = []
    values: List[float] = []
    for group_name, sub_frame in frame.groupby(group_col):
        truth = sub_frame['truth'].to_numpy(dtype=np.float64)
        pred = sub_frame['prediction_mean'].to_numpy(dtype=np.float64)
        mask = np.isfinite(truth) & np.isfinite(pred)
        if int(mask.sum()) < 3:
            continue
        r_value = pearson_r(truth[mask], pred[mask])
        if np.isfinite(r_value):
            names.append(str(group_name))
            values.append(r_value)
    return np.asarray(values, dtype=np.float64), names


def _scatter_stats(truth: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    mask = np.isfinite(truth) & np.isfinite(pred)
    y = truth[mask]
    yhat = pred[mask]
    if y.size < 3:
        return {}
    error = yhat - y
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    return {
        'R²': 1.0 - float(np.sum(error ** 2)) / ss_tot if ss_tot > 1e-12 else float('nan'),
        'Pearson r': pearson_r(y, yhat),
        'Spearman r': spearman_r(y, yhat),
        'MAE': float(np.mean(np.abs(error))),
    }


def _crps_ratio(crps_sum: torch.Tensor, crps_denom: torch.Tensor) -> float:
    return float((crps_sum / crps_denom).item()) if float(crps_denom.item()) > 0.0 else float('nan')


def _names_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value]
    return [str(value)]


def _print_fold_summary(
    fold: int,
    metrics: Mapping[str, Any],
    per_source: Mapping[str, Mapping[str, Any]],
) -> None:
    tumor_metrics = metrics['tumor']
    print(
        f'Fold {fold} tumor metrics: '
        f'gvw_crps={tumor_metrics.get("gvw_crps", float("nan")):.4f} '
        f'gene_r2(mean/med)={tumor_metrics.get("gene_r2_mean", float("nan")):.4f}/'
        f'{tumor_metrics.get("gene_r2_median", float("nan")):.4f} '
        f'sample_r2(mean/med)={tumor_metrics.get("sample_r2_mean", float("nan")):.4f}/'
        f'{tumor_metrics.get("sample_r2_median", float("nan")):.4f}'
    )
    for source, source_data in sorted(per_source.items()):
        tumor = source_data['tumor']
        print(f'  source {source}: skill={tumor.get("crps_skill", float("nan")):.4f} '
              f'gvw_crps={tumor.get("gvw_crps", float("nan")):.4f} gvw_r={tumor.get("gvw_r", float("nan")):.4f}')
    print(f'  {FOLD_OBJECTIVE_KEY}={metrics[FOLD_OBJECTIVE_KEY]:.4f} '
          f'balanced_gvw_r={metrics.get("balanced_tumor_gvw_r", float("nan")):.4f}')
