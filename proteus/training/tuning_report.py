"""Study reports for Proteus hyperparameter searches.

``write_study_report`` writes ``<output_dir>/study_best.json`` and
``<output_dir>/report/``: a per-trial table (``trials.tsv``) and figures of
the optimisation history, parameter importance, parameter slices, per-fold
and per-source results, cross-fold agreement of trial rankings, and the
intermediate validation curves used for pruning. Two-objective studies add the
Pareto front and per-objective importance and slices. In two-objective and
``[gvw_crps]`` studies the selected trial has the highest balanced GVW-r among
those whose primary objective is within the selection tolerance of the best;
``[skill]`` studies select the best primary objective.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import optuna
import pandas as pd

__all__ = [
    'write_study_report', 'selected_trial', 'pareto_trials', 'SELECTION_TOLERANCE', 'GVW_CRPS_TOLERANCE',
    'POOLED_GVW_R_KEY', 'POOLED_GVW_CRPS_KEY', 'COHORT_PROBE_KEY',
]

REPORT_DIR = 'report'
STUDY_BEST_FILENAME = 'study_best.json'
TOP_TRIALS = 20
# PED-ANOVA contrasts the top quantile of trials with the rest; below this
# many completed trials the contrast is too thin to rank parameters.
MIN_TRIALS_FOR_IMPORTANCE = 10
MIN_TRIALS_FOR_AGREEMENT = 5
# Primary-objective tolerance for selection, about the trial-to-trial noise of
# the pooled objectives; wider tolerances are reported as alternatives.
SELECTION_TOLERANCE = 0.01
ALTERNATIVE_TOLERANCES = (0.02, 0.03)
# The balanced GVW-CRPS of three seeds of one configuration spanned 0.002 (production) to 0.004 (TDS)
# over two folds in the stage 1 screen; differences inside that range are not a ranking.
GVW_CRPS_TOLERANCE = 0.004
GVW_R_COLUMN = 'objective_gvw_r'
# Equal means over target sources of the pooled out-of-fold GVW-r and GVW-CRPS, written to every
# trial's cv_objective.json whatever the study optimises.
POOLED_GVW_R_KEY = 'pooled_tumor_balanced_gvw_r'
POOLED_GVW_CRPS_KEY = 'pooled_tumor_balanced_gvw_crps'
# Mean over folds of the balanced accuracy with which a linear probe reads the cohort from
# single-gene tumor latents (`diagnostics.latent_probe`); reported beside the objectives.
COHORT_PROBE_KEY = 'tumor_latent_cohort_accuracy'
COHORT_PROBE_COLUMN = 'tumor_latent_cohort_accuracy'
BALANCED_GVW_R_COLUMN = 'balanced_gvw_r'
BALANCED_GVW_CRPS_COLUMN = 'balanced_gvw_crps'
_PRIMARY_NAMES = {'skill': 'skill objective', 'deviation_r2': 'balanced deviation R^2', 'gvw_crps': 'balanced GVW-CRPS'}
_SUMMARY_KEYS = {'skill': 'skill_objective', 'deviation_r2': 'balanced_deviation_r2', 'gvw_crps': 'balanced_gvw_crps'}
_COMPLETE = optuna.trial.TrialState.COMPLETE


def _selection_rule(objectives: Sequence[str]) -> tuple[float, Optional[str]]:
    """Primary-objective tolerance and the column that breaks ties inside it (None: best primary objective)."""
    if len(objectives) == 2:
        return SELECTION_TOLERANCE, GVW_R_COLUMN
    if tuple(objectives) == ('gvw_crps',):
        return GVW_CRPS_TOLERANCE, BALANCED_GVW_R_COLUMN
    return SELECTION_TOLERANCE, None


def write_study_report(study: optuna.Study, output_dir: Path, folds: Sequence[int], objectives: Sequence[str]) -> None:
    """``objectives`` are the experiment's ``tuning.objectives``, which name the primary objective and set the selection rule."""
    primary = str(objectives[0])
    tolerance, tie_break = _selection_rule(objectives)
    report_dir = output_dir / REPORT_DIR
    report_dir.mkdir(parents=True, exist_ok=True)
    table = _trials_table(study, output_dir, folds)
    table.to_csv(report_dir / 'trials.tsv', sep='\t', index=False)
    complete = table[table['state'] == _COMPLETE.name]
    if complete.empty:
        return
    multi_objective = GVW_R_COLUMN in complete.columns
    maximize_primary = study.directions[0] == optuna.study.StudyDirection.MAXIMIZE
    primary_name = _PRIMARY_NAMES[primary]
    primary_axis = f'{primary_name} ({"higher" if maximize_primary else "lower"} is better)'
    _write_best(study, complete, output_dir, maximize_primary, primary, tolerance, tie_break)

    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.alpha': 0.25})
    _plot_history(plt, table, report_dir, maximize_primary, primary_axis)
    _plot_importance(plt, study, report_dir, 0, primary_name, 'param_importance.png')
    selected = selected_trial(complete, tolerance, maximize_primary, tie_break)
    _plot_slices(plt, table, report_dir, 'objective', primary_axis, selected, 'param_slices.png')
    if multi_objective:
        _plot_pareto(plt, complete, report_dir, maximize_primary)
        _plot_importance(plt, study, report_dir, 1, 'balanced GVW-r', 'param_importance_gvw_r.png')
        _plot_slices(plt, table, report_dir, GVW_R_COLUMN, 'balanced GVW-r (higher is better)', selected,
                     'param_slices_gvw_r.png')
    _plot_folds(plt, complete, folds, report_dir, maximize_primary)
    _plot_sources(plt, complete, report_dir, maximize_primary)
    _plot_intermediate(plt, table, output_dir, folds, report_dir, maximize_primary)


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    with open(path) as handle:
        return json.load(handle)


def _trials_table(study: optuna.Study, output_dir: Path, folds: Sequence[int]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for trial in study.trials:
        run_dir = output_dir / f'trial_{trial.number:05d}'
        values = trial.values if trial.values is not None else [float('nan')] * len(study.directions)
        row: Dict[str, Any] = {'trial': trial.number, 'state': trial.state.name, 'objective': values[0]}
        if len(study.directions) == 2:
            row[GVW_R_COLUMN] = values[1]
        row['duration_h'] = trial.duration.total_seconds() / 3600.0 if trial.duration is not None else float('nan')
        row.update({f'param_{name}': value for name, value in trial.params.items()})
        objective = _read_json(run_dir / 'cv_objective.json')
        if objective is not None:
            row[BALANCED_GVW_R_COLUMN] = objective.get(POOLED_GVW_R_KEY, float('nan'))
            row[BALANCED_GVW_CRPS_COLUMN] = objective.get(POOLED_GVW_CRPS_KEY, float('nan'))
            row[COHORT_PROBE_COLUMN] = objective.get(COHORT_PROBE_KEY, float('nan'))
            for source, values in objective.get('pooled_per_source', {}).items():
                row[f'crps_skill_{source}'] = values.get('crps_skill', float('nan'))
                row[f'gvw_r_{source}'] = values.get('gvw_r', float('nan'))
                row[f'gvw_rho_{source}'] = values.get('gvw_rho', float('nan'))
                row[f'median_gene_r_{source}'] = values.get('median_gene_r', float('nan'))
                row[f'median_gene_rho_{source}'] = values.get('median_gene_rho', float('nan'))
                row[f'gvw_crps_{source}'] = values.get('gvw_crps', float('nan'))
                row[f'dev_r2_{source}'] = values.get('deviation_r2', float('nan'))
                row[f'sd_ratio_{source}'] = values.get('sd_ratio', float('nan'))
            for fold in folds:
                row[f'fold_{fold}'] = objective.get('fold_objectives', {}).get(str(fold), float('nan'))
        abandoned = _read_json(run_dir / 'abandoned.json')
        if abandoned is not None:
            row['abandoned_reason'] = abandoned.get('reason', '')
        rows.append(row)
    table = pd.DataFrame(rows)
    if table.empty:
        return pd.DataFrame(columns=['trial', 'state', 'objective', 'duration_h'])
    maximize_primary = study.directions[0] == optuna.study.StudyDirection.MAXIMIZE
    return table.sort_values(
        ['objective', 'trial'], ascending=[not maximize_primary, True], na_position='last',
    ).reset_index(drop=True)


def pareto_trials(complete: pd.DataFrame, maximize_primary: bool = False) -> List[int]:
    """Trials not dominated in the primary objective and balanced GVW-r."""
    objective = complete['objective'].to_numpy(dtype=np.float64)
    gvw_r = complete[GVW_R_COLUMN].to_numpy(dtype=np.float64)
    front = []
    for index, trial in enumerate(complete['trial']):
        primary_better = objective >= objective[index] if maximize_primary else objective <= objective[index]
        primary_strict = objective > objective[index] if maximize_primary else objective < objective[index]
        dominated = np.any(primary_better & (gvw_r >= gvw_r[index])
                           & (primary_strict | (gvw_r > gvw_r[index])))
        if not dominated:
            front.append(int(trial))
    return sorted(front)


def selected_trial(
    complete: pd.DataFrame,
    tolerance: float,
    maximize_primary: bool = False,
    tie_break: Optional[str] = GVW_R_COLUMN,
) -> pd.Series:
    """Highest ``tie_break`` (a balanced GVW-r column) within ``tolerance`` of the best primary objective.

    Without that column the trial with the best primary objective is returned.
    """
    if tie_break is None or tie_break not in complete.columns:
        index = complete['objective'].idxmax() if maximize_primary else complete['objective'].idxmin()
        return complete.loc[index]
    if maximize_primary:
        eligible = complete[complete['objective'] >= complete['objective'].max() - tolerance]
    else:
        eligible = complete[complete['objective'] <= complete['objective'].min() + tolerance]
    return eligible.sort_values(
        [tie_break, 'objective'], ascending=[False, not maximize_primary], na_position='last',
    ).iloc[0]


def _trial_summary(study: optuna.Study, row: pd.Series, primary: str, tie_break: Optional[str]) -> Dict[str, Any]:
    trial = study.trials[int(row['trial'])]
    summary: Dict[str, Any] = {'number': int(row['trial']), _SUMMARY_KEYS[primary]: float(row['objective'])}
    if tie_break is not None and tie_break in row.index:
        summary['balanced_gvw_r'] = float(row[tie_break])
    summary['params'] = dict(trial.params)
    return summary


def _write_best(
    study: optuna.Study,
    complete: pd.DataFrame,
    output_dir: Path,
    maximize_primary: bool,
    primary: str,
    tolerance: float,
    tie_break: Optional[str],
) -> None:
    best_index = complete['objective'].idxmax() if maximize_primary else complete['objective'].idxmin()
    best_primary = complete.loc[best_index]
    best_key = f'best_{primary}_trial'
    payload: Dict[str, Any] = {
        'study_name': study.study_name,
        'directions': [direction.name.lower() for direction in study.directions],
        'n_trials': len(study.trials),
        'n_complete': len(complete),
        best_key: _trial_summary(study, best_primary, primary, tie_break),
    }
    if tie_break is not None and tie_break in complete.columns:
        payload['selection_tolerance'] = tolerance
        payload['selected_trial'] = _trial_summary(
            study, selected_trial(complete, tolerance, maximize_primary, tie_break), primary, tie_break,
        )
        payload['alternatives'] = {
            f'{wider:g}': _trial_summary(
                study, selected_trial(complete, wider, maximize_primary, tie_break), primary, tie_break,
            )
            for wider in (2 * tolerance, 3 * tolerance)
        }
    if GVW_R_COLUMN in complete.columns:
        payload['pareto_trials'] = pareto_trials(complete, maximize_primary)
    tmp = output_dir / f'{STUDY_BEST_FILENAME}.tmp'
    with open(tmp, 'w') as handle:
        json.dump(payload, handle, indent=2)
    os.replace(tmp, output_dir / STUDY_BEST_FILENAME)


def _plot_pareto(
    plt: Any,
    complete: pd.DataFrame,
    report_dir: Path,
    maximize_primary: bool,
) -> None:
    front = complete[complete['trial'].isin(pareto_trials(complete, maximize_primary))].sort_values('objective')
    best = float(complete['objective'].max() if maximize_primary else complete['objective'].min())
    fig, axis = plt.subplots(figsize=(7.5, 5.5))
    scatter = axis.scatter(complete['objective'], complete[GVW_R_COLUMN], c=complete['trial'], cmap='plasma', s=30,
                           edgecolor='black', linewidth=0.3, zorder=3)
    axis.step(front['objective'], front[GVW_R_COLUMN], where='post', color='black', linewidth=1.2, label='Pareto front')
    for tolerance, style in ((SELECTION_TOLERANCE, '-'),) + tuple((value, ':') for value in ALTERNATIVE_TOLERANCES):
        boundary = best - tolerance if maximize_primary else best + tolerance
        axis.axvline(boundary, color='grey', linestyle=style, linewidth=0.9)
        row = selected_trial(complete, tolerance, maximize_primary)
        axis.annotate(f't{int(row["trial"])} (tol={tolerance:g})', (row['objective'], row[GVW_R_COLUMN]),
                      textcoords='offset points', xytext=(6, 4), fontsize=7)
    chosen = selected_trial(complete, SELECTION_TOLERANCE, maximize_primary)
    axis.scatter([chosen['objective']], [chosen[GVW_R_COLUMN]], marker='*', s=220, color='crimson', zorder=4,
                 label=f'selected (within {SELECTION_TOLERANCE:g} of the best primary objective)')
    fig.colorbar(scatter, ax=axis, label='trial')
    primary_label = 'balanced pooled deviation R^2' if maximize_primary else 'pooled skill objective'
    axis.set_xlabel(f'{primary_label} ({"higher" if maximize_primary else "lower"} is better)')
    axis.set_ylabel('balanced pooled GVW-r (higher is better)')
    axis.set_title(f'{primary_label} vs balanced GVW-r', loc='left')
    axis.legend(frameon=False, fontsize=8, loc='lower right')
    _save(plt, fig, report_dir / 'pareto_front.png')


def _save(plt: Any, fig: Any, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_history(
    plt: Any,
    table: pd.DataFrame,
    report_dir: Path,
    maximize_primary: bool,
    primary_label: str,
) -> None:
    complete = table[table['state'] == _COMPLETE.name].sort_values('trial')
    fig, axis = plt.subplots(figsize=(9, 4.5))
    scatter = axis.scatter(complete['trial'], complete['objective'], c=complete['objective'], cmap='viridis_r',
                           s=36, edgecolor='black', linewidth=0.4, zorder=3, label='complete')
    running_best = complete['objective'].cummax() if maximize_primary else complete['objective'].cummin()
    axis.step(complete['trial'], running_best, where='post', color='crimson', linewidth=1.8,
              label='best so far')
    stopped_y = float(complete['objective'].min() if maximize_primary else complete['objective'].max())
    for state, marker, color in (('PRUNED', 'v', 'grey'), ('FAIL', 'x', 'black')):
        stopped = table[table['state'] == state]
        if not stopped.empty:
            axis.scatter(stopped['trial'], np.full(len(stopped), stopped_y), marker=marker, color=color, s=30,
                         label=f'{state.lower()} ({len(stopped)})', zorder=2)
    fig.colorbar(scatter, ax=axis, label='objective')
    axis.set_xlabel('trial')
    axis.set_ylabel(primary_label)
    axis.set_title('Optimisation history', loc='left')
    axis.legend(frameon=False, fontsize=8)
    _save(plt, fig, report_dir / 'optimization_history.png')


def _plot_importance(plt: Any, study: optuna.Study, report_dir: Path, index: int, label: str, filename: str) -> None:
    n_complete = sum(trial.state == _COMPLETE for trial in study.trials)
    if n_complete < MIN_TRIALS_FOR_IMPORTANCE:
        return
    # PED-ANOVA treats lower target values as better, so maximised objectives are negated.
    sign = 1.0 if study.directions[index] == optuna.study.StudyDirection.MINIMIZE else -1.0
    try:
        importance = optuna.importance.get_param_importances(
            study, evaluator=optuna.importance.PedAnovaImportanceEvaluator(),
            target=lambda trial: sign * trial.values[index],
        )
    except (ValueError, RuntimeError) as exc:
        print(f'[Tune-report] Parameter importance unavailable ({exc}); it needs completed trials that vary the searched parameters.')
        return
    if not importance:
        return
    names = list(importance)[::-1]
    fig, axis = plt.subplots(figsize=(7, 0.45 * len(names) + 1.5))
    axis.barh(names, [importance[name] for name in names], color='steelblue')
    axis.set_xlabel('PED-ANOVA importance')
    axis.set_title(f'Parameter importance for the {label} ({n_complete} completed trials)', loc='left')
    _save(plt, fig, report_dir / filename)


def _is_continuous(values: pd.Series) -> bool:
    numeric = pd.to_numeric(values, errors='coerce')
    return bool(numeric.notna().all() and numeric.nunique() > 8)


def _plot_slices(
    plt: Any, table: pd.DataFrame, report_dir: Path, value: str, label: str, best: pd.Series, filename: str,
) -> None:
    complete = table[table['state'] == _COMPLETE.name]
    params = [column for column in table.columns if column.startswith('param_') and complete[column].nunique() > 1]
    if not params:
        return
    n_cols = min(4, len(params))
    n_rows = math.ceil(len(params) / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.2 * n_cols, 3.4 * n_rows), squeeze=False)
    rng = np.random.default_rng(0)
    for axis, column in zip(axes.flat, params):
        values = complete[column]
        if _is_continuous(values):
            numeric = pd.to_numeric(values)
            axis.scatter(numeric, complete[value], c=complete['trial'], cmap='plasma', s=24, edgecolor='none')
            if numeric.min() > 0 and numeric.max() / numeric.min() > 20:
                axis.set_xscale('log')
            axis.scatter([float(best[column])], [best[value]], marker='*', s=160, color='crimson', zorder=4)
        else:
            categories = sorted(values.astype(str).unique(), key=lambda value: (pd.to_numeric(value, errors='coerce'), value))
            positions = {category: index for index, category in enumerate(categories)}
            x = values.astype(str).map(positions).to_numpy(dtype=np.float64)
            axis.scatter(x + rng.uniform(-0.15, 0.15, len(x)), complete[value], c=complete['trial'], cmap='plasma',
                         s=24, edgecolor='none')
            medians = complete.groupby(values.astype(str))[value].median()
            axis.hlines([medians[category] for category in categories], np.arange(len(categories)) - 0.3,
                        np.arange(len(categories)) + 0.3, color='black', linewidth=2)
            axis.scatter([positions[str(best[column])]], [best[value]], marker='*', s=160, color='crimson', zorder=4)
            axis.set_xticks(range(len(categories)), categories)
        axis.set_title(column.removeprefix('param_'), fontsize=10, loc='left')
        axis.set_ylabel(label, fontsize=8)
    for axis in list(axes.flat)[len(params):]:
        axis.set_visible(False)
    fig.suptitle('Parameter slices (colour = trial number, star = selected trial, bar = median)', fontsize=11)
    _save(plt, fig, report_dir / filename)


def _annotated_heatmap(axis: Any, matrix: pd.DataFrame, cmap: str, fmt: str) -> Any:
    image = axis.imshow(matrix.to_numpy(dtype=np.float64), cmap=cmap, aspect='auto')
    axis.set_xticks(range(matrix.shape[1]), matrix.columns, rotation=45, ha='right')
    axis.set_yticks(range(matrix.shape[0]), matrix.index)
    axis.grid(False)
    for (row, col), value in np.ndenumerate(matrix.to_numpy(dtype=np.float64)):
        if np.isfinite(value):
            axis.text(col, row, format(value, fmt), ha='center', va='center', fontsize=7)
    return image


def _top_trials(complete: pd.DataFrame, maximize_primary: bool) -> pd.DataFrame:
    return (
        complete.nlargest(TOP_TRIALS, 'objective')
        if maximize_primary else complete.nsmallest(TOP_TRIALS, 'objective')
    )


def _plot_folds(
    plt: Any,
    complete: pd.DataFrame,
    folds: Sequence[int],
    report_dir: Path,
    maximize_primary: bool,
) -> None:
    fold_columns = [f'fold_{fold}' for fold in folds if f'fold_{fold}' in complete.columns]
    if len(fold_columns) < 2:
        return
    top = _top_trials(complete, maximize_primary).set_index('trial')[fold_columns]
    agreement = complete[fold_columns].corr(method='spearman') if len(complete) >= MIN_TRIALS_FOR_AGREEMENT else None
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.32 * len(top) + 2.5), gridspec_kw={'width_ratios': [1.3, 1]})
    image = _annotated_heatmap(axes[0], top, 'viridis_r', '.3f')
    fig.colorbar(image, ax=axes[0], label='fold skill objective')
    axes[0].set_title(f'Per-fold objective, top {len(top)} trials', loc='left')
    axes[0].set_ylabel('trial')
    if agreement is not None:
        image = _annotated_heatmap(axes[1], agreement, 'RdBu', '.2f')
        image.set_clim(-1, 1)
        fig.colorbar(image, ax=axes[1], label='Spearman rho')
        axes[1].set_title('Cross-fold agreement of trial rankings', loc='left')
    else:
        axes[1].set_visible(False)
    _save(plt, fig, report_dir / 'fold_objectives.png')


def _plot_sources(
    plt: Any,
    complete: pd.DataFrame,
    report_dir: Path,
    maximize_primary: bool,
) -> None:
    panels = (
        ('crps_skill_', 'RdBu', 'CRPS skill', 'CRPS skill vs gene climatology (> 0: beats it)', 'symmetric'),
        ('gvw_r_', 'magma', 'pooled GVW-r', 'GVW-r', None),
        ('gvw_rho_', 'magma', 'pooled GVW-rho', 'GVW-Spearman rho', None),
        ('median_gene_r_', 'RdBu', 'median r', 'Median unweighted per-gene Pearson r', 'symmetric'),
        ('median_gene_rho_', 'RdBu', 'median rho', 'Median unweighted per-gene Spearman rho', 'symmetric'),
        ('gvw_crps_', 'magma_r', 'pooled GVW-CRPS', 'GVW-CRPS', None),
        ('dev_r2_', 'RdBu', 'deviation R^2', 'Within-gene deviation R^2 (< 0: worse than gene mean)', 'symmetric'),
        ('sd_ratio_', 'PuOr_r', 'SD(pred)/SD(truth)', 'Within-gene spread ratio (1 = matched)', 'one'),
    )
    present = []
    for panel in panels:
        columns = [column for column in complete.columns if column.startswith(panel[0])]
        if columns and np.isfinite(complete[columns].to_numpy(dtype=np.float64)).any():
            present.append(panel)
    if not present:
        return
    top = _top_trials(complete, maximize_primary).set_index('trial')
    fig, axes = plt.subplots(1, len(present), figsize=(6.5 * len(present), 0.32 * len(top) + 2.8), squeeze=False)
    for axis, (prefix, cmap, label, title, centre) in zip(axes[0], present):
        columns = sorted(column for column in complete.columns if column.startswith(prefix))
        matrix = top[columns].rename(columns=lambda column: column.removeprefix(prefix))
        image = _annotated_heatmap(axis, matrix, cmap, '.2f')
        values = matrix.to_numpy(dtype=np.float64)
        if centre == 'symmetric' and np.isfinite(values).any():
            bound = float(np.nanmax(np.abs(values)))
            image.set_clim(-bound, bound)
        elif centre == 'one' and np.isfinite(values).any():
            bound = float(np.nanmax(np.abs(values - 1.0)))
            image.set_clim(1.0 - bound, 1.0 + bound)
        fig.colorbar(image, ax=axis, label=label)
        axis.set_title(title, loc='left', fontsize=10)
        axis.set_ylabel('trial')
    fig.suptitle(f'Pooled out-of-fold metrics by source, top {len(top)} trials', fontsize=11)
    _save(plt, fig, report_dir / 'source_metrics.png')


def _intermediate_curves(output_dir: Path, trial: int, fold: int) -> Mapping[int, float]:
    values = _read_json(output_dir / f'trial_{trial:05d}' / f'CV-fold_{fold}' / 'intermediate_values.json')
    return {} if values is None else {int(epoch): float(value) for epoch, value in values.items()}


def _plot_intermediate(
    plt: Any,
    table: pd.DataFrame,
    output_dir: Path,
    folds: Sequence[int],
    report_dir: Path,
    maximize_primary: bool,
) -> None:
    if not folds:
        return
    complete = table[table['state'] == _COMPLETE.name]
    ranks = complete.set_index('trial')['objective'].rank(pct=True, ascending=not maximize_primary).to_dict()
    colormap = plt.get_cmap('viridis')
    n_cols = min(3, len(folds))
    n_rows = math.ceil(len(folds) / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 3.6 * n_rows), squeeze=False)
    drawn = False
    for axis, fold in zip(axes.flat, folds):
        for _, row in table.iterrows():
            curve = _intermediate_curves(output_dir, int(row['trial']), fold)
            if not curve:
                continue
            epochs = sorted(curve)
            values = [curve[epoch] for epoch in epochs]
            if row['state'] == _COMPLETE.name:
                axis.plot(epochs, values, color=colormap(1.0 - ranks[int(row['trial'])]), linewidth=1.2, alpha=0.85)
            elif row['state'] == 'RUNNING':
                axis.plot(epochs, values, color='tab:blue', linewidth=0.8, linestyle=':', alpha=0.9)
            else:
                axis.plot(epochs, values, color='grey', linewidth=0.8, linestyle='--', alpha=0.6)
            drawn = True
        axis.set_title(f'Fold {fold}', loc='left', fontsize=10)
        axis.set_xlabel('epoch')
        axis.set_ylabel('validation skill objective')
    for axis in list(axes.flat)[len(folds):]:
        axis.set_visible(False)
    if not drawn:
        plt.close(fig)
        return
    fig.suptitle('Intermediate validation (bright = better final rank; dotted = running; dashed grey = pruned/failed)',
                 fontsize=10)
    _save(plt, fig, report_dir / 'intermediate_curves.png')
