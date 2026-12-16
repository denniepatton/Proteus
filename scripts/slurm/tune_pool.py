#!/usr/bin/env python3
"""Asynchronous GPU-pool driver for coordinated cross-validated Optuna tuning on SLURM.

Keeps up to ``--max-jobs`` single-GPU fold jobs queued or running, filling GPU
classes in the order given by ``--gpus`` (each capped at its own count):
whenever a slot frees, the next unfinished fold of a pending trial is
submitted, and a new configuration is asked from the study only when no fold
is waiting. A job left pending longer than ``--max-pending-minutes`` while
another class has room is cancelled and requeued there, and its class is
skipped for ``--class-cooldown-minutes`` before it is tried again. A trial is told (scored on its pooled out-of-fold predictions) as
soon as its last fold finishes, so the TPE sampler learns continuously rather
than in rounds. Running trials whose intermediate validation scores rank among
the worst of all trials at the same fold and epoch are pruned.

A running job whose log has not been written for ``--stall-minutes`` (a hung
process; a healthy fold job logs at least every epoch, validation round and
prediction write) is cancelled and handled as an infrastructure failure, and
its node joins the bad-node list (every stall so far came from one node).
Infrastructure failures (CUDA initialisation errors, node or boot failures,
preemption, a stalled job, or a job cancelled outside the driver) requeue the fold; nodes that
fail CUDA initialisation or boot are appended to a shared bad-node list
(logs/slurm_bad_nodes.txt by default), which every driver re-reads each poll
and excludes from all submissions. Any
other failure fails the trial, and failed trials do not consume the trial
budget. Several consecutive non-infrastructure failures stop the driver.

State lives in the study, the trial directories and <output_dir>/pool_jobs.json,
so the driver can be stopped (Ctrl-C leaves submitted jobs running) and
restarted with the same arguments. Run it inside tmux/screen on a login node
with the Proteus environment's interpreter, e.g.

    python scripts/slurm/tune_pool.py --experiment configs/experiments/TDS_tuning/tds-v14_sweep.yaml \\
        --account my_account --gpus fast_partition/l40s:1/2,large_partition/rtx2080ti:1/8
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from proteus.paths import resolve_location  # noqa: E402
from proteus.training import tuning  # noqa: E402
from proteus.training.experiment import Experiment, load_experiment  # noqa: E402

CUDA_INIT_FAILURE = re.compile(
    r'CUDA unknown error|CUDA-capable device\(s\) is/are busy or unavailable'
    r'|No CUDA GPUs are available|torch\._C\._cuda_init|Training requires a CUDA GPU'
)
ACTIVE_STATES = {'PENDING', 'RUNNING', 'CONFIGURING', 'COMPLETING', 'REQUEUED', 'RESIZING', 'SUSPENDED'}
# Jobs the driver cancels itself are dropped before they are reaped, so a
# cancelled job seen here was cancelled outside the driver or preempted.
REQUEUE_STATES = {'CANCELLED', 'PREEMPTED'}
BAD_NODE_STATES = {'NODE_FAIL', 'BOOT_FAIL'}
STATE_FILENAME = 'pool_jobs.json'
DEFAULT_BAD_NODES_FILE = 'logs/slurm_bad_nodes.txt'


@dataclass(frozen=True)
class GpuClass:
    name: str
    limit: int
    partition: str
    gres: str


@dataclass
class FoldJob:
    job_id: str
    job_name: str
    trial: int
    fold: int
    gpu_class: str
    submitted_at: float


def _log(message: str) -> None:
    print(f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] {message}', flush=True)


def _run(command: List[str]) -> str:
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout


class Pool:
    def __init__(self, args: argparse.Namespace, experiment: Experiment, classes: List[GpuClass]):
        self.args = args
        self.experiment = experiment
        self.classes = classes
        self.storage = args.storage or tuning.default_storage(experiment)
        self.study_name = args.study_name or experiment.name
        self.zarr_dir = resolve_location('zarr_dir', args.zarr_dir)
        self.folds = tuning.held_out_folds_of(experiment)
        self.total_trials = args.total_trials or experiment.tuning.n_trials
        self.prefix = args.job_prefix or f'proteus_{experiment.name}'
        self.state_path = experiment.output_dir / STATE_FILENAME
        self.jobs: Dict[str, FoldJob] = {}
        self.max_jobs = args.max_jobs or sum(item.limit for item in classes)
        self.bad_nodes_file = REPO_ROOT / args.bad_nodes_file
        self.extra_excluded: set[str] = set(filter(None, args.exclude_nodes.split(',')))
        self.bad_nodes: set[str] = set()
        self._refresh_bad_nodes()
        self.infrastructure_retries: Dict[str, int] = {}
        self.cooldown_until: Dict[str, float] = {}
        self._load_state()
        self.consecutive_failures = 0
        self.last_report = 0.0

    # ----------------------------------------------------------------- state
    def _load_state(self) -> None:
        if self.state_path.exists():
            with open(self.state_path) as handle:
                state = json.load(handle)
            self.jobs = {record['job_id']: FoldJob(**record) for record in state['jobs']}
            self.infrastructure_retries = dict(state['infrastructure_retries'])
            self.cooldown_until = dict(state['cooldown_until'])
        # Adopt fold jobs of this study that are queued but missing from the state file.
        name_pattern = re.compile(rf'^{re.escape(self.prefix)}_(\w+)_t(\d+)_f(\d+)$')
        for job_id, (name, _state) in self._squeue().items():
            match = name_pattern.match(name)
            if match and job_id not in self.jobs:
                self.jobs[job_id] = FoldJob(job_id, name, int(match.group(2)), int(match.group(3)), match.group(1), time.time())

    def _save_state(self) -> None:
        tmp = self.state_path.with_name(f'{STATE_FILENAME}.tmp')
        with open(tmp, 'w') as handle:
            json.dump({
                'jobs': [asdict(job) for job in self.jobs.values()],
                'infrastructure_retries': self.infrastructure_retries,
                'cooldown_until': self.cooldown_until,
            }, handle, indent=2)
        os.replace(tmp, self.state_path)

    def _refresh_bad_nodes(self) -> None:
        """Bad nodes = the shared list (one node per line, '#' comments) plus --exclude-nodes."""
        listed: set[str] = set()
        if self.bad_nodes_file.exists():
            for line in self.bad_nodes_file.read_text().splitlines():
                node = line.split('#', 1)[0].strip()
                if node:
                    listed.add(node)
        self.bad_nodes = listed | self.extra_excluded

    def _record_bad_node(self, node: str, reason: str) -> None:
        self._refresh_bad_nodes()
        if node in self.bad_nodes:
            return
        self.bad_nodes_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.bad_nodes_file, 'a') as handle:
            handle.write(f'{node}  # {time.strftime("%Y-%m-%d %H:%M")} {reason}\n')
        self.bad_nodes.add(node)

    # ----------------------------------------------------------------- slurm
    def _squeue(self) -> Dict[str, Tuple[str, str]]:
        output = _run(['squeue', '-u', os.environ['USER'], '-h', '-o', '%i|%j|%T'])
        jobs: Dict[str, Tuple[str, str]] = {}
        for line in output.splitlines():
            job_id, name, state = line.strip().split('|')
            jobs[job_id] = (name, state)
        return jobs

    def _sacct(self, job_id: str) -> Optional[Tuple[str, str, str]]:
        output = _run(['sacct', '-j', job_id, '-n', '-X', '-P', '-o', 'State,ExitCode,NodeList']).strip()
        if not output:
            return None
        state, exit_code, node = output.splitlines()[0].split('|')
        return state.split()[0], exit_code, node

    @staticmethod
    def _log_paths(job: FoldJob) -> List[Path]:
        return [REPO_ROOT / 'logs' / f'{job.job_name}_{job.job_id}.{suffix}' for suffix in ('err', 'out')]

    def _cuda_init_failed(self, job: FoldJob) -> bool:
        return any(
            log_path.exists() and CUDA_INIT_FAILURE.search(log_path.read_text(errors='replace'))
            for log_path in self._log_paths(job)
        )

    def _submit(self, trial: int, fold: int, gpu_class: GpuClass) -> None:
        args = self.args
        name = f'{self.prefix}_{gpu_class.name}_t{trial}_f{fold}'
        command = [
            args.python, '-m', 'proteus', 'tune', 'fold', str(self.experiment.path),
            '--trial', str(trial), '--fold', str(fold), '--zarr-dir', str(self.zarr_dir),
        ]
        if args.subsample is not None:
            command += ['--subsample', str(args.subsample)]
        sbatch = [
            'sbatch', '--parsable', f'--job-name={name}',
            f'--output=logs/{name}_%j.out', f'--error=logs/{name}_%j.err',
            f'--partition={gpu_class.partition}', '--ntasks=1', f'--cpus-per-task={args.cpus}',
            f'--mem={args.mem}', f'--gpus={gpu_class.gres}', f'--time={args.time}', '-A', args.account,
        ]
        if self.bad_nodes:
            sbatch.append(f'--exclude={",".join(sorted(self.bad_nodes))}')
        sbatch.append(f'--wrap=cd {shlex.quote(str(REPO_ROOT))} && env PYTHONUNBUFFERED=1 {shlex.join(command)}')
        job_id = _run(sbatch).strip().split(';')[0]
        self.jobs[job_id] = FoldJob(job_id, name, trial, fold, gpu_class.name, time.time())
        _log(f'Submitted {name} as {job_id} on {gpu_class.partition}')

    def _class_count(self, gpu_class: GpuClass) -> int:
        return sum(job.gpu_class == gpu_class.name for job in self.jobs.values())

    def _cooling(self, gpu_class: GpuClass) -> bool:
        return self.cooldown_until.get(gpu_class.name, 0.0) > time.time()

    def _next_class(self, excluded: str = '') -> Optional[GpuClass]:
        """First class in preference order with room, preferring classes that are not cooling down."""
        open_classes = [item for item in self.classes if item.name != excluded and self._class_count(item) < item.limit]
        ready = [item for item in open_classes if not self._cooling(item)]
        return (ready or open_classes or [None])[0]

    def _cancel_trial(self, trial: int) -> None:
        job_ids = [job_id for job_id, job in self.jobs.items() if job.trial == trial]
        if job_ids:
            # Siblings may have finished between polls; scancel then reports
            # them as invalid, which is expected and harmless.
            subprocess.run(['scancel', *job_ids], check=False, capture_output=True)
        for job_id in job_ids:
            del self.jobs[job_id]

    # ----------------------------------------------------------------- steps
    def _infrastructure_cause(self, job: FoldJob, state: str) -> Optional[str]:
        if self._cuda_init_failed(job):
            return 'CUDA initialisation failure'
        if state in BAD_NODE_STATES:
            return state
        if state in REQUEUE_STATES:
            return f'{state} outside the driver'
        return None

    def _infrastructure_failure(self, job: FoldJob, cause: str, node: str) -> Optional[str]:
        """Count an infrastructure failure of ``job``'s fold: None when the fold is
        requeued, else the reason its trial fails (retries exhausted)."""
        key = f'{job.trial}:{job.fold}'
        self.infrastructure_retries[key] = self.infrastructure_retries.get(key, 0) + 1
        if self.infrastructure_retries[key] <= self.args.max_infrastructure_retries:
            _log(f'{job.job_name} ({job.job_id}) on {node}: {cause}; requeueing '
                 f'(excluded nodes: {",".join(sorted(self.bad_nodes)) or "none"})')
            return None
        return f'fold {job.fold} hit {self.infrastructure_retries[key]} infrastructure failures, last {cause} on {node}'

    def _fail_trial(self, trial: int, reason: str) -> None:
        self._cancel_trial(trial)
        tuning.abandon(
            self.experiment, trial_number=trial, state='fail', storage=self.storage, study_name=self.study_name,
            reason=reason,
        )

    def unstick(self) -> None:
        """Cancel running jobs whose logs have been silent for --stall-minutes and requeue their folds."""
        queued = self._squeue()
        limit_seconds = self.args.stall_minutes * 60
        for job_id, job in list(self.jobs.items()):
            if queued.get(job_id, ('', ''))[1] != 'RUNNING':
                continue
            written = [path.stat().st_mtime for path in self._log_paths(job) if path.exists()]
            if not written or time.time() - max(written) < limit_seconds:
                continue
            accounting = self._sacct(job_id)
            node = accounting[2] if accounting is not None else ''
            subprocess.run(['scancel', job_id], check=False, capture_output=True)
            del self.jobs[job_id]
            cause = f'stalled (no log output for {(time.time() - max(written)) / 60:.0f} min)'
            if node not in ('', 'None'):
                self._record_bad_node(node, f'{cause} ({self.experiment.name} {job.job_name} {job_id})')
            reason = self._infrastructure_failure(job, cause, node or 'unknown node')
            if reason is not None:
                self._fail_trial(job.trial, reason)

    def reap(self) -> None:
        """Drop finished fold jobs; requeue folds hit by infrastructure failures and fail trials on other errors."""
        queued = self._squeue()
        pending = set(tuning.pending_trials(self.experiment))
        for job_id, job in list(self.jobs.items()):
            if job_id not in self.jobs:
                continue
            if job_id in queued and queued[job_id][1] in ACTIVE_STATES:
                continue
            run_dir = tuning.trial_dir(self.experiment.output_dir, job.trial)
            if tuning.fold_metrics_path(run_dir, job.fold).exists():
                del self.jobs[job_id]
                self.consecutive_failures = 0
                _log(f'Trial {job.trial} fold {job.fold} finished ({job.job_name})')
                continue
            if job.trial not in pending:
                del self.jobs[job_id]
                continue
            accounting = self._sacct(job_id)
            if accounting is None:
                continue
            state, exit_code, node = accounting
            del self.jobs[job_id]
            cause = self._infrastructure_cause(job, state)
            if cause is not None:
                if cause != f'{state} outside the driver' and node not in ('', 'None'):
                    self._record_bad_node(node, f'{cause} ({self.experiment.name} {job.job_name} {job_id})')
                reason = self._infrastructure_failure(job, cause, node)
                if reason is None:
                    continue
            else:
                reason = f'fold {job.fold} job {job_id} ended {state} (exit {exit_code}); see logs/{job.job_name}_{job_id}.err'
                self.consecutive_failures += 1
            self._fail_trial(job.trial, reason)
            pending.discard(job.trial)
            if self.consecutive_failures >= self.args.max_consecutive_failures:
                self._save_state()
                raise SystemExit(
                    f'{self.consecutive_failures} consecutive fold failures; stopping the driver. '
                    'Inspect the latest logs, fix the cause, and rerun with the same arguments to resume.'
                )

    def tell_finished(self) -> None:
        busy = {job.trial for job in self.jobs.values()}
        ready = [
            trial for trial in tuning.pending_trials(self.experiment)
            if trial not in busy and all(
                tuning.fold_metrics_path(tuning.trial_dir(self.experiment.output_dir, trial), fold).exists()
                for fold in self.folds
            )
        ]
        if ready:
            tuning.tell(self.experiment, self.zarr_dir, trial_numbers=ready, storage=self.storage, study_name=self.study_name)
            self.last_report = time.time()

    def prune(self) -> None:
        """Prune running trials whose latest intermediate scores rank in the worst part of all trials.

        For each fold, the trial's latest validation score at or after
        ``prune_after_epoch`` is ranked against every other trial's score at
        the same fold and epoch; the trial is pruned when its mean fraction of
        better-scoring trials exceeds ``prune_quantile``. Ranking within fold
        and epoch removes fold difficulty and training progress from the comparison.
        """
        output_dir = self.experiment.output_dir
        curves = {
            (trial, fold): tuning.read_intermediate_values(tuning.trial_dir(output_dir, trial), fold)
            for trial in tuning.asked_trials(self.experiment) for fold in self.folds
        }
        running = {job.trial for job in self.jobs.values()}
        for trial in sorted(running & set(tuning.pending_trials(self.experiment))):
            fractions: List[float] = []
            for fold in self.folds:
                epochs = [epoch for epoch in curves[(trial, fold)] if epoch >= self.args.prune_after_epoch]
                if not epochs:
                    continue
                epoch = max(epochs)
                value = curves[(trial, fold)][epoch]
                others = [
                    curve[epoch] for (other, other_fold), curve in curves.items()
                    if other != trial and other_fold == fold and epoch in curve
                ]
                if len(others) >= self.args.prune_min_trials:
                    fractions.append(sum(other < value for other in others) / len(others))
            if fractions and sum(fractions) / len(fractions) > self.args.prune_quantile:
                mean_fraction = sum(fractions) / len(fractions)
                self._cancel_trial(trial)
                tuning.abandon(
                    self.experiment, trial_number=trial, state='pruned', storage=self.storage, study_name=self.study_name,
                    reason=f'intermediate scores worse than {mean_fraction:.0%} of trials over {len(fractions)} fold(s)',
                )

    def migrate(self) -> None:
        """Move fold jobs stuck pending on one GPU class to another class with room."""
        queued = self._squeue()
        limit_seconds = self.args.max_pending_minutes * 60
        for job_id, job in list(self.jobs.items()):
            if queued.get(job_id, ('', ''))[1] != 'PENDING' or time.time() - job.submitted_at < limit_seconds:
                continue
            target = self._next_class(excluded=job.gpu_class)
            if target is None or self._cooling(target):
                continue
            subprocess.run(['scancel', job_id], check=False, capture_output=True)
            del self.jobs[job_id]
            self.cooldown_until[job.gpu_class] = time.time() + self.args.class_cooldown_minutes * 60
            _log(f'{job.job_name} ({job_id}) pending over {self.args.max_pending_minutes} min on {job.gpu_class}; '
                 f'requeueing on {target.name} and pausing {job.gpu_class} for {self.args.class_cooldown_minutes} min')

    def fill(self) -> None:
        output_dir = self.experiment.output_dir
        active = {(job.trial, job.fold) for job in self.jobs.values()}
        queue = [
            (trial, fold) for trial in tuning.pending_trials(self.experiment) for fold in self.folds
            if (trial, fold) not in active
            and not tuning.fold_metrics_path(tuning.trial_dir(output_dir, trial), fold).exists()
        ]
        while len(self.jobs) < self.max_jobs:
            gpu_class = self._next_class()
            if gpu_class is None:
                return
            if not queue:
                if self._budget_used() >= self.total_trials:
                    return
                new = tuning.ask(
                    self.experiment, n_configs=1, storage=self.storage, study_name=self.study_name,
                    sampler_seed=self.args.sampler_seed,
                )
                if not new:
                    _log('The sampler proposed only duplicate configurations; no new trial this round.')
                    return
                queue += [(new[0], fold) for fold in self.folds]
            trial, fold = queue.pop(0)
            self._submit(trial, fold, gpu_class)

    def _budget_used(self) -> int:
        """Asked trials that count against the budget; failed trials yield no information and do not."""
        return len(tuning.asked_trials(self.experiment)) - len(tuning.failed_trials(self.experiment))

    def finished(self) -> bool:
        return not self.jobs and not tuning.pending_trials(self.experiment) and self._budget_used() >= self.total_trials

    def status_line(self) -> str:
        per_class = ', '.join(
            f'{item.name} {self._class_count(item)}/{item.limit}{" (cooling)" if self._cooling(item) else ""}'
            for item in self.classes
        )
        return (
            f'jobs {len(self.jobs)}/{self.max_jobs} [{per_class}] | pending trials {len(tuning.pending_trials(self.experiment))} '
            f'| budget used {self._budget_used()}/{self.total_trials} '
            f'| failed {len(tuning.failed_trials(self.experiment))}'
        )

    def run(self) -> None:
        _log(f'Study {self.study_name} at {self.storage}; output {self.experiment.output_dir}')
        _log(f'Folds {self.folds}; {self.total_trials} trials; pruning {"off" if self.args.no_prune else "on"}; '
             f'avoiding nodes: {",".join(sorted(self.bad_nodes)) or "none"} ({self.bad_nodes_file})')
        tuning.status(self.experiment, storage=self.storage, study_name=self.study_name)
        previous = ''
        try:
            while True:
                self._refresh_bad_nodes()
                self.reap()
                self.unstick()
                self.tell_finished()
                if not self.args.no_prune:
                    self.prune()
                self.migrate()
                self.fill()
                self._save_state()
                if self.finished():
                    break
                if time.time() - self.last_report > self.args.report_minutes * 60:
                    tuning.report(self.experiment, storage=self.storage, study_name=self.study_name)
                    self.last_report = time.time()
                line = self.status_line()
                if line != previous:
                    _log(line)
                    previous = line
                time.sleep(self.args.poll_seconds)
        except KeyboardInterrupt:
            self._save_state()
            _log('Interrupted; submitted jobs keep running. Rerun with the same arguments to resume.')
            return
        report_dir = tuning.report(self.experiment, storage=self.storage, study_name=self.study_name)
        _log(f'All {self.total_trials} trials finished; report in {report_dir}')


def _gpu_classes(args: argparse.Namespace) -> List[GpuClass]:
    classes: List[GpuClass] = []
    for item in args.gpus.split(','):
        parts = item.split('/')
        if len(parts) != 3 or not all(parts) or not parts[2].isdigit() or int(parts[2]) < 1:
            raise SystemExit(f'--gpus entries must look like PARTITION/GRES/COUNT (e.g. gpu/a40:1/8), got {item!r}.')
        partition, gres, count = parts
        classes.append(GpuClass(f'{partition}-{gres.split(":")[0]}', int(count), partition, gres))
    if len({item.name for item in classes}) != len(classes):
        raise SystemExit(f'--gpus lists a partition and GPU type twice: {args.gpus!r}.')
    return classes


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--experiment', required=True, help='Tuning experiment YAML.')
    parser.add_argument('--account', default=os.environ.get('ACCOUNT'), help='SLURM account (default: $ACCOUNT).')
    parser.add_argument('--gpus', default=os.environ.get('GPUS'),
                        help='GPU classes in preference order as comma-separated PARTITION/GRES/COUNT, where GRES is '
                             'the sbatch --gpus request of one job and COUNT caps the concurrent jobs of that class, '
                             'e.g. fast/l40s:1/2,large/rtx2080ti:1/8 (default: $GPUS).')
    parser.add_argument('--max-jobs', type=int, help='Concurrent fold jobs over all classes (default: sum of class caps).')
    parser.add_argument('--max-pending-minutes', type=float, default=45.0,
                        help='Move a job pending this long to another class with room.')
    parser.add_argument('--class-cooldown-minutes', type=float, default=180.0,
                        help='Skip a class this long after moving a stuck job off it.')
    parser.add_argument('--total-trials', type=int, help='Trials to run (default: tuning.n_trials).')
    parser.add_argument('--zarr-dir', help='Compiled Zarr base directory (default: PROTEUS_ZARR_DIR / configs/paths.yaml).')
    parser.add_argument('--subsample', type=float, help='Fraction of batches per epoch (smoke tests only).')
    parser.add_argument('--storage', help='Optuna storage URL (default: sqlite in the experiment output_dir).')
    parser.add_argument('--study-name', help='Optuna study name (default: experiment name).')
    parser.add_argument('--sampler-seed', type=int, default=42)
    parser.add_argument('--job-prefix', help='SLURM job-name prefix (default: proteus_<experiment name>).')
    parser.add_argument('--python', default=sys.executable, help='Interpreter used by the fold jobs (default: this one).')
    parser.add_argument('--time', default='12:00:00', help='Wall-time limit per fold job.')
    parser.add_argument('--cpus', type=int, default=8, help='CPUs per fold job (data-loader workers).')
    parser.add_argument('--mem', default='160G', help='Memory per fold job; training samples are preloaded (~0.84 GB each).')
    parser.add_argument('--poll-seconds', type=int, default=60)
    parser.add_argument('--report-minutes', type=float, default=30.0, help='Regenerate the study report at least this often.')
    parser.add_argument('--no-prune', action='store_true', help='Disable intermediate-value pruning.')
    parser.add_argument('--prune-after-epoch', type=int, default=15, help='First epoch whose validation may prune a trial.')
    parser.add_argument('--prune-quantile', type=float, default=0.67,
                        help='Prune when, on average over folds, more than this fraction of trials scored better.')
    parser.add_argument('--prune-min-trials', type=int, default=8, help='Other trials needed at a fold/epoch before ranking.')
    parser.add_argument('--max-infrastructure-retries', type=int, default=3,
                        help='Requeues per fold for CUDA-init, node, preemption, stall or external-cancel failures.')
    parser.add_argument('--stall-minutes', type=float, default=60.0,
                        help='Cancel and requeue a running job whose log has been silent this long. Healthy fold jobs '
                             'are silent for at most ~20 min (final prediction writing).')
    parser.add_argument('--exclude-nodes', default='', help='Extra comma-separated nodes to avoid in this run.')
    parser.add_argument('--bad-nodes-file', default=DEFAULT_BAD_NODES_FILE,
                        help='Shared list of nodes to avoid (repository-relative); failing nodes are appended.')
    parser.add_argument('--max-consecutive-failures', type=int, default=3)
    args = parser.parse_args()
    if not args.account:
        parser.error('Set --account or $ACCOUNT.')
    if not args.gpus:
        parser.error('Set --gpus or $GPUS.')
    return args


def main() -> None:
    args = _parse_args()
    os.chdir(REPO_ROOT)
    (REPO_ROOT / 'logs').mkdir(exist_ok=True)
    experiment = load_experiment(args.experiment)
    if experiment.tuning is None:
        raise SystemExit(f'{experiment.path} has no tuning section.')
    experiment.output_dir.mkdir(parents=True, exist_ok=True)
    Pool(args, experiment, _gpu_classes(args)).run()


if __name__ == '__main__':
    main()
