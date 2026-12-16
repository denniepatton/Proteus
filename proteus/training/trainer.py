"""Training loop: AMP, warmup + cosine learning-rate schedule, EMA weights, validation."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional

import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader

from proteus.model import BioDVNLoss

# Validation runs every VALIDATION_INTERVAL epochs and always on the final epoch. A fixed-schedule
# run keeps its final weights whatever validation shows, and a full pass over a held-out fold
# takes longer than a training epoch, so rounds are spaced for the training curves only.
VALIDATION_INTERVAL = 20
# Fold checkpoint selection minimises the soft maximum over target-source
# model / gene-climatology CRPS ratios; coordinated HPO scores final pooled
# out-of-fold predictions with the experiment's configured objectives.
SELECTION_METRIC = 'val_tumor_skill_objective'

EpochCallback = Callable[[int, Dict[str, float], float], None]

__all__ = ['TrainingConfig', 'Trainer', 'SELECTION_METRIC', 'VALIDATION_INTERVAL']


@dataclass(frozen=True)
class TrainingConfig:
    """Optimiser, schedule and batch-composition settings.

    The learning rate warms up linearly from ``warmup_start_lr`` to ``max_lr``
    over ``warmup_frac`` of the scheduled steps, then follows a cosine to
    ``min_lr_ratio * max_lr``; the schedule spans ``schedule_frac`` of all
    optimizer steps and stays at the floor afterwards.
    ``genes_per_batch`` sets how many genes share each training batch, the
    rest of the batch being samples of those genes. Genes are drawn with
    probability ``uniform_gene_fraction / G + (1 - uniform_gene_fraction) *
    variance share``; each gene's rows are split between sources with
    probability proportional to (independent label units) ** ``source_temperature``.
    """
    max_lr: float
    min_lr_ratio: float
    warmup_start_lr: float
    warmup_frac: float
    schedule_frac: float
    weight_decay: float
    max_grad_norm: float
    epochs: int
    use_amp: bool
    ema_decay: float
    grad_accum_steps: int
    genes_per_batch: int
    uniform_gene_fraction: float
    source_temperature: float


class WarmupCosineSchedule:
    """Step-based linear warmup followed by cosine decay, updated per optimizer step."""

    def __init__(self, optimizer: torch.optim.Optimizer, total_steps: int, warmup_steps: int,
                 max_lr: float, min_lr: float, warmup_start_lr: float):
        self.optimizer = optimizer
        self.total_steps = total_steps
        self.warmup_steps = warmup_steps
        self.max_lr = max_lr
        self.min_lr = min_lr
        self.warmup_start_lr = warmup_start_lr
        self.step_count = 0
        if warmup_steps > 0:
            self._set(warmup_start_lr)

    def _set(self, learning_rate: float) -> None:
        for group in self.optimizer.param_groups:
            group['lr'] = learning_rate

    @property
    def learning_rate(self) -> float:
        return self.optimizer.param_groups[0]['lr']

    def step(self) -> None:
        self.step_count += 1
        if self.warmup_steps > 0 and self.step_count <= self.warmup_steps:
            fraction = self.step_count / self.warmup_steps
            self._set(self.warmup_start_lr + fraction * (self.max_lr - self.warmup_start_lr))
            return
        progress = min(1.0, (self.step_count - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps))
        self._set(self.min_lr + (self.max_lr - self.min_lr) * 0.5 * (1 + math.cos(math.pi * progress)))


class ExponentialMovingAverage:
    """Shadow copy of trainable parameters: shadow = decay * shadow + (1 - decay) * param."""

    def __init__(self, model: nn.Module, decay: float):
        self.decay = decay
        self.shadow = {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters() if parameter.requires_grad
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for name, parameter in model.named_parameters():
            if name in self.shadow:
                self.shadow[name].mul_(self.decay).add_(parameter.detach(), alpha=1.0 - self.decay)

    @torch.no_grad()
    def swap(self, model: nn.Module) -> None:
        """Exchange model parameters with the shadow; calling twice restores the original."""
        for name, parameter in model.named_parameters():
            if name in self.shadow:
                current = parameter.detach().clone()
                parameter.copy_(self.shadow[name])
                self.shadow[name].copy_(current)


class _RunningMeans:
    """Batch-size-weighted means of scalar tensors, synchronised only when read."""

    def __init__(self) -> None:
        self.totals: Dict[str, torch.Tensor] = {}
        self.counts: Dict[str, int] = {}

    def update(self, values: Mapping[str, torch.Tensor | float], batch_size: int) -> None:
        for name, value in values.items():
            value = torch.as_tensor(value).detach().float().reshape(())
            self.totals[name] = self.totals.get(name, value.new_tensor(0.0)) + value * batch_size
            self.counts[name] = self.counts.get(name, 0) + batch_size

    def compute(self) -> Dict[str, float]:
        return {name: float((total / max(self.counts[name], 1)).cpu()) for name, total in self.totals.items()}


class Trainer:
    """Fits a BioDVN model; validation metrics come from ``make_validation_metrics``.

    ``make_validation_metrics`` returns a fresh accumulator with
    ``update(outputs, labels, features)`` and ``compute() -> dict``.
    """

    def __init__(
        self,
        model: nn.Module,
        config: TrainingConfig,
        loss: BioDVNLoss,
        device: torch.device,
        make_validation_metrics: Optional[Callable[[], object]] = None,
    ):
        self.config = config
        self.loss = loss
        self.device = device
        self.model = model.to(device)
        self.make_validation_metrics = make_validation_metrics
        self.use_amp = config.use_amp and device.type == 'cuda'
        # Initial loss scale used by all existing runs (PyTorch default: 65536).
        self.scaler = GradScaler('cuda', init_scale=4096.0) if self.use_amp else None
        self.optimizer = torch.optim.AdamW(
            [parameter for parameter in self.model.parameters() if parameter.requires_grad],
            lr=config.max_lr,
            weight_decay=config.weight_decay,
            fused=device.type == 'cuda',
        )
        self.ema = ExponentialMovingAverage(self.model, config.ema_decay) if config.ema_decay > 0.0 else None
        self.schedule: Optional[WarmupCosineSchedule] = None
        n_parameters = sum(parameter.numel() for parameter in self.model.parameters())
        print(f'BioDVN: {n_parameters:,} parameters on {device} (AMP={self.use_amp})')

    def _to_device(self, batch: Mapping[str, object]) -> Dict[str, object]:
        return {
            key: value.to(self.device, non_blocking=True) if isinstance(value, torch.Tensor) else value
            for key, value in batch.items()
        }

    def _optimizer_step(self) -> bool:
        """Clip and step; returns False when AMP skipped the step for non-finite gradients."""
        if self.scaler is None:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm, error_if_nonfinite=True)
            self.optimizer.step()
            return True
        scale_before = float(self.scaler.get_scale())
        self.scaler.unscale_(self.optimizer)
        # Under AMP a non-finite gradient is a loss-scale overflow; GradScaler
        # skips the step and backs the scale off, so clipping must not raise.
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm, error_if_nonfinite=False)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        return float(self.scaler.get_scale()) >= scale_before

    def train_epoch(self, loader: DataLoader) -> Dict[str, float]:
        self.model.train()
        means = _RunningMeans()
        accumulation = self.config.grad_accum_steps
        n_batches = len(loader)
        start = time.time()
        self.optimizer.zero_grad(set_to_none=True)
        for batch_index, (features, labels) in enumerate(loader):
            features, labels = self._to_device(features), self._to_device(labels)
            with autocast(device_type=self.device.type, enabled=self.use_amp):
                outputs = self.model(features)
            # Losses run in float32 outside autocast; the forward pass benefits from float16.
            loss, loss_metrics = self.loss(outputs, labels)
            scaled = loss / accumulation
            if self.scaler is None:
                scaled.backward()
            else:
                self.scaler.scale(scaled).backward()

            if (batch_index + 1) % accumulation == 0 or batch_index == n_batches - 1:
                applied = self._optimizer_step()
                if applied:
                    self.schedule.step()
                self.optimizer.zero_grad(set_to_none=True)
                if applied and self.ema is not None:
                    self.ema.update(self.model)

            means.update({'loss': loss.detach(), **loss_metrics}, features['TSS_signals'].shape[0])
        metrics = means.compute()
        metrics['epoch_time'] = time.time() - start
        return metrics

    @torch.no_grad()
    def validate(self, loader: DataLoader) -> Dict[str, float]:
        self.model.eval()
        means = _RunningMeans()
        accumulator = self.make_validation_metrics()
        for features, labels in loader:
            features, labels = self._to_device(features), self._to_device(labels)
            # Full precision: without a GradScaler a single float16 overflow would
            # poison the epoch's accumulated metrics.
            with autocast(device_type=self.device.type, enabled=False):
                outputs = self.model(features)
            loss, loss_metrics = self.loss.external(outputs, labels)
            means.update({'loss': loss, **loss_metrics}, features['TSS_signals'].shape[0])
            accumulator.update(outputs, labels, features)
        metrics = {f'val_{name}': value for name, value in means.compute().items()}
        metrics.update(accumulator.compute())
        return metrics

    def save_weights(self, path: Path) -> None:
        torch.save(self.model.state_dict(), path)

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        *,
        epoch_end_callback: Optional[EpochCallback] = None,
    ) -> Dict[str, List]:
        """Train for ``config.epochs`` epochs on the fixed schedule.

        Validation (when a loader is given) is recorded for diagnostics only
        and never alters training. ``epoch_end_callback`` receives every
        validation round (epoch, metrics, :data:`SELECTION_METRIC` score). On
        return the model holds the EMA weights when EMA is on.
        """
        config = self.config
        optimizer_steps_per_epoch = -(-len(train_loader) // config.grad_accum_steps)
        total_steps = config.epochs * optimizer_steps_per_epoch
        scheduled_steps = max(int(config.schedule_frac * total_steps), optimizer_steps_per_epoch)
        warmup_steps = int(config.warmup_frac * scheduled_steps)
        self.schedule = WarmupCosineSchedule(
            self.optimizer, scheduled_steps, warmup_steps,
            max_lr=config.max_lr, min_lr=config.min_lr_ratio * config.max_lr,
            warmup_start_lr=config.warmup_start_lr,
        )
        if self.device.type == 'cuda':
            print(f'GPU: {torch.cuda.get_device_name(self.device)}')
        print(
            f'Training {config.epochs} epochs x {len(train_loader)} batches; '
            f'{scheduled_steps} scheduled steps with {warmup_steps} warmup steps'
        )

        history: Dict[str, List] = {'epoch': [], 'train': [], 'learning_rate': [], 'validation': []}
        for epoch in range(1, config.epochs + 1):
            train_metrics = self.train_epoch(train_loader)
            history['epoch'].append(epoch)
            history['train'].append(train_metrics)
            history['learning_rate'].append(self.schedule.learning_rate)
            print(_epoch_summary(epoch, config.epochs, train_metrics, self.schedule.learning_rate))

            if val_loader is None or not (epoch == config.epochs or epoch % VALIDATION_INTERVAL == 0):
                continue
            self._swap_ema()
            validation_start = time.time()
            val_metrics = self.validate(val_loader)
            val_metrics['val_time'] = time.time() - validation_start
            history['validation'].append({'epoch': epoch, **val_metrics})
            print(_validation_summary(val_metrics))
            if epoch_end_callback is not None:
                epoch_end_callback(epoch, val_metrics, val_metrics.get(SELECTION_METRIC, math.nan))
            self._swap_ema()

        self._swap_ema()
        return history

    def _swap_ema(self) -> None:
        if self.ema is not None:
            self.ema.swap(self.model)


def _epoch_summary(epoch: int, epochs: int, metrics: Mapping[str, float], learning_rate: float) -> str:
    parts = [f'Epoch {epoch}/{epochs}', f"loss {metrics['loss']:.4f}"]
    for key, label in (
        ('tumor_crps', 'tumor CRPS'), ('background_crps', 'background CRPS'), ('kl_penalty', 'KL penalty'),
    ):
        if key in metrics:
            parts.append(f'{label} {metrics[key]:.4f}')
    parts += [f'lr {learning_rate:.2e}', f"{metrics['epoch_time']:.0f}s"]
    return '  ' + ' | '.join(parts)


def _validation_summary(metrics: Mapping[str, float]) -> str:
    keys = (
        ('val_loss', 'val loss'),
        ('val_balanced_tumor_gvw_crps', 'balanced GVW-CRPS'),
        ('val_balanced_tumor_gvw_r', 'balanced GVW-r'),
        (SELECTION_METRIC, 'skill objective'),
    )
    summary = ' | '.join(f'{label} {metrics[key]:.4f}' for key, label in keys if key in metrics)
    return f"  {summary} | {metrics['val_time']:.0f}s"
