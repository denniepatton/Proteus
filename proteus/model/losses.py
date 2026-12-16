"""BioDVN training objective.

    L = C_T + beta_background * C_B + beta_kl * (KL_T + KL_B)

C_T / C_B are the unweighted analytical CRPS of the tumor / background mixture
heads; gene-variance emphasis comes from the training sampler, not the loss.
The KL regulariser on the two latents limits how much sample-specific detail
they carry. The sample's tumor fraction does not enter the objective: a
regression of it on the latents made single-gene latents encode the type of
sample they came from without improving any prediction. The sequence-only
ablation optimises the two CRPS terms alone.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Tuple

import torch

from proteus.model.mdn import MdnParams, mixture_crps

LossMetrics = Dict[str, torch.Tensor | float]

__all__ = ['LossConfig', 'BioDVNLoss']


@dataclass(frozen=True)
class LossConfig:
    """Loss weights."""
    beta_background: float
    beta_kl: float


def _head_crps(params: MdnParams, target: torch.Tensor) -> torch.Tensor:
    crps_sum, denom = mixture_crps(params, target)
    # torch.where keeps the step free of host syncs; the clamp keeps the
    # unselected branch finite so its backward cannot inject NaN gradients.
    return torch.where(denom > 0, crps_sum / denom.clamp(min=1e-8), crps_sum.new_tensor(0.0))


def _kl_to_standard_normal(z_mean: torch.Tensor, z_log_var: torch.Tensor) -> torch.Tensor:
    z_mean, z_log_var = z_mean.float(), z_log_var.float()
    return -0.5 * torch.mean(1 + z_log_var - torch.square(z_mean) - torch.exp(z_log_var))


class BioDVNLoss:
    """Callable computing the full objective for one training batch."""

    def __init__(self, config: LossConfig, *, sequence_only: bool):
        self.config = config
        self.sequence_only = sequence_only

    def __call__(
        self,
        outputs: Mapping[str, torch.Tensor | MdnParams],
        labels: Mapping[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, LossMetrics]:
        loss, metrics = self.external(outputs, labels)
        if self.sequence_only:
            return loss, metrics
        penalty, penalty_metrics = self.latent_penalty(outputs)
        metrics.update(penalty_metrics)
        return loss + penalty, metrics

    def external(
        self,
        outputs: Mapping[str, torch.Tensor | MdnParams],
        labels: Mapping[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, LossMetrics]:
        """Distributional terms; also the validation loss."""
        tumor_crps = _head_crps(outputs['tumor_mdn'], labels['tumor_exp'])
        background_crps = _head_crps(outputs['background_mdn'], labels['background_exp'])
        loss = tumor_crps + self.config.beta_background * background_crps
        return loss, {'tumor_crps': tumor_crps.detach(), 'background_crps': background_crps.detach()}

    def latent_penalty(self, outputs: Mapping[str, torch.Tensor | MdnParams]) -> Tuple[torch.Tensor, LossMetrics]:
        """Weighted KL regulariser of the two latents."""
        kl = (
            _kl_to_standard_normal(outputs['z_tumor_mean'], outputs['z_tumor_log_var'])
            + _kl_to_standard_normal(outputs['z_background_mean'], outputs['z_background_log_var'])
        )
        penalty = self.config.beta_kl * kl
        return penalty, {'kl_loss': kl.detach(), 'kl_penalty': penalty.detach()}
