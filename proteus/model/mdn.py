"""Mixture-density output head and its analytical CRPS.

Each head models log2(CPM + 1) expression as a three-component mixture

    F = pi_0 * delta_0 + pi_g * Gamma(K_GAMMA, rate=beta) + pi_n * Normal(mu, sigma^2)

where the point mass captures silent genes, the Gamma captures low expression
and the Normal captures active expression.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Gamma shape fixed from empirical fits of RNA-seq expression distributions.
# Trained weights assume this value; prediction intervals and anything else
# computed from the mixture parameters must use the same constant.
K_GAMMA: float = 0.75

# Ceiling of the log2(CPM + 1) label domain; bounds quantile bisection.
Y_MAX: float = 19.93

# Smooth bounded supports for component parameters. The Normal location spans
# the active-expression range; the Gamma mean spans the low-expression range.
NORMAL_MU_MIN: float = 2.5
NORMAL_MU_MAX: float = 19.0
NORMAL_SIGMA_MIN: float = 0.10
NORMAL_SIGMA_MAX: float = 5.0
GAMMA_MEAN_MIN: float = 0.01
GAMMA_MEAN_MAX: float = 2.5
GAMMA_MEAN_EPS: float = 1e-6

MdnParams = Dict[str, torch.Tensor]

__all__ = [
    'K_GAMMA', 'Y_MAX', 'MdnParams', 'MixtureDensityHead', 'PointHead',
    'mixture_mean', 'mixture_quantile', 'mixture_crps', 'mixture_crps_rows',
]


class MixtureDensityHead(nn.Module):
    """MLP mapping a latent vector to mixture parameters.

    Hidden widths halve from ``hidden_dim`` down to ``final_dim``. Outputs
    ``log_pi`` (B, 3) ordered [zero, gamma, normal], ``gamma_beta``,
    ``normal_mu`` and ``normal_sigma`` (each (B, 1)).
    """

    def __init__(self, input_dim: int, hidden_dim: int, final_dim: int):
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(input_dim, hidden_dim), nn.ReLU()]
        width = hidden_dim
        while width // 2 >= final_dim:
            layers.extend([nn.Linear(width, width // 2), nn.ReLU()])
            width //= 2
        self.shared = nn.Sequential(*layers)
        self.linear_pi = nn.Linear(width, 3)
        self.linear_gamma_mean = nn.Linear(width, 1)
        self.linear_mu = nn.Linear(width, 1)
        self.linear_sigma = nn.Linear(width, 1)

    def forward(self, x: torch.Tensor) -> MdnParams:
        # The head stays in float32 under AMP: it is cheap relative to the
        # encoder and half-precision matmuls here were the main overflow source.
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            hidden = self.shared(x.float())
            gamma_mean = GAMMA_MEAN_MIN + (GAMMA_MEAN_MAX - GAMMA_MEAN_MIN) * torch.sigmoid(
                self.linear_gamma_mean(hidden)
            )
            return {
                'log_pi': F.log_softmax(self.linear_pi(hidden), dim=-1),
                'gamma_beta': K_GAMMA / (gamma_mean + GAMMA_MEAN_EPS),
                'normal_mu': NORMAL_MU_MIN + (NORMAL_MU_MAX - NORMAL_MU_MIN) * torch.sigmoid(
                    self.linear_mu(hidden)
                ),
                'normal_sigma': NORMAL_SIGMA_MIN + (NORMAL_SIGMA_MAX - NORMAL_SIGMA_MIN) * torch.sigmoid(
                    self.linear_sigma(hidden)
                ),
            }


class PointHead(nn.Module):
    """Deterministic control: the latent sets one location, returned as a mixture with no freedom of shape.

    The output has the mixture head's parameter names so that scoring,
    quantiles and prediction files need no second code path: all weight is on
    the Normal component, whose location is the prediction and whose spread
    is fixed at the mixture's minimum (0.10). The CRPS of that narrow Normal
    is a smoothed absolute error of the location: it equals |y - location|
    less a constant 0.056 once the label is a few tenths away, and is rounded
    to 0.023 at the label itself. The network is therefore trained on absolute
    error with nothing to learn about uncertainty. The location spans the
    label range, since it also has to represent unexpressed genes that the
    mixture head covers with its point mass and Gamma.
    """

    def __init__(self, input_dim: int, hidden_dim: int, final_dim: int):
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(input_dim, hidden_dim), nn.ReLU()]
        width = hidden_dim
        while width // 2 >= final_dim:
            layers.extend([nn.Linear(width, width // 2), nn.ReLU()])
            width //= 2
        self.shared = nn.Sequential(*layers)
        self.linear_location = nn.Linear(width, 1)

    def forward(self, x: torch.Tensor) -> MdnParams:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            location = Y_MAX * torch.sigmoid(self.linear_location(self.shared(x.float())))
            # exp(-60) is zero to float32 precision next to the Normal weight, and stays finite in every log and product.
            log_pi = location.new_tensor([-60.0, -60.0, 0.0]).expand(location.shape[0], 3)
            return {
                'log_pi': log_pi,
                'gamma_beta': torch.full_like(location, K_GAMMA),
                'normal_mu': location,
                'normal_sigma': torch.full_like(location, NORMAL_SIGMA_MIN),
            }


def _weights(params: MdnParams) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pi = params['log_pi'].float().exp()
    return pi[:, 0:1], pi[:, 1:2], pi[:, 2:3]


def mixture_mean(params: MdnParams) -> torch.Tensor:
    """Point estimate E[Y] = pi_g * K/beta + pi_n * mu, shape (B, 1).

    The parameter bounds keep this inside [0, NORMAL_MU_MAX], so no clamp is needed.
    """
    _, pi_gamma, pi_normal = _weights(params)
    gamma_mean = K_GAMMA / params['gamma_beta'].float()
    return pi_gamma * gamma_mean + pi_normal * params['normal_mu'].float()


def _mixture_cdf(y: torch.Tensor, params: MdnParams) -> torch.Tensor:
    """Mixture CDF evaluated at one query point per row; returns (B,)."""
    y = y.float().view(-1, 1)
    pi_zero, pi_gamma, pi_normal = _weights(params)
    cdf_zero = (y >= 0.0).to(dtype=y.dtype)
    cdf_gamma = torch.special.gammainc(
        torch.tensor(K_GAMMA, device=y.device, dtype=y.dtype),
        params['gamma_beta'].float() * y.clamp(min=0.0),
    )
    deviation = y - params['normal_mu'].float()
    cdf_normal = 0.5 * (1.0 + torch.erf(deviation / (params['normal_sigma'].float() * math.sqrt(2.0))))
    return (pi_zero * cdf_zero + pi_gamma * cdf_gamma + pi_normal * cdf_normal).squeeze(-1)


def mixture_quantile(
    params: MdnParams,
    quantiles: Tuple[float, ...] = (0.05, 0.95),
    n_steps: int = 50,
) -> torch.Tensor:
    """Quantiles by vectorised bisection on the monotone mixture CDF.

    Runs on CPU with detached parameters; returns (B, len(quantiles)) on the
    input device. The bracket upper bound is the larger of the Gamma
    (mean + 4 sd) and Normal (mu + 5 sigma) tails, capped at the label ceiling.
    A level at or below the CDF at zero has quantile exactly zero.
    """
    device = params['log_pi'].device
    cpu_params = {key: value.detach().float().cpu() for key, value in params.items()}
    beta = cpu_params['gamma_beta']
    gamma_upper = (K_GAMMA + 4.0 * math.sqrt(K_GAMMA)) / beta
    normal_upper = cpu_params['normal_mu'] + 5.0 * cpu_params['normal_sigma']
    upper = torch.maximum(gamma_upper, normal_upper).clamp(min=1.0, max=Y_MAX).view(-1)

    # The support starts at zero, where the CDF already holds the point mass and the Normal
    # mass below zero. Bisection only approaches that end of the bracket, and its positive
    # residue would put a label of exactly zero outside an interval that starts at zero.
    cdf_at_zero = _mixture_cdf(torch.zeros_like(upper), cpu_params)

    columns = []
    for quantile in quantiles:
        low = torch.zeros_like(upper)
        high = upper.clone()
        for _ in range(n_steps):
            mid = 0.5 * (low + high)
            cdf = _mixture_cdf(mid, cpu_params)
            low = torch.where(cdf < quantile, mid, low)
            high = torch.where(cdf >= quantile, mid, high)
        solved = torch.where(cdf_at_zero >= quantile, torch.zeros_like(upper), 0.5 * (low + high))
        columns.append(solved.unsqueeze(-1))
    return torch.cat(columns, dim=-1).to(device)


# ---------------------------------------------------------------------------
# Analytical CRPS (Gneiting & Raftery 2007, expectation form)
#
#   CRPS(F, y) = sum_i w_i A_i(y) - 1/2 sum_ij w_i w_j B_ij
#   A_i(y) = E|X_i - y|,  B_ij = E|X_i - X'_j|
#
# Closed forms for every term except B_gn (Gamma-Normal cross term), which
# uses endpoint-regularised, split Gauss-Legendre quadrature.
# ---------------------------------------------------------------------------

_SQRT_HALF = 1.0 / math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_TWO_OVER_SQRT_PI = 2.0 / math.sqrt(math.pi)
# B(k, 1/2) = Gamma(k) Gamma(1/2) / Gamma(k + 1/2), used in B_gg = 2 / (beta B(k, 1/2)).
_BETA_K_HALF = math.exp(math.lgamma(K_GAMMA) + math.lgamma(0.5) - math.lgamma(K_GAMMA + 0.5))
_INV_GAMMA_K = 1.0 / math.exp(math.lgamma(K_GAMMA))

_QUADRATURE_NODES = 32
# The omitted Gamma tail beyond t = beta*x = 80 contributes < 1e-31
# throughout the head's parameter bounds; this does not bound predictions.
_GAMMA_INTEGRATION_LIMIT = 80.0
_legendre_nodes, _legendre_weights = np.polynomial.legendre.leggauss(_QUADRATURE_NODES)
_GL_NODES = torch.from_numpy(_legendre_nodes.copy()).float()
_GL_WEIGHTS = torch.from_numpy(_legendre_weights.copy()).float()
_quadrature_by_device: Dict[torch.device, Tuple[torch.Tensor, torch.Tensor]] = {}


def _quadrature(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    if device not in _quadrature_by_device:
        _quadrature_by_device[device] = (_GL_NODES.to(device), _GL_WEIGHTS.to(device))
    return _quadrature_by_device[device]


def _std_normal_cdf(z: torch.Tensor) -> torch.Tensor:
    return 0.5 * (1.0 + torch.erf(z * _SQRT_HALF))


def _std_normal_pdf(z: torch.Tensor) -> torch.Tensor:
    return torch.exp(-0.5 * z * z) * _INV_SQRT_2PI


def _normal_abs_dev(y: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """E|X - y| for X ~ N(mu, sigma^2): sigma [z (2 Phi(z) - 1) + 2 phi(z)]."""
    z = (y - mu) / sigma
    return sigma * (z * (2.0 * _std_normal_cdf(z) - 1.0) + 2.0 * _std_normal_pdf(z))


def _gamma_abs_dev(y: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    """E|X - y| for X ~ Gamma(k, rate=beta) via regularised incomplete gamma P.

    E|X - y| = y (2 P(k, beta y) - 1) + (k / beta)(1 - 2 P(k + 1, beta y)).
    The backward of P(k, x) is singular at x = 0 for k < 1, so beta*y is
    floored at 1e-7; this leaves zero-expression forward values at the Gamma mean.
    """
    beta_y = (beta * y).clamp(min=1e-7)
    p_k = torch.special.gammainc(y.new_tensor(K_GAMMA), beta_y)
    p_k1 = torch.special.gammainc(y.new_tensor(K_GAMMA + 1.0), beta_y)
    return y * (2.0 * p_k - 1.0) + (K_GAMMA / beta) * (1.0 - 2.0 * p_k1)


def _gamma_normal_cross_term(beta: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """B_gn = E_G E_N |G - N|, integrating t = beta*G = u^4.

    At k = 0.75 the substitution removes the t^(-1/4) endpoint singularity.
    Four intervals resolve the Normal transition even at the smallest sigma;
    each uses 32 nodes, including the intervals outside mu +/- 8 sigma.
    """
    nodes, weights = _quadrature(beta.device)
    boundaries = torch.cat([
        torch.zeros_like(beta), beta * (mu - 8.0 * sigma), beta * mu,
        beta * (mu + 8.0 * sigma), torch.full_like(beta, _GAMMA_INTEGRATION_LIMIT),
    ], dim=1)
    # The integral has fixed bounds: differentiate its integrand, not the
    # adaptive mesh. This also avoids the singular derivative of 0**(1/4).
    boundaries = boundaries.detach().clamp(0.0, _GAMMA_INTEGRATION_LIMIT).pow(0.25)
    half_width = 0.5 * (boundaries[:, 1:] - boundaries[:, :-1])
    midpoint = 0.5 * (boundaries[:, 1:] + boundaries[:, :-1])
    u = (midpoint.unsqueeze(-1) + half_width.unsqueeze(-1) * nodes).flatten(start_dim=1)
    integration_weights = (half_width.unsqueeze(-1) * weights).flatten(start_dim=1)
    t = u.pow(4)
    gamma_points = t / beta
    normal_dev = _normal_abs_dev(gamma_points, mu, sigma)
    gamma_measure = 4.0 * u.pow(4.0 * K_GAMMA - 1.0) * torch.exp(-t) * _INV_GAMMA_K
    return (normal_dev * gamma_measure * integration_weights).sum(dim=-1, keepdim=True)


def _finite_row_crps(params: MdnParams, y: torch.Tensor) -> torch.Tensor:
    """Analytical CRPS, shape (B, 1), for finite targets ``y`` of shape (B, 1)."""
    w_zero, w_gamma, w_normal = _weights(params)
    beta = params['gamma_beta'].float()
    mu = params['normal_mu'].float()
    sigma = params['normal_sigma'].float()

    expected_abs_dev = (
        w_zero * y.abs()
        + w_gamma * _gamma_abs_dev(y, beta)
        + w_normal * _normal_abs_dev(y, mu, sigma)
    )
    pairwise = (
        w_gamma * w_gamma * (2.0 / (beta * _BETA_K_HALF))
        + w_normal * w_normal * (_TWO_OVER_SQRT_PI * sigma)
        + 2.0 * w_zero * w_gamma * (K_GAMMA / beta)
        + 2.0 * w_zero * w_normal * _normal_abs_dev(torch.zeros_like(y), mu, sigma)
        + 2.0 * w_gamma * w_normal * _gamma_normal_cross_term(beta, mu, sigma)
    )
    return expected_abs_dev - 0.5 * pairwise


def mixture_crps_rows(params: MdnParams, target: torch.Tensor) -> torch.Tensor:
    """Per-row CRPS, shape (B,), NaN where the target is not finite (evaluation only)."""
    valid = torch.isfinite(target).view(-1)
    rows = torch.full((valid.shape[0],), float('nan'), dtype=torch.float32, device=target.device)
    if valid.any():
        finite_params = {key: value.to(target.device)[valid] for key, value in params.items()}
        rows[valid] = _finite_row_crps(finite_params, target.view(-1, 1)[valid].float()).view(-1)
    return rows


def mixture_crps(
    params: MdnParams,
    target: torch.Tensor,
    sample_weight: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Weighted CRPS sum and denominator over rows with finite targets.

    Weights are rescaled to mean 1 within the call, so ``crps_sum / denom`` is
    the weighted mean CRPS. Rows with non-finite targets are removed before any
    distribution math so they leave no backward path. Returns ``(0, 0)`` when
    no target is finite.
    """
    device = target.device
    valid = torch.isfinite(target).view(-1)
    if not valid.any():
        return target.new_tensor(0.0), target.new_tensor(0.0)

    y = target.view(-1, 1)[valid].float()
    params = {key: value.to(device)[valid] for key, value in params.items()}
    crps = _finite_row_crps(params, y)

    if sample_weight is None:
        denom = y.new_tensor(float(y.shape[0]))
    else:
        weight = sample_weight.to(device=device, dtype=torch.float32).reshape(-1, 1)[valid]
        # Zero-variance validation genes can make every weight in a batch zero.
        weight = weight / weight.mean().clamp(min=1e-8)
        crps = crps * weight
        denom = weight.sum()
    return crps.sum(), denom.clamp(min=1)
