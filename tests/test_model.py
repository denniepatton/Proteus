"""Checks for CRPS integration, the input modes, the point head, the objective and the latent probe."""

import math
import unittest
from itertools import product

import numpy as np
import torch
import torch.nn.functional as F

from proteus.data.store import PROFILE_LENGTH, REFERENCE_SCALARS, SCALAR_FEATURES, SIGNAL_CHANNELS
from proteus.model import BioDVN, BioDVNConfig, BioDVNLoss, LossConfig
from proteus.model.biodvn import CHANNEL_MODES
from proteus.model.mdn import (
    K_GAMMA, Y_MAX, PointHead, _gamma_normal_cross_term, _mixture_cdf, mixture_crps, mixture_crps_rows, mixture_mean, mixture_quantile,
)
from proteus.training.diagnostics import linear_probe

__all__ = ['CrpsTests', 'InputModeTests', 'PointHeadTests', 'ObjectiveTests', 'ProbeTests']


def _reference_cross_term(
    beta: np.ndarray, mu: np.ndarray, sigma: np.ndarray,
) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    """Independent, dense fixed-mesh integral and analytic parameter derivatives."""
    nodes, weights = np.polynomial.legendre.leggauss(16)
    edges = np.linspace(0.0, 80.0 ** 0.25, 257)
    half_width = np.diff(edges) / 2
    midpoint = (edges[1:] + edges[:-1]) / 2
    u = (midpoint[:, None] + half_width[:, None] * nodes).ravel()
    measure = (
        (half_width[:, None] * weights).ravel()
        * 4 * u ** (4 * K_GAMMA - 1) * np.exp(-u ** 4) / math.gamma(K_GAMMA)
    )
    gamma_points = u ** 4 / beta
    z = (gamma_points - mu) / sigma
    erf = np.fromiter(
        (math.erf(float(value) / math.sqrt(2)) for value in z.ravel()),
        dtype=np.float64, count=z.size,
    ).reshape(z.shape)
    twice_pdf = 2 * np.exp(-z ** 2 / 2) / math.sqrt(2 * math.pi)
    value = (sigma * (z * erf + twice_pdf) * measure).sum(axis=1, keepdims=True)
    derivatives = tuple(
        (derivative * measure).sum(axis=1, keepdims=True)
        for derivative in (-gamma_points / beta * erf, -erf, twice_pdf)
    )
    return value, derivatives


class CrpsTests(unittest.TestCase):
    def test_cross_term_and_gradients_match_independent_integration(self) -> None:
        cases = list(product((0.010001, 1.25, 2.500001), (2.5, 10.75, 19.0), (0.1, 2.55, 5.0)))
        cases += [(1.25, 4.0, 0.5), (0.09375, 10.0, 0.1)]
        values = np.asarray(cases)
        beta, mu, sigma = K_GAMMA / values[:, 0:1], values[:, 1:2], values[:, 2:3]
        expected, derivatives = _reference_cross_term(beta, mu, sigma)
        for dtype in (torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                inputs = [torch.tensor(value, dtype=dtype, requires_grad=True) for value in (beta, mu, sigma)]
                actual = _gamma_normal_cross_term(*inputs)
                actual.sum().backward()
                np.testing.assert_allclose(actual.detach().numpy(), expected, rtol=2e-6, atol=1e-5)
                for value, derivative in zip(inputs, derivatives):
                    self.assertTrue(torch.isfinite(value.grad).all())
                    np.testing.assert_allclose(value.grad.numpy(), derivative, rtol=2e-5, atol=2e-5)

    def test_mixed_crps_has_finite_gradients_including_zero_labels(self) -> None:
        logits = torch.zeros(3, 3, requires_grad=True)
        beta = torch.tensor([[75.0], [0.3], [0.6]], requires_grad=True)
        mu = torch.tensor([[2.5], [19.0], [4.0]], requires_grad=True)
        sigma = torch.tensor([[0.1], [5.0], [0.5]], requires_grad=True)
        params = {
            'log_pi': logits.log_softmax(dim=1), 'gamma_beta': beta,
            'normal_mu': mu, 'normal_sigma': sigma,
        }
        score, count = mixture_crps(params, torch.tensor([[0.0], [19.0], [4.0]]))
        (score / count).backward()
        self.assertTrue(torch.isfinite(score))
        for value in (logits, beta, mu, sigma):
            self.assertTrue(torch.isfinite(value.grad).all())

    def test_quantile_is_exactly_zero_where_the_mass_at_zero_reaches_the_level(self) -> None:
        # Rows: 20% and 4% point mass at zero with the Normal far from zero; 1% point mass with a Normal straddling zero.
        params = {
            'log_pi': torch.tensor([[0.20, 0.30, 0.50], [0.04, 0.46, 0.50], [0.01, 0.09, 0.90]]).log(),
            'gamma_beta': torch.tensor([[0.5], [0.5], [0.5]]),
            'normal_mu': torch.tensor([[6.0], [6.0], [0.5]]),
            'normal_sigma': torch.tensor([[1.0], [1.0], [1.0]]),
        }
        quantiles = mixture_quantile(params, quantiles=(0.05, 0.95))
        self.assertEqual(quantiles[0, 0].item(), 0.0)
        self.assertGreater(quantiles[1, 0].item(), 0.0)
        # The Normal mass below zero counts towards the CDF at zero: 0.01 + 0.9 * Phi(-0.5) > 0.05.
        self.assertEqual(quantiles[2, 0].item(), 0.0)
        positive = quantiles[:, 1]
        self.assertTrue((positive > 0).all())
        np.testing.assert_allclose(_mixture_cdf(positive, params).numpy(), 0.95, atol=1e-5)
        np.testing.assert_allclose(_mixture_cdf(quantiles[1:2, 0], {key: value[1:2] for key, value in params.items()}).numpy(), 0.05, atol=1e-5)


def _config(**overrides: object) -> BioDVNConfig:
    values = dict(
        channel_mode='all', head='mixture', signal_filters=2, signal_ksize=3, sequence_ksize=9, interaction_ksize=5,
        initial_reduction_channels=8, n_reductions=3, funnel_reduction_factor=4, reduction_dilation=3,
        encoder_start=32, latent_size=8, mdn_hidden=16, mdn_final=4, dropout_rate=0.0,
    )
    values.update(overrides)
    return BioDVNConfig(**values)


def _features(batch: int) -> dict:
    return {
        'TSS_signals': torch.rand(batch, PROFILE_LENGTH, len(SIGNAL_CHANNELS)),
        'TSS_nucleotides': F.one_hot(torch.randint(0, 4, (batch, PROFILE_LENGTH)), 4).float(),
        'TSS_features': torch.randn(batch, len(SCALAR_FEATURES)),
        'GB_features': torch.randn(batch, len(SCALAR_FEATURES)),
        'ref_scalars': torch.randn(batch, len(REFERENCE_SCALARS)),
    }


class InputModeTests(unittest.TestCase):
    def test_each_mode_responds_to_exactly_its_own_inputs(self) -> None:
        used_inputs = {
            'all': {'TSS_signals', 'TSS_nucleotides', 'TSS_features', 'GB_features', 'ref_scalars'},
            'no_seq': {'TSS_signals', 'TSS_features', 'GB_features', 'ref_scalars'},
            'only_seq': {'TSS_nucleotides'},
            'scalars_only': {'TSS_features', 'GB_features', 'ref_scalars'},
            'signals_only': {'TSS_signals', 'ref_scalars'},
            'signals_tss': {'TSS_signals', 'TSS_features', 'ref_scalars'},
        }
        self.assertEqual(set(used_inputs), set(CHANNEL_MODES))
        torch.manual_seed(0)
        features, other = _features(3), _features(3)
        for mode, used in used_inputs.items():
            model = BioDVN(_config(channel_mode=mode)).eval()
            self.assertEqual(model.signal_processor is None, mode == 'scalars_only')
            with torch.no_grad():
                intact = model(features)['tumor_exp']
                self.assertEqual(tuple(intact.shape), (3, 1))
                self.assertTrue(torch.isfinite(intact).all())
                for key in features:
                    changed = model({**features, key: other[key]})['tumor_exp']
                    self.assertEqual(not torch.equal(changed, intact), key in used, f'{mode}: {key}')


class PointHeadTests(unittest.TestCase):
    def test_point_head_scores_as_smoothed_absolute_error_over_the_label_range(self) -> None:
        torch.manual_seed(0)
        head = PointHead(input_dim=8, hidden_dim=16, final_dim=4)
        params = head(torch.randn(5, 8))
        torch.testing.assert_close(mixture_mean(params), params['normal_mu'])

        # Locations and labels over the whole label range, including both at zero.
        location = torch.tensor([1e-6, 0.02, 0.5, 3.0, 9.0, Y_MAX - 1e-4], dtype=torch.float32)
        labels = torch.tensor([0.0, 0.05, 2.0, 9.0, Y_MAX])
        mu = location.repeat_interleave(len(labels)).view(-1, 1).requires_grad_(True)
        y = labels.repeat(len(location)).view(-1, 1)
        template = head(torch.zeros(len(mu), 8))
        rows = mixture_crps_rows({**template, 'normal_mu': mu}, y)
        rows.sum().backward()
        self.assertTrue(torch.isfinite(rows).all() and torch.isfinite(mu.grad).all())
        sigma = float(template['normal_sigma'][0])
        excess = rows.detach() - (y - mu.detach()).abs().view(-1)
        self.assertTrue((excess <= sigma * (2.0 / math.sqrt(2.0 * math.pi) - 1.0 / math.sqrt(math.pi)) + 1e-4).all())
        self.assertTrue((excess >= -sigma / math.sqrt(math.pi) - 1e-4).all())
        far = ((y - mu.detach()).abs() > 0.5).view(-1)
        torch.testing.assert_close(mu.grad.view(-1)[far], torch.sign(mu.detach() - y).view(-1)[far], atol=1e-4, rtol=0)

        model = BioDVN(_config(head='point')).train()
        loss, _ = BioDVNLoss(LossConfig(beta_background=2.0, beta_kl=0.025), sequence_only=False)(
            model(_features(3)), {'tumor_exp': torch.tensor([[0.0], [4.0], [9.0]]), 'background_exp': torch.tensor([[1.0], [float('nan')], [3.0]])},
        )
        loss.backward()
        self.assertTrue(all(torch.isfinite(parameter.grad).all() for parameter in model.parameters() if parameter.grad is not None))


class ObjectiveTests(unittest.TestCase):
    def test_objective_is_two_crps_terms_and_the_weighted_kl_and_outputs_carry_no_tumor_fraction(self) -> None:
        torch.manual_seed(0)
        model = BioDVN(_config()).train()
        outputs = model(_features(3))
        self.assertEqual(
            set(outputs),
            {'tumor_mdn', 'background_mdn', 'tumor_exp', 'background_exp',
             'z_tumor_mean', 'z_tumor_log_var', 'z_background_mean', 'z_background_log_var'},
        )
        labels = {'tumor_exp': torch.tensor([[0.0], [4.0], [9.0]]), 'background_exp': torch.tensor([[1.0], [float('nan')], [3.0]])}
        loss, metrics = BioDVNLoss(LossConfig(beta_background=2.0, beta_kl=0.025), sequence_only=False)(outputs, labels)
        expected = metrics['tumor_crps'] + 2.0 * metrics['background_crps'] + 0.025 * metrics['kl_loss']
        self.assertAlmostEqual(loss.item(), float(expected), places=5)
        with torch.no_grad():
            self.assertEqual(set(model.eval()(_features(3))), {'tumor_mdn', 'background_mdn', 'tumor_exp', 'background_exp'})


class ProbeTests(unittest.TestCase):
    def test_probe_reads_sample_type_only_from_latents_that_hold_it(self) -> None:
        generator = np.random.default_rng(0)
        n_samples, rows_per_sample = 24, 40
        cohorts = ['A', 'B', 'C'] * (n_samples // 3)
        tfx = generator.uniform(0.1, 0.9, n_samples)
        row_sample = np.repeat(np.arange(n_samples), rows_per_sample)
        noise = generator.normal(size=(n_samples * rows_per_sample, 6))
        is_target = [cohort != 'C' for cohort in cohorts]

        blind = linear_probe(noise, row_sample, cohorts, tfx, is_target)
        self.assertLess(abs(blind['cohort_balanced_accuracy'] - blind['cohort_chance']), 0.08)
        self.assertLess(blind['tfx_sample_r_all'], 0.4)

        informed = noise.copy()
        informed[:, 0] += 3.0 * np.asarray([cohorts[index] == 'B' for index in row_sample])
        informed[:, 1] += 3.0 * np.asarray([cohorts[index] == 'C' for index in row_sample])
        informed[:, 2] += 5.0 * tfx[row_sample]
        sighted = linear_probe(informed, row_sample, cohorts, tfx, is_target)
        self.assertGreater(sighted['cohort_balanced_accuracy'], 0.8)
        self.assertGreater(sighted['tfx_sample_r_all'], 0.9)
        self.assertGreater(sighted['tfx_sample_r_target'], 0.9)


if __name__ == '__main__':
    unittest.main()
