"""BioDVN: biologically-informed disentangling variational network.

Per gene, a convolutional stack summarises the +/-1 kb TSS signal profile
(fragmentomic channels and/or nucleotide sequence). The summary is joined with
TSS, gene-body and reference scalars and encoded by two parallel VAE encoders
(tumor and background). Each latent feeds its own output head, the tumor head
supervised with tumor RNA and the background head with healthy-donor RNA; the
sample's tumor fraction is neither an input nor a training target.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from proteus.data.store import PROFILE_LENGTH, REFERENCE_SCALARS, SCALAR_FEATURES
from proteus.model.mdn import MdnParams, MixtureDensityHead, PointHead, mixture_mean

N_SIGNAL_CHANNELS = 9  # 8 Triton tracks + fragment-length-unavailable mask
N_SCALAR_FEATURES = len(SCALAR_FEATURES)
N_REFERENCE_SCALARS = len(REFERENCE_SCALARS)
SIGNAL_SUMMARY_DIM = 64
# Inputs of each mode: (signal tracks, sequence, TSS scalars, gene-body scalars, reference scalars).
# 'all' is the model; the others are input ablations. Reference scalars are gene annotations, not
# cfDNA, so they stay with every ablation of the cfDNA inputs and leave only with 'only_seq',
# which asks what the sequence alone predicts.
CHANNEL_MODE_INPUTS: Dict[str, Tuple[bool, bool, bool, bool, bool]] = {
    'all': (True, True, True, True, True),
    'no_seq': (True, False, True, True, True),
    'only_seq': (False, True, False, False, False),
    'scalars_only': (False, False, True, True, True),
    'signals_only': (True, False, False, False, True),
    'signals_tss': (True, False, True, False, True),
}
CHANNEL_MODES = tuple(CHANNEL_MODE_INPUTS)
HEADS = ('mixture', 'point')

__all__ = ['BioDVNConfig', 'BioDVN', 'CHANNEL_MODES', 'HEADS']


@dataclass(frozen=True)
class BioDVNConfig:
    """Architecture of one BioDVN model.

    ``channel_mode`` selects the inputs. ``'all'`` uses the signal tracks,
    the sequence and every scalar. The ablations are ``'no_seq'`` (no
    sequence), ``'only_seq'`` (the sequence alone), ``'scalars_only'`` (the
    region-level scalars, no promoter profile), ``'signals_only'`` (the signal
    tracks with the reference scalars) and ``'signals_tss'`` (the signal
    tracks with the TSS and reference scalars).

    ``head`` is ``'mixture'`` (the three-component mixture density) or
    ``'point'``, the deterministic control: one location per head with a
    fixed narrow spread, so the same network is trained without a predictive
    distribution to shape.

    ``signal_ksize`` and ``sequence_ksize`` are the first-layer kernel widths
    (bp) over the signal tracks and the one-hot sequence: signal tracks are
    smooth, while a sequence kernel of 9-15 bp spans a transcription-factor
    motif in one filter.
    """
    channel_mode: str
    head: str
    signal_filters: int
    signal_ksize: int
    sequence_ksize: int
    interaction_ksize: int
    initial_reduction_channels: int
    n_reductions: int
    funnel_reduction_factor: int
    reduction_dilation: int
    encoder_start: int
    latent_size: int
    mdn_hidden: int
    mdn_final: int
    dropout_rate: float

    def __post_init__(self) -> None:
        if self.channel_mode not in CHANNEL_MODES:
            raise ValueError(f'channel_mode must be one of {CHANNEL_MODES}, got {self.channel_mode!r}.')
        if self.head not in HEADS:
            raise ValueError(f'head must be one of {HEADS}, got {self.head!r}.')
        if self.signal_ksize % 2 != self.sequence_ksize % 2:
            raise ValueError('signal_ksize and sequence_ksize must have the same parity so their outputs centre-align.')
        if self.funnel_reduction_factor not in (2, 4):
            raise ValueError(f'funnel_reduction_factor must be 2 or 4, got {self.funnel_reduction_factor}.')

    @property
    def uses_signals(self) -> bool:
        return CHANNEL_MODE_INPUTS[self.channel_mode][0]

    @property
    def uses_sequence(self) -> bool:
        return CHANNEL_MODE_INPUTS[self.channel_mode][1]

    @property
    def uses_tss_scalars(self) -> bool:
        return CHANNEL_MODE_INPUTS[self.channel_mode][2]

    @property
    def uses_gene_body_scalars(self) -> bool:
        return CHANNEL_MODE_INPUTS[self.channel_mode][3]

    @property
    def uses_reference_scalars(self) -> bool:
        return CHANNEL_MODE_INPUTS[self.channel_mode][4]

    @property
    def uses_promoter(self) -> bool:
        """Whether the convolutional promoter encoder exists (signal tracks or sequence in use)."""
        return self.uses_signals or self.uses_sequence

    @property
    def sequence_only(self) -> bool:
        return self.channel_mode == 'only_seq'

    @property
    def first_layer_ksize(self) -> int:
        """Widest first-layer kernel in use; the joined signal/sequence map has PROFILE_LENGTH - it + 1 positions."""
        widths = ([self.signal_ksize] if self.uses_signals else []) + ([self.sequence_ksize] if self.uses_sequence else [])
        return max(widths)


def _conv_layer_norm(channels: int) -> nn.GroupNorm:
    # GroupNorm with one group normalises over (C, spatial) per sample, i.e. a
    # LayerNorm for convolutional tensors whose channel axis is not last.
    return nn.GroupNorm(1, channels, eps=1e-5)


def _dense_block(in_dim: int, out_dim: int, dropout_rate: float) -> List[nn.Module]:
    """Linear -> LayerNorm -> ReLU -> Dropout.

    The Dropout module is present even at p=0 so that Sequential indices, and
    therefore state_dict keys, do not depend on the rate.
    """
    return [nn.Linear(in_dim, out_dim), nn.LayerNorm(out_dim, eps=1e-5), nn.ReLU(), nn.Dropout(dropout_rate)]


def reduction_output_length(length: int, interaction_ksize: int, dilation: int, n_reductions: int) -> int:
    """Promoter-axis length after ``n_reductions`` (valid dilated conv + stride-2 pool) steps."""
    for _ in range(n_reductions):
        length = (length - dilation * (interaction_ksize - 1)) // 2
    return length


class SignalProcessingBlock(nn.Module):
    """Per-channel grouped Conv1D for signals and a Conv2D over the 4-row one-hot sequence.

    With different kernel widths the two valid-convolution outputs differ in
    length; both are centre-cropped to the shorter so each output position
    stays centred on the same base.
    """

    def __init__(self, config: BioDVNConfig):
        super().__init__()
        self.output_length = PROFILE_LENGTH - config.first_layer_ksize + 1
        self.conv1d_signals: Optional[nn.Sequential] = None
        self.conv2d_nt: Optional[nn.Sequential] = None
        self.out_channels = 0
        if config.uses_signals:
            channels = N_SIGNAL_CHANNELS * config.signal_filters
            self.conv1d_signals = nn.Sequential(
                nn.Conv1d(N_SIGNAL_CHANNELS, channels, kernel_size=config.signal_ksize, groups=N_SIGNAL_CHANNELS),
                _conv_layer_norm(channels),
                nn.ReLU(),
            )
            self.out_channels += channels
        if config.uses_sequence:
            self.conv2d_nt = nn.Sequential(
                nn.Conv2d(1, config.signal_filters, kernel_size=(4, config.sequence_ksize)),
                _conv_layer_norm(config.signal_filters),
                nn.ReLU(),
            )
            self.out_channels += config.signal_filters

    def forward(self, signals: Optional[torch.Tensor], nucleotides: Optional[torch.Tensor]) -> torch.Tensor:
        parts: List[torch.Tensor] = []
        if self.conv1d_signals is not None:
            parts.append(self.conv1d_signals(signals.permute(0, 2, 1)))
        if self.conv2d_nt is not None:
            parts.append(self.conv2d_nt(nucleotides.permute(0, 2, 1).unsqueeze(1)).squeeze(2))
        parts = [self._centre_crop(part) for part in parts]
        merged = torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]
        return merged.permute(0, 2, 1)  # (batch, length, channels)

    def _centre_crop(self, x: torch.Tensor) -> torch.Tensor:
        offset = (x.shape[-1] - self.output_length) // 2
        return x[..., offset:offset + self.output_length]


class ReductionBlock(nn.Module):
    """Cross-channel Conv2D refinement with residual skips and stride-2 average pooling.

    Each step: main = GroupNorm(Conv2D(x)); skip = LayerNorm(Linear(x)) centre-cropped
    to the main length; x = AvgPool(ReLU(LayerNorm(main + skip))). Channels
    halve from ``initial_reduction_channels`` each step.
    """

    def __init__(self, in_channels: int, config: BioDVNConfig):
        super().__init__()
        self.convs = nn.ModuleList()
        self.conv_norms = nn.ModuleList()
        self.skip_projections = nn.ModuleList()
        self.skip_norms = nn.ModuleList()
        # Normalising the residual sum prevents magnitude drift across steps under float16.
        self.post_add_norms = nn.ModuleList()
        self.pool = nn.AvgPool1d(kernel_size=2)
        self.crop_offset = config.reduction_dilation * (config.interaction_ksize - 1) // 2
        channels = in_channels
        for step in range(config.n_reductions):
            out_channels = max(config.initial_reduction_channels // (2 ** step), 1)
            self.convs.append(nn.Conv2d(
                1, out_channels, kernel_size=(config.interaction_ksize, channels),
                dilation=(config.reduction_dilation, 1),
            ))
            self.conv_norms.append(_conv_layer_norm(out_channels))
            self.skip_projections.append(nn.Linear(channels, out_channels))
            self.skip_norms.append(nn.LayerNorm(out_channels, eps=1e-5))
            self.post_add_norms.append(nn.LayerNorm(out_channels, eps=1e-5))
            channels = out_channels
        self.out_channels = channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for conv, conv_norm, skip_projection, skip_norm, post_add_norm in zip(
            self.convs, self.conv_norms, self.skip_projections, self.skip_norms, self.post_add_norms,
        ):
            residual = skip_norm(skip_projection(x))
            main = conv_norm(conv(x.unsqueeze(1))).squeeze(-1).permute(0, 2, 1)
            residual = residual[:, self.crop_offset:self.crop_offset + main.shape[1], :]
            x = F.relu(post_add_norm(main + residual))
            x = self.pool(x.permute(0, 2, 1)).permute(0, 2, 1)
        return x


class ReducedSequenceSignalEncoder(nn.Module):
    """Flatten the reduced promoter map and compress it 1024 -> ... -> 64 by the funnel factor."""

    def __init__(self, input_channels: int, input_length: int, config: BioDVNConfig):
        super().__init__()
        self.input_shape = (input_length, input_channels)
        width = 1024
        layers = _dense_block(input_length * input_channels, width, config.dropout_rate)
        while width // config.funnel_reduction_factor > SIGNAL_SUMMARY_DIM:
            layers += _dense_block(width, width // config.funnel_reduction_factor, config.dropout_rate)
            width //= config.funnel_reduction_factor
        layers.append(nn.Linear(width, SIGNAL_SUMMARY_DIM))
        self.readout = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if tuple(x.shape[1:]) != self.input_shape:
            raise ValueError(f'Reduced signal map has shape {tuple(x.shape[1:])}, expected {self.input_shape}.')
        return self.readout(torch.flatten(x, start_dim=1))


class Encoder(nn.Module):
    """Funnel MLP (halving widths) to a Gaussian latent (mean, log-variance)."""

    def __init__(self, input_dim: int, latent_dim: int, start_dim: int, dropout_rate: float):
        super().__init__()
        layers = _dense_block(input_dim, start_dim, dropout_rate)
        width = start_dim
        while width > latent_dim and width // 2 >= latent_dim:
            layers += _dense_block(width, width // 2, dropout_rate)
            width //= 2
        self.layers = nn.Sequential(*layers)
        self.fc_mean = nn.Linear(width, latent_dim)
        self.fc_log_var = nn.Linear(width, latent_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        hidden = self.layers(x).float()
        # The latent projections feed exp() in sampling and the KL term; they must
        # run in float32 even inside an enclosing autocast region.
        with torch.amp.autocast('cuda', enabled=False):
            z_mean = self.fc_mean(hidden)
            z_log_var = self.fc_log_var(hidden)
        # Keeps exp(0.5 * log_var) and exp(log_var) finite in float32.
        return z_mean, z_log_var.clamp(-20.0, 20.0)


def _reparameterize(z_mean: torch.Tensor, z_log_var: torch.Tensor) -> torch.Tensor:
    std = torch.exp(0.5 * z_log_var)
    return z_mean + std * torch.randn_like(std)


class BioDVN(nn.Module):
    """Dual-encoder VAE with an output head each for tumor and background expression.

    ``forward`` returns a dict with ``tumor_mdn``/``background_mdn`` (mixture
    parameters) and ``tumor_exp``/``background_exp`` (mixture means). In
    training mode the heads see reparameterised latent samples and the dict
    also carries the latent statistics needed by
    :class:`proteus.model.losses.BioDVNLoss`; in eval mode the heads see
    latent means.
    """

    def __init__(self, config: BioDVNConfig):
        super().__init__()
        self.config = config
        # The promoter encoder (first layer, reductions, readout) exists only when a promoter input is used.
        self.signal_processor: Optional[SignalProcessingBlock] = None
        self.reduction: Optional[ReductionBlock] = None
        self.signal_encoder: Optional[ReducedSequenceSignalEncoder] = None
        if config.uses_promoter:
            self.signal_processor = SignalProcessingBlock(config)
            self.reduction = ReductionBlock(self.signal_processor.out_channels, config)
            reduced_length = reduction_output_length(
                self.signal_processor.output_length, config.interaction_ksize, config.reduction_dilation, config.n_reductions,
            )
            if reduced_length <= 0:
                raise ValueError(f'Architecture collapses the {PROFILE_LENGTH}-bp profile (reduced length {reduced_length}).')
            self.signal_encoder = ReducedSequenceSignalEncoder(self.reduction.out_channels, reduced_length, config)
        self._scalar_keys = [
            key for key, used in (
                ('TSS_features', config.uses_tss_scalars), ('GB_features', config.uses_gene_body_scalars),
                ('ref_scalars', config.uses_reference_scalars),
            ) if used
        ]
        self.encoder_input_dim = (
            (SIGNAL_SUMMARY_DIM if config.uses_promoter else 0)
            + N_SCALAR_FEATURES * (config.uses_tss_scalars + config.uses_gene_body_scalars)
            + N_REFERENCE_SCALARS * config.uses_reference_scalars
        )
        self.tumor_encoder = Encoder(self.encoder_input_dim, config.latent_size, config.encoder_start, config.dropout_rate)
        self.background_encoder = Encoder(self.encoder_input_dim, config.latent_size, config.encoder_start, config.dropout_rate)
        head = MixtureDensityHead if config.head == 'mixture' else PointHead
        self.tumor_mdn_head = head(config.latent_size, config.mdn_hidden, config.mdn_final)
        self.background_mdn_head = head(config.latent_size, config.mdn_hidden, config.mdn_final)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        # Glorot-uniform weights and zero biases for every dense and conv layer.
        if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d)):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def _promoter_summary(self, features: Dict[str, torch.Tensor]) -> torch.Tensor:
        signals = features['TSS_signals'][:, :, :N_SIGNAL_CHANNELS] if self.config.uses_signals else None
        nucleotides = features['TSS_nucleotides'] if self.config.uses_sequence else None
        return self.signal_encoder(self.reduction(self.signal_processor(signals, nucleotides)))

    def encode(self, features: Dict[str, torch.Tensor]) -> Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]:
        """Tumor and background latent (mean, log-variance) of each row."""
        parts = [self._promoter_summary(features)] if self.config.uses_promoter else []
        parts += [features[key] for key in self._scalar_keys]
        encoder_input = torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]
        return self.tumor_encoder(encoder_input), self.background_encoder(encoder_input)

    def forward(self, features: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor | MdnParams]:
        tumor_latent, background_latent = self.encode(features)
        if self.training:
            z_tumor = _reparameterize(*tumor_latent)
            z_background = _reparameterize(*background_latent)
        else:
            z_tumor, z_background = tumor_latent[0], background_latent[0]

        tumor_mdn = self.tumor_mdn_head(z_tumor)
        background_mdn = self.background_mdn_head(z_background)
        outputs: Dict[str, torch.Tensor | MdnParams] = {
            'tumor_mdn': tumor_mdn,
            'background_mdn': background_mdn,
            'tumor_exp': mixture_mean(tumor_mdn),
            'background_exp': mixture_mean(background_mdn),
        }
        if self.training:
            outputs.update({
                'z_tumor_mean': tumor_latent[0],
                'z_tumor_log_var': tumor_latent[1],
                'z_background_mean': background_latent[0],
                'z_background_log_var': background_latent[1],
            })
        return outputs
