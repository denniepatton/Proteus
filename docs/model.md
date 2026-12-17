# The BioDVN model

Architecture, objective, batch sampling and the ablation switches. Released
models and which to use are in the [README](../README.md); how the
manuscript's models were chosen is in [analysis/README.md](../analysis/README.md).

**BioDVN** (biologically-informed disentangling variational network): per gene, a
grouped Conv1D over the signal channels and a Conv2D over the sequence feed residual
Conv2D reduction blocks and a dense funnel to a 64-d summary. Joined with the 27
scalars, it is encoded by parallel tumor and background VAE encoders. Each latent
drives a mixture-density head over three components — a point mass at 0, a
Gamma(k = 0.75) and a Normal — so every prediction is a full distribution. The
tumor head is supervised with tumor RNA and the background head with
healthy-donor RNA; the sample's tumor fraction is neither an input nor a
training target.

Training minimises

L = CRPS_T + β_background · CRPS_B + β_kl · KL,

the unweighted analytical CRPS of both heads plus the KL regulariser of the two
latents. Expression is fitted with CRPS across the full continuous range, without an
event-specific loss and without expression cutoffs. The Gamma–Normal CRPS cross
term uses endpoint-regularised, split quadrature to resolve both the Gamma
density near zero and narrow Normal components; training, validation and trial
scoring share that calculation.

Gene emphasis comes from the sampler: each 64-row batch holds
`training.genes_per_batch` genes (64 in the released models, one sample per
gene; 4 would give 4 genes × 16 samples). Gene g is drawn with probability u / G + (1 − u) · V_g / Σ V, where
u = `training.uniform_gene_fraction` keeps silent and stable genes learned and
V_g is the training tumor variance pooled with equal weight per source. A gene's
rows are split between the sources holding it by a multinomial draw with
probability ∝ n_s^α, where n_s counts independent label units (patients, or the
PDX origins of synthetic mixtures) and α = `training.source_temperature` (0: equal
shares per source, 1: equal shares per label unit).

Ablations change one thing about the model and keep every other setting
(`configs/experiments/tds-*.yaml`). `model.channel_mode` selects the inputs:

| `channel_mode` | Signal tracks | Sequence | TSS scalars | Gene-body scalars | Reference scalars |
|---|---|---|---|---|---|
| `all` (the model) | ✓ | ✓ | ✓ | ✓ | ✓ |
| `no_seq` | ✓ | – | ✓ | ✓ | ✓ |
| `only_seq` | – | ✓ | – | – | – |
| `scalars_only` (regional features) | – | – | ✓ | ✓ | ✓ |
| `signals_only` (spatial profile) | ✓ | – | – | – | ✓ |
| `signals_tss` (spatial profile + TSS) | ✓ | – | ✓ | – | ✓ |

The reference scalars are gene annotations, not cfDNA, so they stay with every
ablation of the cfDNA inputs; `only_seq` asks what the sequence alone predicts and
drops them too (and, having no cfDNA to disentangle, trains without the KL term).
`scalars_only` has no promoter profile and therefore no convolutional encoder.
`model.head: point` is the deterministic control: the full inputs and network,
with each mixture head replaced by one location of fixed narrow spread (a Normal
of SD 0.10 carrying all the weight). Its CRPS is a smoothed absolute error
(|y − location| − 0.056 away from the label), so the network is trained without a
predictive distribution to shape, while its outputs keep the columns of every
other model; its intervals are 0.33 wide by construction and are not a forecast.

## Released models

| Model | Trained on | Use it for |
|---|---|---|
| `production_model` (default) | Every labelled cohort: CRPC-RA, CRPC-WCDT, SCLC, BLCA-RA and CUP patients, prostate and SCLC PDX with their synthetic admixtures, healthy donors | New samples |
| `manuscript_model` | The TDS training set only: CRPC-RA and SCLC patients, prostate and SCLC PDX with their synthetic admixtures, healthy donors | Reproducing the manuscript; every other cohort is held out from it |
| `manuscript_model_no-seq`, `_only-seq`, `_scalars-only`, `_signals-only`, `_signals-tss` | The TDS training set, with one subset of the inputs (above) | The manuscript's input ablations |
| `manuscript_model_point` | The TDS training set, with the deterministic point head | The manuscript's control without a predictive distribution |
