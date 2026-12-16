# Proteus <img src="misc/Proteus_logo_v2.png" width="140" align="left">

**Uncertainty-aware inference of tumor gene expression from cell-free DNA whole-genome sequencing.**

Proteus predicts per-gene tumor (and background) mRNA abundance, in log₂(CPM + 1),
as a probability distribution from standard-depth cfDNA whole-genome sequencing.
Released weights predict directly from the outputs of
[Triton](https://github.com/denniepatton/Triton); the same package compiles
profiles into Zarr stores, trains or fine-tunes the BioDVN model and tunes it
with Optuna. This page covers using and retraining the tool. How the
accompanying manuscript's models, benchmarks and figures were produced is
documented in [analysis/README.md](analysis/README.md).

*Proteus, the prophetic "old man of the sea," would change form before ultimately
revealing the truth. Like Proteus, this tool transforms cfDNA data to reveal the
expression landscape hidden within.*
<br clear="all"/>

## The Pantheon

Proteus is part of **The Pantheon** — a suite of cfDNA processing and analysis
tools. [Triton](https://github.com/denniepatton/Triton) generates bp-resolution
fragmentomic and nucleosome signal profiles from cfDNA BAM/CRAM files. Proteus
consumes these profiles to predict tumor gene expression, while
[Keraon](https://github.com/denniepatton/Keraon) uses them to predict tumor
subtypes and their proportions.

<img src="misc/Pantheon.png">

## Installation

Python ≥ 3.10 and PyTorch ≥ 2.3. Install a PyTorch build for your platform
([pytorch.org](https://pytorch.org)) first, then:

```bash
git clone https://github.com/denniepatton/Proteus.git
cd Proteus
pip install -e .              # compile + predict
pip install -e '.[train]'     # + training and hyperparameter search (Optuna, matplotlib)
pip install -e '.[analysis]'  # + manuscript analysis, interpretation and test packages
```

The extras are quoted because several shells (zsh among them) expand square
brackets. `environment.yml` builds the full GPU environment (CUDA 12.1 PyTorch, the R packages
used by the analyses, and Proteus with all extras): `micromamba create -f environment.yml`.

Training requires an NVIDIA GPU (≥ 11 GB; tested on RTX 2080 Ti and L40S).
Prediction runs on a GPU when available and otherwise on CPU.

## Which model to use

| Intended use | Model |
|---|---|
| Predict expression in new cfDNA samples | `production_model` (the default) |
| Reproduce the manuscript's held-out predictions | `manuscript_model` |
| Reproduce the manuscript's cross-validation predictions | the TDS fold model that held the sample out (`CV-fold_<k>/final_model.pt` of `train_final.sh tds-cv`) |
| Evaluate a cohort that production training includes | the leave-one-cohort-out model that never saw it (`CV-fold_<k>/final_model.pt` of `train_final.sh production-cv`) |

The first two are released in `trained_models/`. The fold models are not
shipped; [Training](#training) gives the commands that produce them. A model
must not be scored on patients it was trained on.

## Quick start

[examples/minimal_inference/](examples/minimal_inference/) holds one cfDNA sample
cut down to 131 genes with its expected predictions: two commands check an
installation in a few seconds.

To predict expression for your own cfDNA samples:

1. Run [Triton](https://github.com/denniepatton/Triton) v2.1.0 on each GC-bias-corrected
   BAM/CRAM in both modes described under [Inputs](#inputs).
2. Describe the samples in a dataset YAML, compile them and predict with the
   released production model:

   ```yaml
   # my_cohort.yaml
   name: MyCohort
   tss_dir: my_cohort/TSS/results   # relative to input_dir
   gb_dir: my_cohort/GB/results
   labels:                           # relative to labels_dir; null when unavailable
     tfx: null
     tumor_exp: null
     background_exp: null
   ```

   ```bash
   python -m proteus compile my_cohort.yaml --input-dir /data/triton --zarr-dir /scratch/proteus_zarr
   python -m proteus predict --dataset my_cohort.yaml --zarr-dir /scratch/proteus_zarr --out results/MyCohort
   ```

   `predict` reads the stores with as many data-loader workers as there are
   CPUs available and reports the number; `--workers N` sets it (0 reads in the
   main process). The predictions do not depend on it.

3. Read `results/MyCohort/predictions_tumor.tsv`: one row per gene and sample
   with the predicted mean, its 5–95% interval and the mixture parameters (see
   [Outputs](#outputs)).

Which route fits your data:

- **New samples of any cancer type:** `production_model`, the default. It is
  trained on every labelled cohort and needs no labels from you.
- **Your own matched cfDNA and tumor RNA-seq:** train a model on them, alone or
  together with the bundled cohorts, or fine-tune the released weights (see
  [Training](#training)).
- **Reproducing the manuscript:** `manuscript_model` and the commands under
  [Manuscript](#manuscript).

## Inputs

Proteus starts from the per-sample outputs of
[Triton v2.1.0](https://github.com/denniepatton/Triton/releases/tag/v2.1.0), the
release the shipped weights were trained on, which you run on each cfDNA BAM/CRAM
beforehand, once per mode:

```bash
# TSS profiles: window mode, +/-1000 bp around each MANE TSS
python3 Triton/Triton.py --sample_name SAMPLE --input sample.bam --bias sample.GC_bias \
    --annotation config/site_lists/MANE.GRCh38.v1.3_TSS.bed \
    --reference_genome genome.fa --results_dir triton/TSS/results --run_mode window

# Gene-body features: region mode over the MANE transcript bodies
python3 Triton/Triton.py --sample_name SAMPLE --input sample.bam --bias sample.GC_bias \
    --annotation config/site_lists/MANE.GRCh38.v1.3_TranscriptBodies.bed \
    --reference_genome genome.fa --results_dir triton/GB/results --run_mode region
```

Both interval files are in the Triton repository under `config/site_lists/`; use
them as they are, since the gene names and intervals are what the weights were
trained on (the TSS file is also copied here as
[reference/MANE.GRCh38.v1.3_TSS.bed](reference/MANE.GRCh38.v1.3_TSS.bed)).
`--bias` is the sample's GC-bias file from Griffin. Triton's own README covers
its Snakemake workflow and options.

Each sample is a folder `<sample>/` containing `<sample>_TritonSignalProfiles.npz`
and/or `<sample>_TritonFeatures.tsv`. Per gene, Proteus uses:

| Input | Shape | Content and preprocessing |
|---|---|---|
| TSS signals | 2000 × 9 | depth, 5′ end density, 3′ end density, phased-nucleosome signal, short-fragment depth (<147 bp), long-fragment depth (≥147 bp), Gini–Simpson difference from the flank median, nucleosome peaks, Gini-unavailable mask. Triton's linear flank normalization is preserved; no window-mean normalization, log compression or smoothing is added. Fills and numerical bounds are specified below. |
| TSS sequence | 2000 × 4 | A/C/G/T one-hot reference sequence, reverse-complemented by Triton for minus-strand genes to align with the gene-oriented profiles. |
| TSS features, gene-body features | 12 each | fragment-length mean/SD/skew/excess kurtosis, sub-nucleosomal ratio, entropy, Gini–Simpson, nucleosome compaction/spacing/amplitude, mean region depth, relative region depth. Z-scored across genes within each sample, separately for TSS and gene bodies. Excess kurtosis first uses `sign(k) * log1p(abs(k))`, preserving negative and zero values; spacing and amplitude use log1p. Region depth enters twice: log1p of the raw depth (not z-scored; how much evidence the region holds) and its z-score across the sample's genes (relative depth, approximating copy-number and dosage state). |
| Reference scalars | 3 | exon count, transcript length, mRNA size from the bundled MANE reference (log, z-scored over the reference). |

Genes lacking a complete profile or reference entry, or missing more than half of
their raw TSS features, are excluded.

## Predicting with trained weights

**Input compatibility:** released weights are tied to the Triton outputs and the
stored encoding described under Inputs and Zarr store schema. Stores compiled
from an earlier Triton version or encoding must be recompiled; matching tensor
shapes do not make them compatible.

Released models live in `trained_models/` as `<name>.pt` (state dict) with the
architecture beside it as `<name>.json`. `predict` uses `production_model` unless
`--model` names another one or gives a path to a weights `.pt` file.

| Model | Trained on | Use it for |
|---|---|---|
| `production_model` (default) | Every labelled cohort: CRPC-RA, CRPC-WCDT, SCLC, BLCA-RA and CUP patients, prostate and SCLC PDX with their synthetic admixtures, healthy donors | New samples |
| `manuscript_model` | The TDS training set only: CRPC-RA and SCLC patients, prostate and SCLC PDX with their synthetic admixtures, healthy donors | Reproducing the manuscript; every other cohort is held out from it |
| `manuscript_model_no-seq`, `_only-seq`, `_scalars-only`, `_signals-only`, `_signals-tss` | The TDS training set, with one subset of the inputs (see Model) | The manuscript's input ablations |
| `manuscript_model_point` | The TDS training set, with the deterministic point head | The manuscript's control without a predictive distribution |

`production_model` is the model to use on new samples. When a study needs a
model that has never seen one of the production patient cohorts, pass the weights
of the matching leave-one-cohort-out fold to `--model`
(`results_training/proteus_production-model/CV-fold_<k>/final_model.pt`, with its
`model_config.json` copied beside it as `final_model.json`). The production and
manuscript models each use hyperparameters tuned on their own training set (see
Manuscript).

With the dataset YAML of the [Quick start](#quick-start):

```bash
python -m proteus compile my_cohort.yaml --input-dir /data/triton --zarr-dir /scratch/proteus_zarr
python -m proteus predict --dataset my_cohort.yaml --zarr-dir /scratch/proteus_zarr --out results/MyCohort
python -m proteus predict --model manuscript_model --dataset my_cohort.yaml --zarr-dir /scratch/proteus_zarr --out results/MyCohort_manuscript
```

`compile` writes one store per sample to `<zarr_dir>/<name>/zarr_files/` and a
`processing_manifest.json` that lists any samples it skipped and why (for example,
a sample absent from a configured TFX table). `verify` checks existing stores.
`predict` also accepts explicit stores (`--zarr a.zarr b.zarr`) and `--device cpu|cuda`.

`--workers` sets the parallel sample workers of `compile`; each holds a full
sample in memory. `--overwrite` recompiles the samples it finds but does not
remove stores of samples that are no longer present, so compile into a fresh
Zarr directory after changing a cohort's membership or the Triton version.
Inspect `processing_manifest.json` for skipped samples: store verification does
not establish that every expected sample was compiled.

### Outputs

`predict` writes `predictions_tumor.tsv` and `predictions_background.tsv` (rows:
genes, one block per sample; the tumor file is the one to use, the background
file describes the non-tumor cfDNA):

| Column | Meaning |
|---|---|
| `prediction_mean` | mean of the predictive distribution, log₂(CPM + 1) |
| `ci_q5`, `ci_q95` | its 5th and 95th percentiles, a 90% predictive interval. A quantile is exactly 0 when the predictive mass at zero already reaches its level |
| `pi_delta`, `pi_gamma`, `pi_normal` | weights of the three mixture components: a point mass at 0, a Gamma near 0 and a Normal for expressed genes |
| `gamma_beta`, `normal_mean`, `normal_stdev` | parameters of the Gamma and Normal components |

`pi_normal` is the model's belief that the gene is expressed in that sample. The
manuscript summarises it as the activity odds ratio,
AOR = log₂(π_normal / (1 − π_normal)): a gene is called active above 3, inactive
below −3, and no call is made in between. Predictions are most reliable for
samples with higher tumor fraction and depth; intervals widen where the profile
carries less evidence.

From Python:

```python
from pathlib import Path
from proteus.inference import default_device, load_model, predict
from proteus.paths import model_weights_path

device = default_device()
model = load_model(model_weights_path('production_model'), device)
predict(model, sorted(Path('/scratch/proteus_zarr/MyCohort/zarr_files').glob('*.zarr')), Path('results/MyCohort'), device)
```

### Locations

Each location resolves from the command-line flag, then an environment variable,
then `configs/paths.yaml` (copy [configs/paths.yaml.example](configs/paths.yaml.example);
the file is gitignored), then the repository default:

| Location | Flag | Environment variable | Default |
|---|---|---|---|
| Compiled stores | `--zarr-dir` | `PROTEUS_ZARR_DIR` | `data/zarr` |
| Profile base directory | `--input-dir` | `PROTEUS_INPUT_DIR` | `data/inputs` |
| Label TSVs | `--labels-dir` | `PROTEUS_LABELS_DIR` | `labels/` |
| Gene reference | `--reference` | `PROTEUS_REFERENCE` | `reference/MANE.GRCh38.v1.3.UniversalReference.tsv` |

## Program scores

To score a gene program (a signature or pathway) in your predictions on a fixed
scale, without tumor RNA or a cohort, use the standardized expression score of
[analysis/program_scores.py](analysis/program_scores.py) (needs the `analysis`
extra):

```python
import pandas as pd
from analysis.program_scores import ranking_universe, score_expression

predicted = pd.read_csv("results/MyCohort/predictions_tumor.tsv", sep="\t", index_col=0)
predicted = predicted.pivot(columns="sample", values="prediction_mean")   # genes x samples
scores = score_expression(predicted, {"AR_program": ["KLK3", "KLK2", "NKX3-1", "FKBP5", "TMPRSS2"]},
                          ranking_universe(predicted), min_size=3)
scores.standardized   # programs x samples, in s.d. of the reference patients
scores.ssgsea         # ssGSEA enrichment score of the same samples
```

The standardized score is the mean over a program's genes of
(x − mean) / max(sd, 0.5), where each gene's mean and s.d. come from the tumor
RNA of the 50 patients of the manuscript's training set
([reference/TDS_patient_expression_reference.tsv](reference/TDS_patient_expression_reference.tsv)).
It reads as the program's expression relative to that reference population,
depends on the one sample alone and works for a single new patient. The ssGSEA
score is the raw enrichment score, also a property of one sample; unlike a
normalised enrichment score it does not change with the other samples scored
beside it. [analysis/README.md](analysis/README.md) (Program scores) gives the
definitions, including the score over draws from the predictive distributions.

## Model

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

## Training

Train on your own matched cfDNA and tumor RNA-seq, alone or added to the bundled
cohorts, by compiling the samples with their labels (`labels.tumor_exp`, a genes ×
samples table of log₂(CPM + 1); `labels.tfx` is optional and used for reporting
only), listing them in a split TSV and pointing an experiment YAML at it. To
**fine-tune** instead of training from scratch, add a top-level
`init_weights: trained_models/production_model.pt` to the experiment: the model
starts from those weights, so its `model` section must equal the released
architecture (`trained_models/production_model.json`); a lower `max_lr` and fewer
`epochs` than the released experiment are the usual starting point.

Training uses a split TSV with `Cohort`, `Sample` and `Fold` columns
([data/TDS_sample-splits.tsv](data/TDS_sample-splits.tsv)) whose samples are
compiled under the Zarr directory, and an experiment YAML
([configs/experiments/tds.yaml](configs/experiments/tds.yaml)) with four sections:
`data` (splits, the healthy-donor RNA-seq table that weights background metrics,
seed, steps per epoch, and source groups, each with `target: true | false`), `model`
(architecture, including `channel_mode` and `head: mixture | point` (see Model), the first-layer
kernel widths `signal_ksize` and `sequence_ksize` (bp; same parity, outputs centre-cropped
to a common length), `n_reductions` (each dilated cross-channel reduction step doubles
the shared-weight receptive field: about 16, 42, 94, 198, 406 bp, reaching nucleosome and
phasing scales and shrinking the position-specific readout)),
`loss` and `training`. Every field must be present. Synthetic `PHT-Fold-<k>_<PDX>-<donor>`
samples are assigned to the source of their parent PDX. Folds 1..K are held out in
turn; `Fold` 0 marks training-only samples that are never held out. A source whose
samples carry only background labels (healthy donors) trains the background head
and is excluded from tumor gene statistics. When a held-out source has no training
samples (leave-one-cohort-out), its GVW weights use its own held-out label variance.

Model selection uses CRPS skill against a gene-climatology reference: the
empirical distribution of each gene's training-fold tumor labels in the same
source or, for a source without training labels, pooled over the training
target sources with equal weight per source. Per source,
ratio_s = Σ CRPS_model / Σ CRPS_climatology over all held-out (gene, sample)
rows, unweighted, and skill_s = 1 − ratio_s (> 0 beats climatology). The
objective is the soft maximum 0.1 · log Σ_s exp(ratio_s / 0.1) over **target**
sources (the deployment population, patient tumors); synthetic and PDX sources
are teaching data, trained on and reported but not optimised for. Validation
reports it as `val_tumor_skill_objective`, fold-final metrics as
`tumor_skill_objective`, and the tumor prediction TSV carries each row's
`reference_crps` and the sample's label `tfx`. With
`tuning.objectives: [skill, gvw_r]` a coordinated study is two-objective: the
pooled skill objective is minimised and balanced pooled GVW-r over target
sources is maximised. For studies focused on direct sample-specific prediction,
`tuning.objectives: [deviation_r2, gvw_r]` instead maximises the equal-source
mean of within-gene deviation R² and balanced GVW-r. Deviation R² is
1 − Σ(dp − dy)² / Σdy² after centring truth and prediction within each gene,
so it rewards the correct magnitude of sample-specific departures instead of
gene-level accuracy. Optuna's multi-objective TPE ranks trials by Pareto
dominance, and the report selects the highest-GVW-r trial whose primary
objective is within 0.01 of the best (`study_best.json` also lists the 0.02 and
0.03 choices and `report/pareto_front.png`). A study with `objectives: [skill]`
minimises the pooled skill objective alone.
`tuning.objectives: [gvw_crps]`, the objective of the final sweeps (TDS v14,
production v12), minimises the equal mean over target sources of
the gene-variance-weighted CRPS of the pooled out-of-fold predictions: the score
the loss optimises, weighted towards the genes that vary between patients, with
no climatology reference and no extra weight on the worst source, which is in
practice the smallest. Plain CRPS is dominated by getting each gene's level
right. The report then selects the highest balanced GVW-r among trials within
0.004 of the best, the seed-to-seed range of one configuration over two folds;
skill is still tabulated and plotted, and each trial reports
`tumor_latent_cohort_accuracy`, the mean over folds of the cohort accuracy of a
linear probe on its tumor latents (`latent_probe.json` in each fold).
Correlation alone cannot penalise compression or a mis-sized predictive spread, and CRPS-only
selection is not a guarantee against compression; assess continuous
reconstruction, within-gene spread and within-gene correlations without expression
cutoffs or threshold-based acceptance gates. GVW-Spearman rho and unweighted median per-gene Pearson
and Spearman correlations are pooled out-of-fold diagnostics; CRPS skill,
GVW-CRPS and the within-gene deviation statistics remain reported.

For a new experiment, a leave-one-cohort-out split over every labelled compiled
store can be written with the command below. The released experiments use the
frozen split files in `data/`; write a new file for a new experiment instead of
regenerating those.

```bash
python -m proteus splits --held-out CRPC-RA CRPC-WCDT SCLC BLCA-RA CUP \
    --train-only PC-PDX SCLC-PDX PHT HD-L --out data/Production_sample-splits.tsv
```

```bash
python -m proteus train configs/experiments/tds.yaml --fold 1   # one CV fold (omit --fold for all)
python -m proteus train-full configs/experiments/tds.yaml       # all samples → release weights
```

CV writes `<output_dir>/CV-fold_<k>/` (weights, out-of-fold
`validation-fold_<k>_predictions_{tumor,background}.tsv`, metrics JSON, plots) and,
after all folds, `cv_metrics_summary.tsv` (per fold) and `cv_metrics_summary.json`
(pooled out-of-fold skill objective and per-source metrics);
full training writes `<output_dir>/full_train/final_model.pt` and `model_config.json`;
copy them to `trained_models/<name>.pt` and `trained_models/<name>.json` to release the model.
Both use the fixed epoch schedule and keep the exponential-moving-average weights.
`--subsample 0.01` runs a short sanity check.

```bash
python -m proteus diagnose configs/experiments/tds.yaml --fold 1
python -m proteus compare A.yaml B.yaml --baseline A.yaml --out comparison.tsv
```

`diagnose` writes `<output_dir>/CV-fold_<k>/diagnostics.json` for a trained fold
(GPU when available):

- `input_permutation`: the fold's held-out tumor CRPS, MAE and GVW-r with each
  input group (signals, sequence, cfDNA scalars, reference scalars) exchanged
  between genes of the same sample. The loss of accuracy is what the model draws
  from that group; unlike an attribution it is measured in the units of the
  scores.
- `latent_probe`: a linear probe, fitted on some samples and scored on others,
  reads cohort (balanced accuracy against chance) and tumor fraction (correlation
  of per-sample means) from single-gene tumor and background latents, over up to
  12 samples per cohort of the whole split. A tumor latent that describes the
  gene and not the sample gives chance accuracy and a correlation at or below zero.

`compare` tabulates, per experiment and finished fold, the equal mean over held-out
target sources of GVW-CRPS, CRPS, GVW-r and MAE, their differences from the
baseline on the same fold, and the diagnostics.

On SLURM ([scripts/slurm/submit.sh](scripts/slurm/submit.sh)). No launcher
carries site defaults: export `ACCOUNT`, a GPU `PARTITION` and, for
`train_final.sh` and `predict_final.sh`, `GRES` (the `sbatch --gpus` request of one
job, e.g. `a40:1`); `PROTEUS_PYTHON` defaults to the `python` on `PATH`:

```bash
scripts/slurm/submit.sh train configs/experiments/tds.yaml          # one job per fold
scripts/slurm/submit.sh train-full configs/experiments/tds.yaml
scripts/slurm/submit.sh diagnose configs/experiments/tds.yaml 1 2   # one job per trained fold
scripts/slurm/submit.sh predict manuscript_model results_holdout/BioDVN PHS CRPC-WCDT   # one job per dataset
```

The finalized models are launched with
[scripts/slurm/train_final.sh](scripts/slurm/train_final.sh), which requests the
memory their preloaded training sets need and excludes the nodes listed in
`logs/slurm_bad_nodes.txt`:

```bash
ACCOUNT=<account> PARTITION=<partition> GRES=<gres> ./scripts/slurm/train_final.sh all ablations
```

Its targets are `tds-cv` (5-fold CV of `tds.yaml`, one job per fold), `tds-full`,
`production-cv` (leave-one-cohort-out CV of
[configs/experiments/production.yaml](configs/experiments/production.yaml), one job
per held-out patient cohort, each keeping `CV-fold_<k>/final_model.pt`, the weights
of a model that never saw that cohort) and `production-full` (every labelled
cohort); `all` submits those four. `<ablation>-cv` and `<ablation>-full` run each
ablation the same way, for `tds-no-seq`, `tds-only-seq`, `tds-scalars-only`,
`tds-signals-only`, `tds-signals-tss` and `tds-point`; `ablations` submits all
twelve. Per-fold jobs do not write the pooled `cv_metrics_summary` files;
`proteus train` without `--fold` does.

The manuscript's predictions are launched with
[scripts/slurm/predict_final.sh](scripts/slurm/predict_final.sh): one single-GPU job
per released TDS model (`tds` and the six ablations; `all` submits the seven),
each predicting every dataset except PHT into `results_holdout/<directory>/<dataset>/`.
It refuses to submit a model that is not released in `trained_models/`;
`DATASETS="PHS CRPC-WCDT"` restricts the datasets.

## Hyperparameter search

Search spaces are written in place of fixed values,
e.g. `max_lr: {suggest: {type: float, low: 5.0e-5, high: 6.0e-4, log: true}}`, and the
experiment gains a `tuning` section (`n_trials`, `n_startup_trials` random
configurations before the multivariate TPE sampler models the study, and `objectives: [gvw_crps]`, `[skill]`, `[skill, gvw_r]` or
`[deviation_r2, gvw_r]`).

Trials are coordinated cross-validations
([scripts/slurm/tune_pool.py](scripts/slurm/tune_pool.py)):

- An asynchronous driver keeps up to `--max-jobs` single-GPU fold jobs queued or
  running, filling GPU classes in the preference order of `--gpus`, a
  comma-separated list of `PARTITION/GRES/COUNT` (the partition, the
  `sbatch --gpus` request of one job and the cap on concurrent jobs, e.g.
  `fast/l40s:1/2,large/rtx2080ti:1/8`); a job pending longer than `--max-pending-minutes` while another
  class has room moves there, and its class is retried after a cool-down. It asks
  the study for a new configuration (`proteus tune ask`) only when no fold of a
  pending trial is waiting. Each fold trains on the fixed
  schedule (`proteus tune fold`) and writes its validation skill objective every
  validation round to `intermediate_values.json`; a running trial is pruned when,
  averaged over its folds, more than `--prune-quantile` of all trials scored better at
  the same fold and epoch. A finished trial is told (`proteus tune tell`) with the
  configured objectives from its **pooled out-of-fold predictions** (each
  fold's rows keep that fold's climatology reference; pooled per-source
  deviation R², GVW-r and GVW-rho use every held-out sample of a source, and
  the GVW metrics use the source's non-PHT label variance). Infrastructure failures (CUDA initialisation, node or
  boot failure, preemption, a job cancelled outside the driver, or a running job
  whose log has been silent for `--stall-minutes`, default 60) requeue the fold,
  and failing nodes are appended to the shared `logs/slurm_bad_nodes.txt`, which
  every driver re-reads and avoids; other failures fail the trial, and failed
  trials do not consume the trial budget. Stop with Ctrl-C and rerun the same
  command to resume. Run the driver inside tmux/screen on a login node with
  the Proteus environment active:

  ```bash
  export ACCOUNT=<account> GPUS=<partition>/<gres>/<count>[,...]
  scripts/slurm/tune_smoke.sh          # ~1 h end-to-end check
  ./scripts/slurm/tune_tds.sh          # TDS v14 sweep, up to 10 concurrent GPUs
  ./scripts/slurm/tune_production.sh   # production v12 sweep, up to 10 concurrent GPUs
  ```

Studies are stored in `<output_dir>/optuna.db` unless `--storage` is given. Each
tell (and `proteus tune report EXPERIMENT`) refreshes `<output_dir>/study_best.json`
and `<output_dir>/report/`: `trials.tsv` and figures of the optimisation history,
PED-ANOVA parameter importance, parameter slices, per-fold objectives with the
cross-fold rank agreement of trials, pooled per-source CRPS skill, GVW-r,
GVW-rho, unweighted median per-gene Pearson/Spearman, GVW-CRPS, and the
intermediate validation curves, plus the within-gene deviation statistics of the pooled
predictions: deviation R² (1 − Σ(dp − dy)² / Σdy² over departures from each
gene's mean; negative means predicted departures add error) and the SD ratio of
predicted to true within-gene spread. Every fold also writes
`plots/training_curves.png` (loss terms, schedule, train vs validation CRPS, and
per-source CRPS skill with the objective, model vs climatology CRPS, GVW-r and
GVW-CRPS on that fold's held-out samples, whose counts are shown because a fold
can hold only a few samples of a source), truth-vs-prediction scatters, and
`{tumor,background}_conditional_means.png`: E[truth | prediction]
against the prediction, which lies on the diagonal when the predicted mean is unbiased at every level,
beside E[prediction | truth], which any forecast with R² < 1 flattens (regression
to the mean; the compression a truth-vs-mean scatter shows is judged here).

## Zarr store schema

```
<sample>.zarr/
├── gene_names           (n_genes,)          string
├── attrs: sample_name, n_genes, tfx, signal_channels, nucleotide_channels,
│          tss_features, gb_features, reference_scalars
└── flat/
    ├── TSS_signals      (n_genes, 2000, 9)  float32   (8 encoded Triton tracks + fl_unavailable)
    ├── TSS_nucleotides  (n_genes, 2000, 4)  uint8
    ├── TSS_features     (n_genes, 12)       float32
    ├── GB_features      (n_genes, 12)       float32
    ├── ref_scalars      (n_genes, 3)        float32
    ├── TFX_label        (n_genes,)          float32   (NaN when unknown)
    ├── tumor_exp        (n_genes,)          float32   (NaN when unlabelled)
    ├── background_exp   (n_genes,)          float32   (NaN when unlabelled)
    └── gene_weight      (n_genes,)          float32
```

Blosc zstd compression; chunks along genes (256 for profiles, 1024 otherwise). The
feature-name attributes record the channel and feature order; readers refuse stores
whose recorded order differs from the code, and `compile` regenerates them.

`TSS_signals` holds Triton's per-position tracks (window mode) encoded by
`SIGNAL_ENCODING` in `proteus/data/store.py`:

| Tracks | Undefined-value fill | Stored bounds |
|---|---:|---|
| Total, short- and long-fragment depth | 1 | [0, 10] |
| 5′ and 3′ fragment-end densities | 1 | [0, 65504] |
| Phased-nucleosome signal | 1 | [−10, 10] |
| Gini–Simpson difference from flank median | 0 | [−10, 10] |
| PN peaks (+1 peak, −1 trough) | 0 | [−1, 1] |

Depth, endpoints and PN retain their flank-relative scales (1 = flank level).
Sparse end densities can legitimately exceed 10 at low depth; their upper bound
is only the float16 representability ceiling used during training preloading, not
an outlier cutoff. Gini is a difference, not a z-score. The final `fl_unavailable`
channel marks undefined Gini values before filling; missing peak calls do not set
it. Compile verifies this contract for every store it writes (`proteus verify`
re-checks it), so training and inference read stores without value checks.
Feature tables with legacy central/window entropy columns are rejected: regenerate
both TSS and gene-body outputs with the updated Triton rather than mixing versions.

## Repository layout

```
proteus/
├── cli.py            # python -m proteus compile | verify | predict | splits | train | train-full | diagnose | compare | tune
├── paths.py          # location resolution
├── inference.py      # load weights, predict
├── data/             # compile.py, store.py, splits.py, loaders.py
├── model/            # biodvn.py, mdn.py (mixture head, CRPS), losses.py
└── training/         # experiment.py, trainer.py, evaluation.py, workflows.py, diagnostics.py, tuning.py, tuning_report.py
configs/              # datasets/, experiments/ (models, ablations, the final sweeps), paths.yaml.example
examples/             # minimal_inference/: one cut-down sample with its expected predictions
scripts/              # make_minimal_example.py; slurm/: submit.sh, train_final.sh, predict_final.sh, tune_pool.py, tune_tds.sh, tune_production.sh, tune_smoke.sh
trained_models/       # released weights (<name>.pt) with their architecture (<name>.json)
data/ labels/ reference/   # split TSVs, expression/TFX labels, gene reference and annotations
analysis/ interpretation/  # manuscript analyses and model interpretation (analysis/README.md)
tests/                # unit tests: python -m pytest tests -q
```

## Manuscript

The models, benchmarks and figures of the accompanying manuscript are documented
in [analysis/README.md](analysis/README.md): cohorts and held-out routing, the
tuning history, comparator methods, every statistic and each analysis command.
In brief:

- The manuscript uses `manuscript_model` everywhere. It is trained on the TDS
  set alone ([configs/experiments/tds.yaml](configs/experiments/tds.yaml),
  [data/TDS_sample-splits.tsv](data/TDS_sample-splits.tsv)) with the
  optimisation settings of trial 10 of
  [configs/experiments/TDS_tuning/tds-v14_sweep.yaml](configs/experiments/TDS_tuning/tds-v14_sweep.yaml)
  and dropout 0.25, which predicted an unseen patient lineage better than the
  sweep's 0.1 when each TDS lineage was held out whole.
  TDS patients and xenografts are evaluated on the predictions of the
  cross-validation fold that held them out; every other cohort is predicted by
  the frozen full-training weights.
- `production_model`
  ([configs/experiments/production.yaml](configs/experiments/production.yaml))
  uses trial 6 of
  [configs/experiments/Production_tuning/production-v12_sweep.yaml](configs/experiments/Production_tuning/production-v12_sweep.yaml),
  chosen on pooled leave-one-cohort-out predictions, and is trained on every
  labelled cohort. The released weights play no part in the manuscript's
  evaluations, because they have seen their patients. Its leave-one-cohort-out
  fold models, each of which never saw the cohort it predicts, enter one
  analysis: the comparison with the TDS model on the same patients
  (`Validation_Patient/LeaveCohortOut`).
- The two models share one architecture (latent 64, dropout 0.25) and differ only
  in their training set and learning rate.
- Each released model is the full-training run of its experiment
  (`results_training/proteus_<name>-model/full_train/`).

To reproduce the manuscript from Triton outputs, compile every configured cohort
into a fresh Zarr directory, train (or use the released weights), predict and
analyse. From the repository root:

```bash
export PROTEUS_ZARR_DIR=/scratch/proteus_zarr   # a fresh destination; keep it for training and prediction
(
  set -e
  python -m unittest discover -s tests -p test_data_compilation.py
  for config in configs/datasets/*.yaml; do   # PHA (807 libraries) is by far the largest
    python -m proteus compile "$config" --overwrite --workers 4
    python -m proteus verify "$config"
  done
)
export ACCOUNT=<account> PARTITION=<partition> GRES=<gres>   # SLURM settings of your cluster
./scripts/slurm/train_final.sh all ablations   # optional: retrain; the released weights are in trained_models/
./scripts/slurm/predict_final.sh all            # one GPU job per released TDS model; every dataset except PHT
```

which runs, for each model and dataset,
`python -m proteus predict --model <model> --dataset <dataset> --out results_holdout/<directory>/<dataset>`
(`manuscript_model` → `BioDVN`, `_no-seq` → `BioDVN_NoSeq`, `_only-seq` → `BioDVN_OnlySeq`,
`_scalars-only` → `BioDVN_ScalarsOnly`, `_signals-only` → `BioDVN_SignalsOnly`,
`_signals-tss` → `BioDVN_SignalsTSS`, `_point` → `BioDVN_Point`),

and analysed, after `pip install -e .[analysis]`, with one command for every
figure panel and supplementary table and a second for model interpretation:

```bash
python -m analysis.knn_baseline --datasets CRPC-WCDT BLCA-RA PHS PHA  # CPU; the cfDNA nearest-neighbour comparator
python analysis/run_full_analysis.py --group all          # CPU; writes analysis/results/<group>/
python interpretation/interpretation.py --preset tds-full # GPU
```

`--group <name>` runs one group. An input that does not exist yet is reported
loudly and only the outputs that need it are skipped; rerunning the command
later completes them.

Approximate runtimes: prediction takes under a minute per sample on a GPU; one CV
fold, full training, or one tuning trial-fold takes about 2–6 hours on an L40S.

## Contact

Questions, feedback, or collaboration inquiries:

**Robert D. Patton** — <rpatton@fredhutch.org>

## Acknowledgments

Proteus is developed and maintained by Robert D. Patton in the
[Gavin Ha Lab](https://gavinhalab.org), Fred Hutchinson Cancer Center.

## License

Modified MIT License — see [LICENSE](LICENSE).
