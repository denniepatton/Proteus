# Training, fine-tuning and hyperparameter search

The experiment schema, the cross-validation and full-training commands, the
SLURM launchers and the Optuna search. The model itself is described in
[model.md](model.md).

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
([data/TDS_sample-splits.tsv](../data/TDS_sample-splits.tsv)) whose samples are
compiled under the Zarr directory, and an experiment YAML
([configs/experiments/tds.yaml](../configs/experiments/tds.yaml)) with four sections:
`data` (splits, the healthy-donor RNA-seq table that weights background metrics,
seed, steps per epoch, and source groups, each with `target: true | false`), `model`
(architecture, including `channel_mode` and `head: mixture | point` (see [model.md](model.md)), the first-layer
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

On SLURM ([scripts/slurm/submit.sh](../scripts/slurm/submit.sh)). No launcher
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
[scripts/slurm/train_final.sh](../scripts/slurm/train_final.sh), which requests the
memory their preloaded training sets need and excludes the nodes listed in
`logs/slurm_bad_nodes.txt`:

```bash
ACCOUNT=<account> PARTITION=<partition> GRES=<gres> ./scripts/slurm/train_final.sh all ablations
```

Its targets are `tds-cv` (5-fold CV of `tds.yaml`, one job per fold), `tds-full`,
`production-cv` (leave-one-cohort-out CV of
[configs/experiments/production.yaml](../configs/experiments/production.yaml), one job
per held-out patient cohort, each keeping `CV-fold_<k>/final_model.pt`, the weights
of a model that never saw that cohort) and `production-full` (every labelled
cohort); `all` submits those four. `<ablation>-cv` and `<ablation>-full` run each
ablation the same way, for `tds-no-seq`, `tds-only-seq`, `tds-scalars-only`,
`tds-signals-only`, `tds-signals-tss` and `tds-point`; `ablations` submits all
twelve. Per-fold jobs do not write the pooled `cv_metrics_summary` files;
`proteus train` without `--fold` does.

The manuscript's predictions are launched with
[scripts/slurm/predict_final.sh](../scripts/slurm/predict_final.sh): one single-GPU job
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
([scripts/slurm/tune_pool.py](../scripts/slurm/tune_pool.py)):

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
docs/                 # technical documentation: inputs and stores, model, training
scripts/              # make_minimal_example.py; slurm/: submit.sh, train_final.sh, predict_final.sh, tune_pool.py, tune_tds.sh, tune_production.sh, tune_smoke.sh
trained_models/       # released weights (<name>.pt) with their architecture (<name>.json)
data/ labels/ reference/   # split TSVs, expression/TFX labels, gene reference and annotations
analysis/ interpretation/  # manuscript analyses and model interpretation (analysis/README.md)
tests/                # unit tests: python -m pytest tests -q
```
