# XGBoost comparator

A gradient-boosted-tree baseline for the Proteus TDS model, used only for the
manuscript comparison. It reads the same compiled Zarr stores, the same split
([data/TDS_sample-splits.tsv](../../data/TDS_sample-splits.tsv)) and the same
source definitions ([configs/experiments/tds.yaml](../../configs/experiments/tds.yaml))
as Proteus, through Proteus's own loaders. Only finite tumor labels enter
the fit. `model_config.json` records the number of samples contributing
rows: 90 independent tumor-labelled units plus 80 PHT mixtures. The 10
HD-L donors supply background labels only.

Two models are trained. They differ only in their inputs.

| Model | `--features` | Inputs | Features |
|---|---|---|---|
| XGBoost | `scalars` | Region-level scalars | 27 |
| XGBoost-Full | `full` | Scalars plus summarised signal profiles and sequence | 611 |

## Run order

From the repository root, in the `proteus` environment, on a GPU:

```bash
python -m analysis.XGBoost.tune    --features scalars --hours 24
python -m analysis.XGBoost.train   --features scalars
python -m analysis.XGBoost.predict --features scalars --datasets PHS CRPC-WCDT BLCA-RA PHA
```

and the same three with `--features full` (`--hours 48`). Rerunning `tune`
resumes its study; `./analysis/XGBoost/tune_parallel.sh full` (with `ACCOUNT`, `PARTITION` and `GRES` set) runs the same
search as parallel single-GPU SLURM workers sharing one study. The full model keeps one fold on the GPU at a time (about
1.7 GB each, plus tree histograms), rebuilding fold matrices every trial;
`--cached-folds` raises that on a larger card.

Outputs:

- `results_training/tuning_runs/xgboost_<features>/`: `optuna.db` (the study),
  `CV-fold_<k>/validation-fold_<k>_predictions_tumor.tsv` (out-of-fold
  predictions), `cv_summary.json`, `model.ubj`, `model_config.json`.
- `results_holdout/XGBoost_scalars/<dataset>/predictions_tumor.tsv` and
  `results_holdout/XGBoost_full/<dataset>/predictions_tumor.tsv`.

## Methods

### Data and rows

One training row is one (gene, sample) pair with a finite tumor expression
label, log2(CPM + 1). Samples, the five cross-validation folds and the four
sources (CRPC-RA, SCLC, prostate synthetic, SCLC synthetic) are those of the
Proteus TDS experiment. Synthetic `PHT` mixtures belong to the source of
their parent PDX. Feature values are taken from the stores as compiled, with
no further scaling.

### Inputs

**Scalars (27).** The 12 TSS-window features, the 12 gene-body features and
the 3 reference scalars (`NumExons`, `transcript_length`, `mRNA_size`) that
Proteus receives as scalar inputs.

**Full (611).** The 27 scalars plus a fixed-length summary of Proteus's
remaining inputs, the 2,000-bp TSS-window profiles:

- *Signal profiles (360).* Each of the 9 signal channels (8 Triton tracks and
  the fragment-length-unavailable mask) averaged in 40 consecutive 50-bp bins.
- *Sequence composition (160).* The fraction of A, C, G and T in each 50-bp bin.
- *Sequence 3-mers (64).* The frequency of each 3-mer among the window's
  3-mers that contain no unknown base, in gene orientation.

Tree ensembles split on one feature at a time and cannot use 26,000 per-base
values per row, so this model sees the same information sources as Proteus
at reduced resolution, not the identical tensors. The 50-bp bin is below the
nucleosome repeat length, so positioning and phasing remain visible.

### Model and loss

One XGBoost regressor (`tree_method: hist`, 256 histogram bins, GPU) with
squared-error loss, so a prediction is a conditional mean, comparable with
Proteus's reported mixture mean. XGBoost gives point predictions only: no
predictive distribution or interval.

### Row weights

Proteus sets its emphasis on genes and sources in its batch sampler. The
comparator receives the same expected emphasis as row weights: a row's weight
is the frequency with which the Proteus sampler would draw it.

- A gene is drawn with probability u / G + (1 - u) · V_g / Σ V, where V_g is
  the training-fold tumor variance pooled with equal weight per source and u
  is the uniform gene fraction.
- The gene's rows go to source s with probability proportional to n_s^α,
  where n_s counts independent label units (patients, or PDX origins, a PDX
  and its mixtures sharing one unit) and α is the source temperature.
- Within a source every label unit is equally likely, as is each sample of a
  unit.

Weights are computed from the training rows of each fold and scaled to mean 1.
u ∈ {0.5, 0.75, 1.0} and α ∈ {0.5, 1.0} are tuned with the booster.

### Hyperparameter search

Optuna TPE, minimising the objective Proteus's sweeps minimise, over pooled
out-of-fold predictions of the five folds:

- per target source (CRPC-RA, SCLC), ratio_s = Σ |prediction - truth| /
  Σ CRPS_climatology over all held-out rows. The absolute error is the CRPS
  of a point forecast. The gene-climatology reference is the empirical
  distribution of the gene's training-fold labels in the same source;
- objective = 0.1 · log Σ_s exp(ratio_s / 0.1), a soft maximum over the two
  target sources.

Synthetic sources are trained on but do not enter the objective. Within-cohort
GVW-r per target source is recorded for every trial as a diagnostic.

| Hyperparameter | Range |
|---|---|
| `max_depth` | 4–14 |
| `learning_rate` | 0.02–0.3 (log) |
| `min_child_weight` | 1–300 (log) |
| `subsample` | 0.5–1.0 |
| `colsample_bytree` | 0.3–1.0 |
| `reg_lambda` | 0.01–100 (log) |
| `reg_alpha` | 0.001–10 (log) |
| `gamma` | 0.001–5 (log) |
| uniform gene fraction u | 0.5, 0.75, 1.0 |
| source temperature α | 0.5, 1.0 |

Within a trial each fold trains for up to 6,000 rounds with early stopping
(patience 50) on the mean absolute error of the held-out target-source rows,
which makes the number of boosting rounds a tuned hyperparameter. A trial is
pruned after any fold if its running objective is worse than the median of
earlier trials at that fold (after 10 complete trials). Seed 23.

### Final models

The selected trial is the one with the lowest objective. Its number of rounds
is fixed to the median of its five per-fold early-stopping rounds. With those
hyperparameters and that fixed round count:

- **Cross-validation:** one model per fold, trained on the other four folds
  without early stopping, predicts the held-out fold. No held-out row
  influences these models, as in Proteus's fixed-schedule CV.
- **All-sample model:** one model trained on every TDS sample, used for the
  held-out cohorts.

### To report after the run

From `results_training/tuning_runs/xgboost_<features>/cv_summary.json` and the study:

- number of completed and pruned trials, and wall-clock budget;
- selected trial, its hyperparameters and its fixed round count;
- pooled out-of-fold skill objective, per-source CRPS skill and GVW-r.
