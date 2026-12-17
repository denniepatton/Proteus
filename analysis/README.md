# Proteus manuscript: models, analyses and reproduction

This document describes how the manuscript's models were tuned and trained, which
predictions evaluate which cohort, what every statistic means, and which output
answers each reviewer request (`ReviewerResponse_v2.docx`). The main
[README](../README.md) covers using and retraining the tool.

Contents: [Models](#models) · [Cohorts and routing](#cohorts-and-routing) ·
[Model inputs](#model-inputs) · [Comparators](#comparators-and-controls) ·
[Statistics](#statistics) · [Code map](#code-map) · [Output layout](#output-layout) ·
[Running the analyses](#running-the-analyses) ·
[Reviewer-response index](#reviewer-response-index) ·
[Differences from the submitted analysis](#differences-from-the-submitted-analysis) ·
[Inputs still to be supplied](#inputs-still-to-be-supplied) ·
[Release checklist](#release-checklist)

## Models

Two models exist. Every evaluation in the paper uses the first. The production
model enters one analysis, `Validation_Patient/LeaveCohortOut`, through its
leave-one-cohort-out fold models, each of which never saw the cohort it predicts.

| | Manuscript (TDS) model | Production model |
|---|---|---|
| Released as | `trained_models/manuscript_model` | `trained_models/production_model` |
| Experiment | `configs/experiments/tds.yaml` | `configs/experiments/production.yaml` |
| Training samples | CRPC-RA (34 patients), SCLC (16), PC-PDX (20 lines), SCLC-PDX (20 lines), PHT (80 xenograft–healthy mixtures), HD-L (10 healthy donors; background labels only) | every labelled cohort |
| Split | `data/TDS_sample-splits.tsv`, 5 folds | `data/Production_sample-splits.tsv`, leave-one-cohort-out |
| Tuning study | `TDS_tuning/tds-v14_sweep.yaml`, trial 10 | `Production_tuning/production-v12_sweep.yaml`, trial 6 |
| Epochs / dropout / uniform gene fraction / peak LR | 60 / 0.25 / 0.5 / 5.78e-4 | 60 / 0.25 / 0.5 / 3.71e-4 |
| Role | every evaluation in the paper | deployment; the released weights have seen the paper's patients |

Shared architecture and loss settings: 4 reduction blocks, sequence kernel 9 bp,
signal kernel 3 bp, 64 initial reduction channels, encoder width 256, latent
size 64, mixture head 64 → 16, `beta_background` 2, `beta_kl` 0.025, weight
decay 0.01, source temperature 0.5. The model has no tumor-fraction head: the
objective is the two CRPS terms and the KL of the two latents. The exact
values of the released checkpoint are in `trained_models/manuscript_model.json`
and are exported by the `Audit` group.

**Tuning.** Hyperparameters were searched with Optuna (multivariate TPE) under
coordinated cross-validation: every trial trains all folds on a fixed epoch
schedule and is scored on its pooled out-of-fold predictions. The objective of
the final sweeps is the equal mean, over the target sources (patient tumors:
CRPC-RA and SCLC for TDS), of the gene-variance-weighted CRPS; among the trials
within 0.004 of the lowest (the seed-to-seed range), the one with the highest
balanced GVW-r is taken. Xenograft, mixture and healthy-donor sources are
trained on and reported but do not enter the objective. Dropout was then set to
0.25 in both models: with each TDS patient lineage held out whole it predicted
the unseen lineage better than the sweep's 0.1 (GVW-CRPS 1.132 against 1.142).
Earlier sweeps used a CRPS-skill objective
against a gene climatology and, for some, a second GVW-r objective. Full
definitions are in [docs/training.md](../docs/training.md).

**Training.** `scripts/slurm/train_final.sh` ran 5-fold cross-validation and
full training of the TDS model and of its six ablations (`tds-no-seq`,
`tds-only-seq`, `tds-scalars-only`, `tds-signals-only`, `tds-signals-tss`,
`tds-point`), and leave-one-cohort-out cross-validation and full training of
the production model: 48 runs, all on the fixed schedule with
exponential-moving-average weights. Fold models never see their held-out fold;
no checkpoint is selected on held-out data. `scripts/slurm/predict_final.sh`
then writes the predictions of every released TDS model for every dataset
except PHT.

## Cohorts and routing

`analysis/cohorts.py` is the single definition of which predictions evaluate a
sample, which biological unit it belongs to and which condition it represents.
The `Audit` group writes these tables and fails if any independence check fails.

| Population | n | Predictions | Resampled unit |
|---|---|---|---|
| CRPC-RA, development | 34 patients | TDS cross-validation, held-out fold | patient |
| CRPC-RA, reserved | 8 patients with cfDNA and RNA (14 overlap patients reserved) | frozen full TDS model | patient |
| SCLC | 16 patients | TDS cross-validation, held-out fold | patient |
| PC-PDX, SCLC-PDX | 20 + 20 lines | TDS cross-validation, held-out fold | xenograft line |
| PHS | 120 mixtures of 10 held-out lines × 10 held-out donors; 5× and 10×; TFx 1–50% | frozen | xenograft line |
| CRPC-WCDT, BLCA-RA | 13, 8 patients | frozen | patient |
| PHA | 744 patient–healthy admixtures of those 21 patients | frozen | patient |
| CUP | 20 predicted; 8 with matched tumor RNA | frozen | patient |
| CRPC-UW, CRPC-Pluvicto | 47 samples; 120 cycle 1 samples | frozen | patient |
| TDS training set (interpretation) | — | frozen | descriptive only |

- **Reserved patients.** Every patient who appears in both CRPC-RA and
  CRPC-Pluvicto (`reference/CRPC-RA-Pluvicto_key.tsv`, 14 patients) is absent
  from the TDS split, so their end-stage and cycle 1 samples are both external
  to the model. Eight of them have both an end-stage and a cycle 1 prediction
  and are the pairs of every paired analysis; none is excluded for tumor
  fraction. 23-006, 23-015 and 24-019 have no end-stage prediction.
- **Units.** A xenograft line and its PHT mixtures share a fold and count as one
  unit. A patient's admixtures and repeat visits are never extra patients.
- **Three patient conditions**, never merged: *original* (sequenced depth,
  native tumor fraction), *native downsampled* (depth-only subsampling to 30×,
  10×, 5×), and *PHA* (dilution with healthy-donor cfDNA to 3%, 5% or 10% at
  30×, 10× or 5×). PHS is the xenograft benchmark; PHT is training data.
  The downsampled libraries are part of the PHA dataset: every method keeps
  them in its PHA predictions as `<parent>_native_<depth>x` (63 samples beside
  the 744 admixtures), and the analysis tells the two protocols apart by
  sample name. Only APEX stores them in a separate matrix
  (`APEX/grouped/natives/`), which is read together with `admixtures/`.
  `DepthTFx` scores the admixtures only, where depth and tumor fraction are
  both set by construction; the downsampled libraries enter `PanelSize`.
- **PHA grid.** 21 patients × 4 donors × 3 tumor fractions × 3 depths = 756
  cells; 744 exist. The 12 absent cells are BLCA-RA 19-022 at 10%, whose own
  tumor fraction (8.2%) is below that target. Comparisons across cells are
  therefore also reported on the parents present in every cell of their cohort.
  Target depth and tumor fraction come from the sample name; achieved depth,
  the calculated and ichorCNA tumor fractions and the parental tumor fraction
  come from `reference/PHA_admixture_metrics.tsv`.
- **Shared donors.** The four PHA healthy donors are reused for all 21 patients
  and are four of the ten PHS donors; none is a training donor. Each donor's
  admixtures form one replicate set, scored across patients; replicate sets are
  averaged and listed individually in the tables.
- **Eligibility is per population** (`cohorts.ELIGIBILITY`): tumor fraction ≥ 5%
  for original and downsampled patient samples (no CRPC-WCDT or BLCA-RA patient
  is below it), and no exclusion for PHA and PHS, whose target defines the arm,
  for CUP, or for CRPC-Pluvicto: every cycle 1 sample (n = 120) enters every
  label-free analysis and every overlap patient with both predictions enters
  the paired analyses. In the treated-versus-untreated tumor RNA comparison
  the treated group is every overlap patient with a column in the CRPC-RA
  RNA-seq matrix, whatever the key's RNA flag or the tumor fraction of the
  end-stage library, and the untreated group is the rest of the
  tumor-fraction-filtered cohort; disagreements between the key's flag and
  the matrix are printed. `--minimum_tfx` (default 0.05) therefore acts on the
  original-depth patient cohorts only; at the default it removes 4 CRPC-UW
  samples and nothing else.

- **CUP gene coverage.** The CUP predictions hold about 700 fewer genes than
  those of the other cohorts (17,959 against 18,668 for CRPC-WCDT), most of
  them on chromosomes 6, 17 and 19. In the cross-cohort single-gene panels
  such a gene keeps its other cohorts and is missing for CUP alone; program
  scores are ranked over the genes every cohort has (see Program scores).
- **Production leave-one-cohort-out folds.** `data/Production_sample-splits.tsv`
  holds each patient cohort out in one fold (CRPC-RA 1, CRPC-WCDT 2, SCLC 3,
  BLCA-RA 4, CUP 5). The fold's validation predictions
  (`results_training/proteus_production-model/CV-fold_<k>/`) are read by
  `LeaveCohortOut` and by nothing else.

Derived reference tables: `reference/WGS_depth.tsv` and
`reference/specimen_metadata.tsv` (blood component of every CRPC-RA and
BLCA-RA patient, and the interval from death to tissue acquisition for
BLCA-RA) are exported from `data/CohortSummaries.xlsx` (the source of
Supplementary Table 1) and must be regenerated if that workbook changes;
`reference/PHA_admixture_metrics.tsv` is the admixture pipeline's metrics
table; `reference/12859_2018_2353_MOESM1_ESM_genes.tsv` is Additional file 1
of Kluin et al. 2018 (XenofilteR), the reads of three mouse strains that map
to each human gene.

## Model inputs

Exported by `Audit` as `feature_schema.tsv` (source values for the model
schematics):

- **Promoter spatial tracks**, 2,000 bp × 9, gene-oriented: 8 measured Triton
  tracks (depth, 5′ and 3′ fragment-end density, phased-nucleosome signal,
  short- and long-fragment depth, Gini–Simpson difference from the flanks,
  nucleosome peak calls) and one **mask** channel marking positions where
  fragment-length statistics are undefined. The mask is not a biological
  signal and is excluded from attribution summaries by channel.
- **Promoter sequence**, 2,000 bp × 4 one-hot, gene-oriented.
- **Regional scalars**, 12 for the TSS ±1 kb window and the same 12 for the
  gene body: fragment-length mean, s.d., skew, kurtosis, subnucleosomal ratio,
  entropy and Gini–Simpson; nucleosome compaction score, mean spacing and mean
  amplitude; mean region depth; relative region depth.
- **Reference scalars**, 3, from `reference/MANE.GRCh38.v1.3.UniversalReference.tsv`:
  `NumExons` (exon count), `transcript_length` (the genomic span of the MANE
  Select transcript, `chr_end − chr_start`; not a spliced length) and
  `mRNA_size` (exonic bp as listed; larger than the MANE spliced length, so
  consistent with exons pooled over annotated transcripts). Neither is coding
  length, which is not in the repository. The gene-architecture analysis
  names them genomic span and exonic length, and derives mean exon size
  (`mRNA_size / NumExons`) and the exonic fraction of the span
  (`mRNA_size / transcript_length`) from them.

Background supervision is PBMC RNA-seq of the HD-L healthy donors.

## Comparators and controls

Registered once in `analysis/comparators.py` (`Audit/method_registry.tsv`) under
the names used in every panel. Two views of the registry are listed in
`analysis/pipeline_config.py`: `COMPLETE` holds every method and variant, and
`SUBSET` is the shortlist shown where a panel has room for five: `Proteus`,
`XGBoost`, `APEX`, `EPIC_GEP` and `TrainingMean`. The order of those lists
(Proteus and its ablations, the XGBoost models, APEX, the EPIC-Seq scores,
nearest neighbours, the training mean) is the order in which every benchmark
draws and tabulates models. `Proteus_OnlySeq` and `TrainingMean` predict one
value per gene in every sample, so they are left out of the per-gene
correlation distributions (`SAMPLE_INVARIANT_MODELS`). Adding a method means one
registry entry and its name in those views.

| Model | Inputs | Output scale | Datasets |
|---|---|---|---|
| `Proteus` | spatial tracks, sequence, regional and reference scalars | log2(CPM+1) | all |
| `Proteus_NoSeq` / `Proteus_OnlySeq` | as named (the sequence-only model receives no scalar) | log2(CPM+1) | all |
| `Proteus_ScalarsOnly` / `Proteus_SignalsOnly` / `Proteus_SignalsTSS` | regional and reference scalars alone; spatial tracks with the reference scalars; spatial tracks with the TSS and reference scalars | log2(CPM+1) | all |
| `Proteus_Point` | the full inputs with a deterministic point head (one location, fixed narrow spread); scored as a point estimate only | log2(CPM+1) | all |
| `XGBoost` | the 27 scalars (`results_holdout/XGBoost_scalars`) | log2(CPM+1) | CRPC-WCDT, BLCA-RA, PHS, PHA |
| `XGBoost_Full` | 611 features: scalars, 50-bp binned tracks, per-bin base composition, 3-mer frequencies | log2(CPM+1) | same |
| `kNN_cfDNA` | 24 regional scalars per gene | log2(CPM+1) | same |
| `EPIC_GEP`, `EPIC_NDR`, `EPIC_PFE` | EPIC-Seq WGS mode: `inferredGEP`, NDR depth (sign reversed), raw PFE; mean over a gene's TSS records | method-specific | same |
| `APEX` | method-internal (k4/k36) | method-specific | PHS (`APEX/grouped/s3/`), PHA admixtures and native downsampled libraries (`admixtures/`, `natives/`), CRPC-WCDT and BLCA-RA at original depth (`raw/`) |
| `TrainingMean` | none: per-gene mean RNA of the TDS training units | log2(CPM+1) | all |

- **XGBoost** is retrained on the TDS split with Proteus's row emphasis and
  tuned on Proteus's objective; see [XGBoost/README.md](XGBoost/README.md). The
  full model pools the spatial inputs, so it compares feature resolution; it
  does not isolate the probabilistic head.
- **cfDNA nearest neighbours** (`analysis/knn_baseline.py`) is deployable: for a
  query sample it averages the tumor RNA of the 3 nearest biological units of
  the TDS training bank, by root-mean-squared difference of regional scalars
  standardised on the bank. The bank is the training samples with tumor RNA:
  the HD-L healthy donors, trained on for the background only, have no
  profile to vote with and are left out. A (gene, feature) column is used when finite in all
  bank samples and not constant; features missing in the query are left out and
  the distance is averaged over the rest. A line and its mixtures vote once
  (closest member); the query and its parent can never be neighbours.
  Neighbours, distances and the feature set are written beside the predictions.
  The RNA-space neighbour drawn by the `Examples` group uses the query's own
  RNA and remains an oracle illustration.
- **Baseline.** `TrainingMean` is the per-gene mean tumor RNA over the 90
  independent TDS training units that carry their own tumor RNA (CRPC-RA,
  SCLC, PC-PDX, SCLC-PDX; `cohorts.training_units`). Mixtures repeat their
  parent's RNA and the HD-L healthy donors have no tumor RNA, so neither
  enters. It is the baseline of every benchmark. Being constant across
  samples it has ρGVW = 0 by the convention below, and is informative for
  sample ρ, error, ROC and activity calls. The single-unit strata are
  exported with every estimate.
- **Targets and signatures** on a shared scale keep Pearson correlation.
- **Program scores** (`program_scores.py`). Wherever a gene set is scored
  (shortlist signatures, Hallmark pathways, the CUP programs), three scores
  are written, each a function of one sample alone, so a sample's score
  does not move with the samples scored beside it:
  - `ssgsea`: the ssGSEA enrichment score (ES) of the expression values; for
    predictions, of the predictive means. It is the raw ES, not gseapy's
    NES, which divides by the range of the scores of one call and so
    depends on the other samples and sets in it. The ES is computed in
    closed form and equals gseapy's to rounding when a sample has no tied
    values (unit-tested); tied genes share their mean rank, where gseapy
    orders them as listed, which makes its score depend on gene order.
  - `ssgsea_mc_median`, `ssgsea_mc_q5`, `ssgsea_mc_q95`: median and 90%
    interval of that ES over `--montecarlo_draws` (1,000) draws from the
    predictive distributions.
  - `standardized`: the mean over the set's genes of
    (x − mean) / max(sd, 0.5), with each gene's mean and s.d. taken from
    the tumor RNA of the 50 TDS patients (34 CRPC-RA, 16 SCLC;
    `reference/TDS_patient_expression_reference.tsv`). The same parameters
    serve measured and predicted expression, so one new sample can be
    scored without RNA or a cohort. The floor of 0.5 log2(CPM+1) keeps
    nearly invariant reference genes from inflating standardised errors; it
    is a regularisation choice, and `standardized_floor_sensitivity.tsv`
    reports every analysis at floors of 0.25 and 1.0 as well.

  Measured RNA, predicted means and every draw of an analysis are ranked
  over one gene universe: the genes finite in all of them (in `CrossCohort`,
  in every cohort, so CUP's missing genes leave it for all). A set's members
  are its genes in that universe. Nothing is rescaled on the samples being
  evaluated: the within-cohort z-scores, the scores restricted to confident
  measurements and the z(NE) − z(AR) composite of earlier versions are
  gone; the NE-versus-AR composite is the difference of the two
  standardized scores. For CRPC-RA and SCLC the reference patients are the
  evaluated patients themselves, so there the reference is fixed in
  advance but not independent. Paired-visit, treated-versus-untreated and
  metastasis-composition features follow the ES; the metastasis table also
  carries the standardized scores. Cox models scale each score to unit
  s.d. within the cohort, as a unit for the hazard ratio only.
- **Cohort-level values of the benchmark panels** (`COMPLETE`, `SUBSET`)
  carry a 95% interval from redrawing patients (xenograft lines on PHS)
  with every model rescored on the same draw; the point is the value on the
  observed patients. In PHS the gene weights stay those of the ten
  xenograft profiles, as for the point.
- **Gene architecture**: genes are split by rank into ten equal-count bins
  per measure before any outcome is looked at (mouse reads per kb: one bin
  for the genes without a mouse read, then quintiles). Within a bin, ρGVW is
  the truth-variance-weighted mean of the within-gene correlations and MAE
  the per-patient error over its genes, averaged over patients; each draw of
  patients recomputes both.
- **Panel size** (`panel_size.py`): a program score is the mean
  reference-standardized expression of a panel of its genes (as
  `standardized` above), for tissue and prediction alike. Panels of 1, 2, 5,
  10, 20, 50 and 100 genes and the full program are scored at 30×, at native
  tumor fraction and at 10%, 5% and 3%, on the CRPC-WCDT and BLCA-RA
  patients present in all four conditions; the target is always the
  measured full-program score.
  - *Programs*: Hallmark sets with at least 100 eligible genes (complete in
    the reference, the TDS patient RNA and held-out-fold predictions, and
    every evaluated library). A program is *coherent* when the mean
    correlation of each gene with the rest of its program in TDS patient
    RNA, cohort means removed, has a patient-bootstrap 95% lower bound above
    zero (`program_coherence.tsv`). The primary figure uses the coherent
    programs; `recovery_all_programs` uses every scored one.
  - *Panels*: measured RNA on random panels, Proteus on the same panels
    (500 nested gene orders per program), and Proteus on OOF-ranked genes.
    The ranking uses the TDS patients only: the correlation, cohort means
    removed, of a gene's held-out-fold prediction with the measured score
    of the rest of its program (`development_gene_ranking.tsv`).
  - *Recovery* (`recovery`): Pearson's r across patients with the measured
    full-program score after removing cohort means, averaged over donor
    replicate sets and over programs, with a 95% interval from 2,000 paired
    patient resamples stratified by cohort (the same draws for every curve
    and condition; a resampled cohort is centred on itself).
  - *Skill* (`skill`): 1 − MSE(Proteus) / MSE(reference), on uncentred
    scores, pooled over the coherent programs; the reference assigns every
    patient the reference mean (a score of 0). Negative skill means the
    reference mean is closer in squared error.
  - *By program* (`recovery_by_program_heatmap`): the OOF-ranked recovery of
    every scored program, ordered by coherence.

  This removes genes from a score and does not pool sequencing reads.
  be adjusted for; all eight end-stage libraries are plasma, so serum
  against plasma does not vary among the pairs.
- **Survival**: one Cox model per Hallmark program and score (the three program scores), unadjusted and with
  cycle 1 tumor fraction, covariates scaled to unit s.d.; BH q over the 50
  pathways, printed beside each nominal P value in the forest plots (bold
  label: q < 0.05 in the adjusted model). Proportional hazards are tested per
  term (`ph_p`, `ph_adjust_p`) and jointly (`ph_global_p`, Grambsch–Therneau on
  rank-transformed event times). `ph_min_p`, the smaller term test, is kept
  under that name and is not a global test. Kaplan–Meier panels are median
  splits for display, carry numbers at risk, and their patients and events are
  listed beside the Cox denominators in `km_<family>_denominators*.tsv`.

## Code map

`run_full_analysis.py` is the command line only; each group runner lives with
its topic. Everything is plotted by `plot_utils.py`.

| Module | Role |
|---|---|
| `run_full_analysis.py` | groups, options, end-of-run list of missing inputs |
| `pipeline_config.py` | group directories, cohort lists, benchmark model views, validation and discovery inputs |
| `common.py` | results root, missing-input reporting, resumable sub-analyses (`run_section`), tumor-fraction filter, prediction bundles, TDS cross-validation loader, manifests |
| `cohorts.py` | routing, biological units, conditions, per-population eligibility, leakage audit |
| `comparators.py` | registry of benchmark methods and prediction files, aligned benchmark matrices, the training-mean baseline, per-method activity cuts |
| `estimands.py` | metrics and the paired patient-cluster bootstrap |
| `analysis_utils.py` | cached long-table reader and loaders, metric and mixture helpers, Cox helpers, gene lists |
| `plot_utils.py` | every plot function |
| `audit.py` | `Audit` |
| `examples.py` | `Examples` |
| `benchmarking.py` | `Benchmarking_Synthetic`, `Benchmarking_Patient`: COMPLETE and SUBSET panels, ROC, activity-call confusion, uncertainty against error |
| `benchmark_estimates.py` | paired estimates written into `COMPLETE`, `Ablations`, `DepthTFx` |
| `panel_size.py` | `Benchmarking_Patient/PanelSize` |
| `program_scores.py` | the three program scores, their gene universe and the TDS patient reference |
| `ci_driver_analysis.py` | `Benchmarking_Patient/CIDriverAnalysis` (reads the compiled Zarr stores) |
| `validation.py` | `Uncertainty`, `Validation_PDX`, `Validation_Patient` runners and per-cohort suites |
| `oof_diagnostics.py`, `activity_calls.py`, `reliability.py` | held-out-fold diagnostics, AOR curves, gene reliability |
| `interval_coverage.py` | `Uncertainty/PI90Coverage` |
| `ihc.py`, `pam50.py`, `metastasis_composition.py`, `crpc_ra.py` | IHC agreement, PAM50, CRPC-RA metastasis composition, CRPC-RA / Pluvicto overlap and pairs |
| `gene_architecture.py` | `Validation_Patient/GeneArchitecture` |
| `specimen_effects.py` | `Validation_Patient/SpecimenEffects` |
| `leave_cohort_out.py` | `Validation_Patient/LeaveCohortOut` |
| `discovery.py`, `pluvicto.py` | `Discovery_Patient`: CRPC-UW, CRPC-Pluvicto, NEPC detection |
| `cup_analysis.py` | `Validation_Patient/CUP` |
| `differential_expression.py`, `limma_de.R`, `enrichment_utils.py` | limma, GSEA, gene-set files |
| `paired_visits.py` | small-sample variants of the paired cycle 1 / end-stage comparison and the influence of tumor fraction and depth |
| `knn_baseline.py` | writes the `kNN_cfDNA` predictions (run before the analysis) |
| `compare_results.py` | compares two result trees |
| `XGBoost/` | comparator training and prediction |

## Output layout

Everything is written under `analysis/results/` (or `--results_dir`):

```
Audit/                      routing, independence checks, condition grid, input schema, method registry
Examples/
Benchmarking_Synthetic/     COMPLETE/ SUBSET/
Benchmarking_Patient/       COMPLETE/ SUBSET/ CIDriverAnalysis/ Ablations/ DepthTFx/ PanelSize/
Uncertainty/                OOF_Patient/ OOF_CRPC-RA/ OOF_SCLC/ PI90Coverage/
Validation_PDX/             PC-PDX/ SCLC-PDX/ CrossCohort/
Validation_Patient/         CRPC-RA/ SCLC/ CRPC-WCDT/ BLCA-RA/ CrossCohort/ CUP/ GeneArchitecture/ SpecimenEffects/ LeaveCohortOut/
Discovery_Patient/          CRPC-Pluvicto/ CRPC-UW/ NEPC_Detection_ROC/
cache/                      pivoted prediction matrices, keyed by file identity
```

`Audit`, the paired estimates in the two `COMPLETE` directories, `Ablations`,
`DepthTFx`, `PanelSize`, `PI90Coverage`, `CUP`, `GeneArchitecture`,
`SpecimenEffects` and `LeaveCohortOut` are the resumable
sub-analyses; each holds a `DONE.json` naming its inputs, draws, seed and code
version. Outputs are named for what they show, never for a figure number, so
a panel can move between figures without a rename. The interval figures
are written with the table they draw (`<name>.pdf`, `<name>.tsv`).

## Running the analyses

On an allocated node, in the `proteus` environment, from the repository root.
GPU steps are marked.

```bash
# 0. Checks (about a minute)
python -m pytest tests/test_analysis_estimands.py tests/test_analysis_pipeline.py tests/test_analysis_inputs.py -q

# 1. Compile every configured cohort into a fresh Zarr directory (PHA, 807 libraries, is by far the largest)
export PROTEUS_ZARR_DIR=/scratch/proteus_zarr
for config in configs/datasets/*.yaml; do
  python -m proteus compile "$config" --overwrite --workers 4 && python -m proteus verify "$config"
done

# 1b. Optional: retrain instead of using the released weights in trained_models/
ACCOUNT=<account> PARTITION=<partition> GRES=<gres> ./scripts/slurm/train_final.sh all ablations

# 1c. Predictions that the analyses read
ACCOUNT=<account> PARTITION=<partition> GRES=<gres> \
  ./scripts/slurm/predict_final.sh all                                     # SLURM, one GPU job per released TDS model:
                                                                           # every dataset except PHT -> results_holdout/BioDVN*/<dataset>/
python -m analysis.knn_baseline --datasets CRPC-WCDT BLCA-RA PHS PHA       # CPU, reads the compiled stores

# 2. Every group, panel and table
python analysis/run_full_analysis.py --group all --overwrite --n_workers "$SLURM_CPUS_PER_TASK"

# 3. Interpretation (GPU)
python interpretation/interpretation.py --preset tds-full
```

`--group <name>` runs one of `Audit`, `Examples`, `Benchmarking_Synthetic`,
`Benchmarking_Patient`, `Uncertainty`, `Validation_PDX`, `Validation_Patient`,
`Discovery_Patient`. A quick end-to-end check uses fewer draws and its own
directory: `--group Benchmarking_Patient --bootstrap_draws 50 --results_dir /tmp/proteus_smoke`.

| Option | Meaning |
|---|---|
| `--results_dir` | output root (default `analysis/results`) |
| `--overwrite` | rerun groups and sub-analyses whose outputs exist |
| `--n_workers` | worker processes (default: the CPUs granted to the job) |
| `--bootstrap_draws`, `--bootstrap_seed` | patient-cluster bootstrap behind every 95% interval (1,000; 42) |
| `--montecarlo_draws` | expression draws behind score intervals (1,000) |
| `--minimum_tfx` | tumor-fraction minimum of the original-depth patient cohorts (0.05) |
| `--aor_threshold` | absolute activity-odds-ratio bound of every gated call (3); the sign is ignored, so 5 means ±5. Use a separate `--results_dir` per bound |
| `--dim_ambiguous`, `--scatter_ci` | display options of the single-gene scatters; `--dim_ambiguous` draws samples inside the AOR band hollow and leaves them out of that panel's fit and statistics, and changes nothing else |

- **Missing inputs.** An input that does not exist is announced once in a
  banner, the outputs that need it are skipped, the run continues, and every
  missing file is listed at the end with the analyses that wanted it. A group
  that cannot proceed at all is abandoned and the next group runs.
- **Resume.** A group's panels are skipped when its directory exists; pass
  `--overwrite` to redraw them. Each bootstrap sub-analysis instead records
  `DONE.json` with a fingerprint of its input files (size and modification
  time), draws, seed, AOR bound and code version, and reruns by itself when any of these
  changes, so rerunning the same command after a pending prediction arrives
  completes the sub-analyses that waited for it. To add the new models to the
  COMPLETE and SUBSET panels as well, rerun that group with `--overwrite`.
- **Resources.** Peak memory is about 4 GB per group. On a 12-core laptop with 8
  workers and 50 draws the eight groups take about 13 minutes once the cache
  exists; the bootstrap of `DepthTFx` (27 conditions, the pooled ones with every model) dominates and scales
  with `--bootstrap_draws` and inversely with `--n_workers`. The first run parses the long prediction
  tables once; later runs read the cache.
- **Parity.** To show that a code change leaves panels alone, run the affected
  groups before and after into two directories and compare every table and PDF:
  `python analysis/compare_results.py <before> <after> --report parity.tsv`.
  Tables are compared numerically; a PDF is identical when its bytes match
  once the creation dates are removed.

## Reviewer-response index

Where each analysis requested in `ReviewerResponse_v2.docx` is produced. Paths
are under `analysis/results/`. Comments answered by text alone (R1.4, R1.10,
R2.1, R2.M3, R2.M6) have no row.

| Reviewer comment | Analysis | Outputs |
|---|---|---|
| R1.1, R1.2 | Model inputs and gene-body scalars, as source values for the schematics | `Audit/feature_schema.tsv`, `Audit/checkpoint_architecture.tsv` |
| R1.1, R1.2, R2.2 | Held-out accuracy by gene architecture and by human–mouse sequence similarity: ρGVW and MAE per decile of exon count, genomic span, exonic length, mean exon size and exonic fraction, and per bin of mouse reads per kb, for CRPC-WCDT and BLCA-RA | `Validation_Patient/GeneArchitecture/accuracy_by_gene_architecture.{pdf,tsv}`, `gene_bins.tsv` |
| R1.1, R1.2 | Attribution of the three reference scalars | `interpretation/interpretation.py --preset tds-full` |
| R1.3, R1.11, R2.3, R2.4 | Patient–healthy admixtures at 30×, 10×, 5× and 10%, 5%, 3% tumor fraction: every model against tumor fraction at each depth, CRPC-WCDT and BLCA-RA patients pooled; the shortlist per cohort | `Benchmarking_Patient/DepthTFx/benchmark_lines_{30x,10x,5x}_{COMPLETE,SUBSET}.pdf`, `model_comparison_{gvw_rho,MAE}.{pdf,tsv}` |
| same | Proteus across the grid, per cohort and pooled: ρGVW, sample ρ, MAE, PI90 coverage and width, abstention rate (all genes), four target genes | `DepthTFx/{gvw_rho,sample_rho,MAE,PI90_coverage,PI90_width,abstention_rate}_by_depth_and_TFx`, `target_gene_<gene>`, `target_genes.tsv` |
| same | Every estimate of the grid, per-donor rows, matched-parent rows and the conditions scored | `DepthTFx/estimates.tsv`, `condition_manifest.tsv`, `method_coverage.tsv` |
| R1.11 | TDS model against production models that never saw the cohort, on the same patients: ρGVW, MAE, sample ρ, PI90 coverage, with paired differences; cohorts the TDS model cross-validates are drawn apart from cohorts it never saw | `Validation_Patient/LeaveCohortOut/{gvw_rho,MAE,sample_rho,PI90_coverage}_TDS_vs_production.{pdf,tsv}`, `estimates.tsv` |
| R1.5 | Abstention per gene–sample pair: held-out-fold diagnostics and uncertainty against error | `Uncertainty/OOF_*/`, `Uncertainty/PI90Coverage/`, `Benchmarking_Patient/{AbsAOR,CIWidth}_vs_AbsResidual_<set>.pdf`, `Benchmarking_Patient/CIDriverAnalysis/` |
| R1.6 | Hallmark program scores against panel size (1, 2, 5, 10, 20, 50, 100 genes, full) at 30× and native, 10%, 5%, 3% tumor fraction: measured RNA on random panels, Proteus on the same panels, Proteus on OOF-ranked genes; recovery with paired patient-bootstrap intervals, skill against the reference mean, and each program | `Benchmarking_Patient/PanelSize/recovery.{pdf,tsv}` (coherent programs), `recovery_all_programs.{pdf,tsv}`, `skill.{pdf,tsv}`, `recovery_by_program_heatmap.{pdf,tsv}`, `recovery_by_program.tsv`, `program_coherence.tsv`, `development_gene_ranking.tsv` |
| R1.7, R1.8, R2.5, R2.6, R2.10 | Every model at original depth, per cohort, each value with its patient-resampled interval; paired differences of Proteus to each comparator | `Benchmarking_Patient/{COMPLETE,SUBSET}/benchmark_cohort_*.pdf`, `ROC_<set>_<cohort>.pdf`, `summary_benchmarking.tsv`; `COMPLETE/{gvw_rho,MAE}_paired_difference.{pdf,tsv}`, `COMPLETE/estimates.tsv`, `COMPLETE/activity_cuts.tsv` |
| same | Xenograft benchmark by depth and tumor fraction, with line-resampled intervals; paired differences in the table | `Benchmarking_Synthetic/{COMPLETE,SUBSET}/benchmark_lines_{10x,5x}.pdf`, `COMPLETE/estimates.tsv` |
| R2.6, R2.10 | Activity calls of every method at its own cut, with the gated Proteus calls: both cohorts side by side (the shortlist view without the training mean) | `Benchmarking_Patient/{COMPLETE,SUBSET}/OnOffConfusion_AORAbs3_<set>_by_cohort.{pdf,tsv}` |
| R2.5, R2.11 | Input and output-head ablations against the full model in CRPC-WCDT and BLCA-RA | `Benchmarking_Patient/Ablations/benchmark_cohort_{gvw_rho,mae}.pdf`, `{gvw_rho,MAE}_paired_difference.{pdf,tsv}`, `estimates.tsv`, `ablation_inputs.tsv`, `pending_inputs.tsv` |
| R1.9, R2.9, R2.M2, R2.M4 | CUP: matched tumor RNA, activity ROC, IHC markers | `Validation_Patient/CUP/expression_<CUP id>.pdf`, `matched_RNA_summary.tsv`, `matched_expression_metrics.tsv`, `activity_ROC_<set>.pdf`, `activity_ROC_operating_points_<set>.pdf`, `activity_operating_points.tsv`, `marker_AUROC.{pdf,tsv}`, `marker_correlation_heatmap.pdf`, `marker_correlations.tsv`, `marker_<marker>_aor.pdf`, `marker_discrimination.tsv` |
| same | CUP populations and joins | `CUP/patient_join_audit.tsv`, `population_counts.tsv`, `marker_join_audit.tsv` |
| R1.9, R2.M4 | Cross-cohort targets and signatures with CUP as a fifth, held-out cohort (circle: cross-validation; diamond: held out) | `Validation_Patient/CrossCohort/gene_target_scatters/`, `ShortlistScores/` (`scatter_plots/<set>_{ssgsea,ssgsea_mc,standardized}.pdf`, `scores_{predicted,truth}_<score>.tsv`, `standardized_floor_sensitivity.tsv`), `PAM50/`, `summary_metrics.tsv` |
| R2.7 | Rapid-autopsy specimens: per-sample accuracy by cohort and blood component (serum, plasma), ρGVW by component for CRPC-RA, and accuracy against the death-to-tissue-acquisition interval for BLCA-RA | `Validation_Patient/SpecimenEffects/sample_metrics_by_blood_component.{pdf,tsv}`, `blood_component_tests.tsv`, `gvw_rho_by_blood_component.{pdf,tsv}`, `<metric>_by_death_to_tissue_acquisition.pdf`, `death_to_tissue_acquisition_associations.tsv` |
| R2.8 | Patients shared by CRPC-RA and CRPC-Pluvicto are outside the TDS split; pairs and treated-versus-untreated comparisons | `Audit/leakage_audit.tsv`, `Audit/CRPC-RA_Pluvicto_overlap.tsv`, `Validation_Patient/CRPC-RA/CRPC-RA_Pluvicto-vs-Untreated/` (`pair_audit.tsv`, `paired_patient_map.tsv` with each library's tumor fraction, depth and collection, `paired_change_in_tumor_fraction_and_depth.pdf`, `paired_change_*.tsv`, `Pluvicto_pharmacodynamics/`, its `paired_variants/` (`variant_summary.tsv`, `covariate_influence.tsv`, `global_sign_flip_test.tsv`, `tissue_direction*`, one table and volcano per variant), `paired_c1-death-rna/`) |
| R2.9, R2.M5 | Survival over the 50 Hallmark pathways: hazard ratios, intervals, nominal P and BH q, proportional-hazards tests, Kaplan–Meier panels with numbers at risk | `Discovery_Patient/CRPC-Pluvicto/survival_{ssgsea,ssgsea_mc_median,standardized}/forest_pathway*.pdf`, `cox_pathway_results*.tsv` (`_mv`: adjusted for tumor fraction), `km_pathway_*.pdf`, `km_pathway_denominators*.tsv` |
| R2.9 | Target and IHC agreement within each cancer, with denominators | `Validation_Patient/{CRPC-RA,BLCA-RA}/IHC/`, `Validation_Patient/CUP/marker_AUROC.tsv` |
| R2.M1, R2.M4 | Samples, patients and which predictions evaluate them | `Audit/cohort_routing.tsv`, `tds_split_counts.tsv`, `PHA_condition_grid.tsv`, `PHA_absent_cells.tsv`, `method_availability.tsv` |
| R2.M2 | AUROC with patient-cluster intervals and class counts | `auroc` rows of `Benchmarking_Patient/COMPLETE/estimates.tsv`; `Validation_Patient/CUP/marker_AUROC.tsv`, `activity_patient_bootstrap.tsv` |
| coverage | PI90 coverage by population | `Uncertainty/PI90Coverage/PI90_coverage.tsv`, `PI90_coverage_by_population.pdf` |

## Differences from the submitted analysis

Each item changes the listed outputs and nothing else.

1. **Benchmarks.** `XGBoost_Full`, `kNN_cfDNA`, `APEX`, the six Proteus
   ablations and `TrainingMean` join the submitted comparison, every model is
   scored on the pairs shared by all, and `COMPLETE/estimates.tsv` gives the
   paired differences to Proteus with patient-cluster intervals. The training mean
   replaces the within-gene shuffle as the baseline.
2. **Activity calls** of every compared method use a cut tuned on PHS (see
   Comparators); the submitted panel cut every score at 2, where 84% of
   `inferredGEP` values and 99% of APEX values are "active" whatever the gene.
3. **Depth and tumor fraction** are evaluated on patient–healthy admixtures
   of the two held-out cohorts (`DepthTFx`), whose depth and tumor fraction
   are set by construction, with interval coverage and abstention beside
   ρGVW.
4. **Panel size** replaces the CCP.31 gene-removal panel: every Hallmark
   program with at least 100 eligible genes instead of one signature, scored
   as reference-standardized expression with patient-bootstrap intervals.
5. **Gene architecture** is reported as accuracy per equal-count bin with
   patient-resampled intervals. `mRNA_size` is named exonic length (the
   submission called it coding length), and the exon share of a gene is its
   fraction of the genomic span, because `mRNA_size` exceeds the span for 8%
   of genes and an exon-to-intron ratio is undefined there.
6. **Undefined values.** A single-class AUROC returned 0.5 and rates with an
   empty denominator returned 0; both are now undefined.
7. **Activity threshold**: the code uses RNA ≥ 2 and abstains at the bound
   itself; the text should read "≥ 2" and "|AOR| ≤ 3". The default bound is
   3, where the submission used 5.
8. **PI90 lower bound at zero.** The stored 5th percentile was a bisection
   residue (about 1e-15) where it should be exactly 0, so the inclusive
   coverage check counted every RNA value of exactly 0 as outside the
   interval. Point predictions and every rank-based metric are unaffected.
9. **The predictive distributions are reported as trained.** `Uncertainty`
   holds their diagnostics and the empirical coverage of the PI90; no output is
   rescaled or adjusted after training.
10. **Paired differential expression** blocks on patient
    (`~ 0 + visit + patient`), as Methods describe; the group-only fit is kept
    beside it with a per-gene comparison.
11. **CRPC-Pluvicto uses every cycle 1 sample** (n = 120); the 5% filter does
    not apply to this cohort. Forest plots print q beside P, Kaplan–Meier
    panels carry numbers at risk, and `ph_global_p` is the joint
    proportional-hazards test.
12. **Paired patients** come from the overlap key instead of a fixed list,
    and every overlap patient is outside the TDS split, so both visits are
    predicted by the one frozen model. **Treated-versus-untreated RNA groups**
    follow the key's patient list and the RNA matrix, not the key's RNA flag.
13. **CUP populations** are derived from the keys (22 mapped identifiers, 20
    predicted, 8 with matched tumor RNA) instead of asserted, and CUP joins
    the cross-cohort panels as a held-out cohort.
14. **Bootstrap**: 1,000 patient-cluster draws behind every interval.

## Inputs still to be supplied

A missing input is announced, the outputs that need it are skipped, and the
run lists every missing file at the end. Rerunning the same command after the
file arrives completes the sub-analyses that waited for it.

| Item | What is missing | Consequence until it exists |
|---|---|---|
| APEX at original depth | `results_holdout/APEX/grouped/raw/apex_k4k36_expression_matrix.tsv` (the directory exists and is empty) | APEX is scored on its 30× native-tumor-fraction libraries (`APEX/grouped/natives/`, `<parent>_native_30x`) in the original-depth panels and estimates, announced by a `STAND-IN INPUT` banner and listed at the end of the run; those APEX values are for mock-ups only |
| Native-TFx downsampling | the `<parent>_native_<depth>x` samples inside Proteus's `PHA/predictions_tumor.tsv` | the native panel of `PanelSize` is absent |
| Pluvicto imaging and ctDNA-Q tables | `reference/CRPC-Pluvicto_baseline-clinical.csv`, `reference/all_samples_TFx_ctDNAq.csv` | clinical-correlation and imaging Cox outputs are skipped; the survival and pharmacodynamic outputs do not need them |
| Three overlap patients | 23-006, 23-015 and 24-019 are flagged as having end-stage cfDNA but have no CRPC-RA prediction | not paired; listed in `pair_audit.tsv` |

Derived tables to regenerate when `data/CohortSummaries.xlsx` changes:
`reference/WGS_depth.tsv` and `reference/specimen_metadata.tsv`.

## Release checklist

- `trained_models/` holds `manuscript_model`, its ablations
  (`manuscript_model_no-seq`, `_only-seq`, `_scalars-only`, `_signals-only`,
  `_signals-tss`, `_point`) and `production_model`, each
  as `.pt` with `.json`. A model is released by copying
  `results_training/<experiment>/full_train/final_model.pt` and
  `model_config.json` there. `python -m proteus predict` defaults to
  `production_model`, so every manuscript command names
  `--model manuscript_model` explicitly.
- Clean inference-only check, in a fresh environment with `pip install -e .`:
  `python -m proteus predict --model manuscript_model --dataset BLCA-RA --out /tmp/proteus_smoke --device cpu`,
  then compare with `results_holdout/BioDVN/BLCA-RA/predictions_tumor.tsv`
  using `analysis/compare_results.py`.
- Before tagging: confirm the weights' download location and access, that the
  processed truth and prediction matrices shared with the paper are the ones
  listed in `Audit/cohort_routing.tsv` and the sub-analysis `DONE.json`
  inputs, and that controlled-access cohorts are not redistributed. Do not
  retag the existing release.
