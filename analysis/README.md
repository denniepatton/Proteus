# Proteus manuscript: models, analyses and reproduction

How the manuscript's models were trained, which predictions evaluate which
cohort, what every statistic means, and how to regenerate every panel and
table. The main [README](../README.md) covers using the tool.

Contents: [Models](#models) · [Cohorts and routing](#cohorts-and-routing) ·
[Model inputs](#model-inputs) · [Comparators](#comparators) ·
[Statistics](#statistics) · [Running the analyses](#running-the-analyses) ·
[Outputs](#outputs) · [Code map](#code-map)

## Models

Every evaluation in the paper uses the manuscript (TDS) model. The production
model enters one analysis, `Validation_Patient/LeaveCohortOut`, through its
leave-one-cohort-out fold models, each of which never saw the cohort it predicts.

| | Manuscript (TDS) model | Production model |
|---|---|---|
| Released as | `trained_models/manuscript_model` | `trained_models/production_model` |
| Experiment | `configs/experiments/tds.yaml` | `configs/experiments/production.yaml` |
| Training samples | CRPC-RA (34 patients), SCLC (16), PC-PDX (20 lines), SCLC-PDX (20 lines), PHT (80 xenograft–healthy mixtures), HD-L (10 healthy donors; background labels only) | every labelled cohort |
| Split | `data/TDS_sample-splits.tsv`, 5 folds | `data/Production_sample-splits.tsv`, leave-one-cohort-out |
| Epochs / dropout / uniform gene fraction / peak LR | 60 / 0.25 / 0.5 / 5.78e-4 | 60 / 0.25 / 0.5 / 3.71e-4 |

Architecture, loss, tuning objective and training commands are described in
[docs/model.md](../docs/model.md) and [docs/training.md](../docs/training.md);
the exact values of each released checkpoint are in its
`trained_models/<name>.json` and are exported by the `Audit` group.
`scripts/slurm/train_final.sh` ran 5-fold cross-validation and full training
of the TDS model and of its six ablations (`tds-no-seq`, `tds-only-seq`,
`tds-scalars-only`, `tds-signals-only`, `tds-signals-tss`, `tds-point`), and
leave-one-cohort-out cross-validation and full training of the production
model. Every run trains a fixed schedule and keeps its final
exponential-moving-average weights; fold models never see their held-out fold
and no checkpoint is selected on held-out data.
`scripts/slurm/predict_final.sh` writes the predictions of every released TDS
model for every dataset except PHT.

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
  to the model. At the default TFx minimum, validation combines the 34
  out-of-fold CRPC-RA patients with eight reserved patients with frozen
  end-stage predictions and matched RNA. This gives 42 CRPC-RA and 87
  CrossCohort patients for heatmaps, metrics, shortlist ssGSEA and PAM50.
  Circles denote out-of-fold predictions and diamonds frozen predictions;
  color still denotes cohort or phenotype. Each gene, IHC assay and
  phenotype-specific panel requires its own measured values or labels.
  Discovery's NE.10 ROC uses the same CRPC-RA prediction sources. Training,
  calibration, OOF diagnostics and the CV comparison in LeaveCohortOut
  exclude the reserved patients.

  Eight overlap patients have both an end-stage and a cycle 1 prediction
  and are the pairs (16 cfDNA libraries) of the paired analyses; none is
  excluded for tumor fraction, and end-stage tumor RNA decides only who
  appears in the RNA comparison panels. 23-006, 23-015 and 24-019 have no
  end-stage prediction. Tumor fraction and depth are joined to each library
  by its exact name.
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
  the paired analyses. `--minimum_tfx` (default 0.05) therefore acts on the
  original-depth patient cohorts only; at the default it removes 4 CRPC-UW
  samples and nothing else.

- **CUP gene coverage.** The CUP predictions hold about 700 fewer genes than
  those of the other cohorts (17,959 against 18,668 for CRPC-WCDT), most of
  them on chromosomes 6, 17 and 19. In the cross-cohort single-gene panels
  such a gene keeps its other cohorts and is missing for CUP alone; signature
  scores are ranked over the genes every cohort has (see Signature scores).
- **Production leave-one-cohort-out folds.** `data/Production_sample-splits.tsv`
  holds each patient cohort out in one fold (CRPC-RA 1, CRPC-WCDT 2, SCLC 3,
  BLCA-RA 4, CUP 5). The fold's validation predictions
  (`results_training/proteus_production-model/CV-fold_<k>/`) are read by
  `LeaveCohortOut` and by nothing else.

`data/CohortSummaries.xlsx` (the source of Supplementary Table 1) is the
authoritative cohort metadata. `reference/WGS_depth.tsv` (depth and tumor
fraction of every library) and `reference/specimen_metadata.tsv` (blood
component of every CRPC-RA and BLCA-RA patient, and the interval from death
to tissue acquisition for BLCA-RA) are exported from it and must be
regenerated if the workbook changes;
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

## Comparators

Registered once in `analysis/comparators.py` (`Audit/method_registry.tsv`).
`pipeline_config.py` lists two views: `COMPLETE` holds every method and
variant, and `SUBSET` is the shortlist `Proteus`, `XGBoost`, `APEX`,
`EPIC_GEP`, `TrainingMean`. The order of those lists is the order in which
every benchmark draws and tabulates models. Adding a method means one registry
entry and its name in those views.

| Model | Inputs | Output scale | Datasets |
|---|---|---|---|
| `Proteus` | spatial tracks, sequence, regional and reference scalars | log2(CPM+1) | all |
| `Proteus_NoSeq` / `Proteus_OnlySeq` | as named (the sequence-only model receives no scalar) | log2(CPM+1) | all |
| `Proteus_ScalarsOnly` / `Proteus_SignalsOnly` / `Proteus_SignalsTSS` | regional and reference scalars alone; spatial tracks with the reference scalars; spatial tracks with the TSS and reference scalars | log2(CPM+1) | all |
| `Proteus_Point` | the full inputs with a deterministic point head; scored as a point estimate only | log2(CPM+1) | all |
| `XGBoost` | the 27 scalars | log2(CPM+1) | CRPC-WCDT, BLCA-RA, PHS, PHA |
| `XGBoost_Full` | 611 features: scalars, 50-bp binned tracks, per-bin base composition, 3-mer frequencies | log2(CPM+1) | same |
| `kNN_cfDNA` | 24 regional scalars per gene | log2(CPM+1) | same |
| `EPIC_GEP`, `EPIC_NDR`, `EPIC_PFE` | EPIC-Seq WGS mode: `inferredGEP`, NDR depth (sign reversed), raw PFE; mean over a gene's TSS records | method-specific | same |
| `APEX` | method-internal (k4/k36) | method-specific | PHS, PHA admixtures and downsampled libraries, CRPC-WCDT and BLCA-RA at original depth |
| `TrainingMean` | none: per-gene mean RNA of the TDS training units | log2(CPM+1) | all |

Every score is oriented so that higher means more expressed.

- **XGBoost** is retrained on the TDS split with Proteus's row emphasis and
  tuned on Proteus's objective; see [XGBoost/README.md](XGBoost/README.md). Its
  held-out-fold predictions are read from
  `results_training/tuning_runs/xgboost_{scalars,full}/`. The audit expects
  170 tumor-labelled samples (90 independent units plus 80 PHT mixtures),
  not the 180 split entries that include 10 background-only HD-L donors.
- **cfDNA nearest neighbours** (`knn_baseline.py`) averages, for a query
  sample, the tumor RNA of the 3 nearest biological units of the TDS training
  bank, by root-mean-squared difference of regional scalars standardised on
  the bank. A line and its mixtures vote once; the query and its parent can
  never be neighbours.
- **Baseline.** `TrainingMean` is the per-gene mean tumor RNA over the 90
  independent TDS training units that carry their own tumor RNA (CRPC-RA,
  SCLC, PC-PDX, SCLC-PDX; `cohorts.training_units`). Being constant across
  samples it has ρGVW = 0 and is informative for sample ρ, error, ROC and
  activity calls. `Proteus_OnlySeq` and `TrainingMean` predict one value per
  gene, so they are left out of the per-gene correlation distributions.
- **APEX at original depth.** Where
  `results_holdout/APEX/grouped/raw/apex_k4k36_expression_matrix.tsv` is
  absent, APEX is scored on its 30× native-tumor-fraction libraries instead;
  the run prints a `STAND-IN INPUT` banner and lists the substitution at its end.

## Statistics

Definitions live in `estimands.py`. Every count is the number of finite
pairs actually used; missing observations are never counted as abstentions.

- **Shared observations.** Methods compared in one panel or table are scored
  on the gene–sample pairs finite for the RNA and for every one of them.
- **ρGVW**: the mean of within-gene Spearman correlations across samples,
  weighted by each gene's RNA variance. A gene needs 5 finite pairs and
  varying RNA; a constant prediction of a varying gene scores 0.
  **Sample ρ**, **MAE** and **RMSE** are computed per sample across genes.
- **Activity.** A gene is active in tissue at RNA ≥ 2 log2(CPM+1). AUROC
  ranks a method's score against that label; with one class absent it is
  undefined, as is any rate with an empty denominator.
- **Activity calls and their thresholds.** A method calls a gene active where
  its score reaches the method's threshold. The threshold maximises Youden's
  J against RNA activity, on one of two sources
  (`comparators.activity_cut`), recorded for every call in
  `Benchmarking_Patient/COMPLETE/activity_cuts.tsv` (method, calibration
  source, view, cohort, gene set, threshold, J, observations, whether evaluation
  labels were used):
  - *Independent development calibration*: Proteus, its trained ablations and
    the XGBoost models take one transcriptome-wide threshold each, from the
    pooled held-out-fold predictions of the 50 CRPC-RA and SCLC development
    patients of the TDS split, on the gene–patient pairs finite for all of
    them. The reserved CRPC-RA patients are outside the split. The threshold
    is applied unchanged to CRPC-WCDT and BLCA-RA and to every gene set.
  - *Evaluation-derived, optimistic*: APEX, the EPIC-Seq scores, `kNN_cfDNA`
    and `TrainingMean` have no development-cohort predictions. Each takes
    the threshold that maximises J within the evaluation cohort, gene set
    and model view. Confusion panels and bootstrap estimates use the same
    finite pairs before abstention. COMPLETE includes ablations and
    TrainingMean; SUBSET activity calls exclude both. This uses the
    evaluation labels and is deliberately favourable to these methods.
- **Uncertainty-informed Proteus** classifies with the same predictive-mean
  threshold as Proteus and withholds a call where |AOR| ≤ 2; the calls it
  retains are unchanged. The bound is inclusive and is one run-wide value,
  `--aor_threshold` (`estimands.aor_bound()`), used by every calculation,
  filter, panel and legend.
- **PI90** is the stored 5th–95th percentile interval of the predictive
  mixture; coverage counts RNA values inside it, bounds included.
- **Intervals** are percentile 95% intervals from 1,000 draws
  (`--bootstrap_draws`) that resample biological units (patients; xenograft
  lines on PHS) within cohort, with every method rescored on the same draw,
  so differences between methods are paired. Donor replicate sets of the
  admixtures are scored separately and averaged.
- **Signature scores** (`program_scores.py`). A signature is scored by
  ssGSEA, on Proteus predictive means and on measured RNA-seq. The score is
  the raw enrichment score (ES) of one sample, computed in closed form (equal
  to gseapy's ES when a sample has no ties; tied genes share their mean
  rank). Compared matrices are ranked over one gene universe, the genes
  finite in every sample of all of them, and a signature's members are its
  genes in that universe, so measured and predicted scores use identical
  membership. Signatures are the shortlist (ARG.10, NE.10, CCP.31), the
  Hallmark sets and the CUP programs.
  - Tables and every statistical model use the raw ES
    (`ssgsea_ES_{predicted,truth}.tsv`).
  - Panels show z-scores of the ES, exported beside the raw values
    (`ssgsea_ES_zscore_*.tsv`, `*_zscore` columns). In a matched scatter,
    measured and predicted scores are standardised separately across the
    displayed samples. Where groups or visits are compared, they share one
    reference population (all values in the panel).
- **Panel size** (`panel_size.py`): the mean reference-standardised
  expression of a panel of a Hallmark program's genes (each gene's mean and
  s.d. in the tumor RNA of the 50 TDS patients, s.d. floored at 0.5), for
  panels of 1 to 100 genes and the full program, at 30× and native, 10%, 5%
  and 3% tumor fraction. Recovery is Pearson's r with the measured
  full-program score after removing cohort means; skill is
  1 − MSE(Proteus) / MSE(reference mean). Gene rankings and program
  coherence use the TDS patients only.
- **DepthTFx**: `model_comparison_<metric>_{SUBSET,COMPLETE}` compares
  CRPC-WCDT and BLCA-RA side by side at 30×, 10× and 5× on a shared scale.
  Both views use the observations shared by all available methods. Metrics
  are GVW-ρ, mean sample ρ, MAE and RMSE (errors only for RNA-scale models).
  The `*_by_depth_and_TFx` panels show pooled patients only, with darker
  shades for deeper sequencing and different markers for each depth.
- **Gene architecture**: ρGVW and MAE are computed within rank deciles
  on every patient draw. Mouse reads use a zero bin and positive quintiles.
  Labels give observed minima and maxima (CRPC-WCDT then BLCA-RA if different);
  tied values can appear in adjacent bins. The TSV gives unrounded bounds.
- **Differential expression** (`limma_de.R`): limma-trend on predicted
  log2(CPM+1) with robust empirical Bayes moderation and observation weights
  (1 / PI90 width)², scaled to mean 1. The tested effect is a coefficient of
  the design, never a contrast of fitted group means. A gene is significant
  at BH-adjusted P < 0.05 and |log2FC| > 1 (`estimands.DE_PADJ`,
  `DE_ABS_LFC`), in filters, volcano colours and lines, counts and legends.
  Result tables list every tested gene.
- **CRPC-UW** (`Discovery_Patient/CRPC-UW/`): `expression ~ subtype + TFx + depth`.
  At the default TFx minimum, ARPC (reference) contributes 23 libraries
  from 13 patients and NEPC 5 from 5; mixed phenotypes are excluded.
  TFx and depth match exact library IDs. Weighted `duplicateCorrelation`
  estimates within-patient correlation; `lmFit` uses the same patient
  blocks and weights with that correlation, not patient fixed effects.
  Positive effects favour NEPC. `limma_DE_NEPC_vs_ARPC_adjusted_tfx_depth.tsv`
  includes the consensus correlation, rank and residual degrees of freedom.
- **Preranked GSEA** takes all finite moderated t statistics from each
  primary volcano's fit, without a DE significance cut. Positive NES
  means enrichment in NEPC or PT. Hallmark and shortlist are separate
  permutation runs and FDR families even in the combined panel
  (`GSEA_adjusted_tfx_depth/`); use GSEA's FDR q < 0.05 without further correction.
- **Paired cycle 1 / end-stage expression** (`paired_visits.py`,
  `Validation_Patient/CRPC-RA/CRPC-RA_Pluvicto-vs-Untreated/Pluvicto_pharmacodynamics/paired_variants/`).
  The primary analysis is the patient-blocked fit adjusted for tumor
  fraction and sequencing depth,
  `expression ~ patient + visit + TFx + depth`, with cycle 1 as reference:
  the visit coefficient is the end-stage minus cycle 1 change (contrast
  `Death-C1`, labelled PT − C1 in panels), positive where expression is
  higher at PT (end-stage rapid autopsy). Patient fixed effects isolate
  within-patient change from pretreatment C1, adjusting for changes in TFx
  and depth. These treatment-associated changes do not establish causal
  pharmacodynamic effects. Eight patients give 16 libraries, rank 11
  and 5 residual degrees of freedom.
  GSEA is run on this fit alone (`GSEA_adjusted_tfx_depth/`). Sensitivity
  variants, each a table and a volcano with counts at the manuscript and
  alternative thresholds in `variant_summary.tsv`: `standard` (no
  covariate), `adjusted_tfx`, `adjusted_depth`, `treat` (TREAT test of
  |log2FC| > log2 1.2). `paired_sample_metadata.tsv` lists the libraries
  and covariates. `tissue_direction*` compares `adjusted_tfx_depth` effects
  with the treated versus untreated end-stage tumor RNA difference.
  The separate global sign-flip diagnostic uses raw paired differences.
- **Paired panels** (`paired_c1-death-rna/`): cycle 1 and end-stage
  predictions with the end-stage tumor RNA for ARG.10, NE.10, CCP.31, FOLH1,
  AR, ASCL1, DLL3, INSM1, KLK3, HES6, SCG2, SERPINA3, STEAP1, KLK2, ONECUT2,
  TPBG, TMPRSS2, STEAP2, PSCA, TBX3, EGFR, RAP1GAP, ARHGEF10L, VSTM2L,
  SMAD6, ARHGEF16, CDH1, CASZ1, SETBP1 and TMCO4, with exact paired Wilcoxon
  tests on the raw values. The same genes are followed in
  `paired_change_*.tsv`, which report each change beside the change in
  tumor fraction and depth and with each pair left out.
- **Baseline drug targets** (`Discovery_Patient/CRPC-Pluvicto/drug-target_boxes.pdf`):
  horizontal boxes show predictive means in log2(CPM+1) for all 120 C1
  libraries for FOLH1 (PSMA), KLK3 (PSA), KLK2 (hK2), STEAP1, CD276 (B7-H3),
  TACSTD2 (TROP2), DLL3, CEACAM5 (CEA) and SEZ6. Filled
  points are retained; hollow points abstain (|AOR| ≤ `--aor_threshold`,
  default 2). Both contribute to the boxes.
- **Survival** (CRPC-Pluvicto, cycle 1): one Cox model per Hallmark pathway
  and per shortlist signature on its ssGSEA ES, unadjusted and jointly
  adjusted (`OS ~ score + TFx + depth`) using both covariates from the
  selected C1 library. Effects are per SD, with BH correction within each
  score family and model. Proportional hazards are tested per term
  (`ph_p`, `ph_tfx_p`, `ph_depth_p`) and jointly (`ph_global_p`).
  The lowest and highest adjusted HRs select the same rows for the combined
  and adjusted-only forests. Kaplan–Meier panels use the adjusted screen
  plus prespecified pathways, show median splits for display and
  list their patients and events in `km_<family>_denominators.tsv`.

## Running the analyses

On an allocated node, in the `proteus` environment, from the repository root.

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
  ./scripts/slurm/predict_final.sh all                                     # one GPU job per released TDS model -> results_holdout/BioDVN*/<dataset>/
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
| `--minimum_tfx` | tumor-fraction minimum of the original-depth patient cohorts (0.05) |
| `--aor_threshold` | absolute activity-odds-ratio bound of every abstention (2); the sign is ignored. Use a separate `--results_dir` per bound |
| `--dim_ambiguous`, `--scatter_ci` | display options of the single-gene scatters; `--dim_ambiguous` draws samples with |AOR| ≤ bound hollow and leaves them out of that panel's fit and statistics |

- **Missing inputs.** An input that does not exist is announced once in a
  banner, the outputs that need it are skipped, the run continues, and every
  missing file is listed at the end with the analyses that wanted it.
- **Resume.** The three patient groups check their run manifests for
  changed primary inputs and settings, including DE designs, results and
  enrichment outputs where applicable. A refit always regenerates GSEA.
  Other groups skip existing panel directories; pass
  `--overwrite` to redraw them. `--overwrite` does not delete outputs that
  the current code no longer writes, so use a fresh `--results_dir` for a
  clean tree. Each bootstrap sub-analysis records `DONE.json` with a
  fingerprint of its input files, draws, seed, AOR bound and code version
  (`common.ANALYSIS_VERSION`), and reruns by itself when any of them changes.
- **Parity.** To show that a code change leaves outputs alone, run the
  affected groups before and after into two directories and compare them:
  `python analysis/compare_results.py <before> <after> --report parity.tsv`.

## Outputs

Everything is written under `analysis/results/` (or `--results_dir`), in
directories named for what they show:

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

| Analysis | Where |
|---|---|
| Every model at original depth, with patient-resampled intervals and paired differences to Proteus | `Benchmarking_Patient/{COMPLETE,SUBSET}/`, `COMPLETE/estimates.tsv` |
| Activity calls of every method at its threshold, with uncertainty-informed Proteus | `Benchmarking_Patient/{COMPLETE,SUBSET}/OnOffConfusion_AORAbs2_<set>_by_cohort.{pdf,tsv}`, `COMPLETE/activity_cuts.tsv` |
| Depth and tumor fraction on patient–healthy admixtures | `Benchmarking_Patient/DepthTFx/` |
| Input and output-head ablations | `Benchmarking_Patient/Ablations/` |
| Panel size | `Benchmarking_Patient/PanelSize/` |
| Xenograft benchmark | `Benchmarking_Synthetic/` |
| Predictive-distribution diagnostics and PI90 coverage | `Uncertainty/` |
| Cross-cohort targets, signatures (`ShortlistScores/`) and PAM50 | `Validation_Patient/CrossCohort/` |
| CRPC-RA: IHC, PAM50, metastasis composition, signature scatters | `Validation_Patient/CRPC-RA/` |
| CRPC-RA / Pluvicto pairs | `Validation_Patient/CRPC-RA/CRPC-RA_Pluvicto-vs-Untreated/`: `pair_audit.tsv`, `paired_patient_map.tsv`, `paired_change_in_tumor_fraction_and_depth.pdf`, `paired_change_*.tsv`, `paired_c1-death-rna/`, `Pluvicto_pharmacodynamics/paired_variants/` |
| CUP: matched RNA, activity ROC, IHC markers, programs | `Validation_Patient/CUP/` |
| Gene architecture, specimen effects, leave-one-cohort-out | `Validation_Patient/{GeneArchitecture,SpecimenEffects,LeaveCohortOut}/` |
| CRPC-UW: NEPC minus ARPC differential expression and GSEA, phenotype panel, NE detection | `Discovery_Patient/CRPC-UW/`, `Discovery_Patient/NEPC_Detection_ROC/` |
| CRPC-Pluvicto cycle 1: signature scores and survival | `Discovery_Patient/CRPC-Pluvicto/ProgramScores/`, `survival/` |

## Code map

`run_full_analysis.py` is the command line only; each group runner lives with
its topic. Everything is plotted by `plot_utils.py`.

| Module | Role |
|---|---|
| `run_full_analysis.py` | groups, options, end-of-run list of missing inputs |
| `pipeline_config.py` | group directories, cohort lists, benchmark model views, validation and discovery inputs |
| `common.py` | results root, missing-input reporting, resumable sub-analyses (`run_section`), tumor-fraction filter, prediction bundles, manifests |
| `cohorts.py` | routing, biological units, conditions, per-population eligibility, leakage audit |
| `comparators.py` | registry of benchmark methods and prediction files, aligned benchmark matrices, the training-mean baseline, activity thresholds |
| `estimands.py` | metrics, significance thresholds, the AOR bound and the paired patient-cluster bootstrap |
| `analysis_utils.py` | cached long-table reader and loaders, metric and mixture helpers, Cox helpers, gene lists |
| `plot_utils.py` | every plot function |
| `audit.py`, `examples.py` | `Audit`, `Examples` |
| `benchmarking.py`, `benchmark_estimates.py` | `Benchmarking_Synthetic`, `Benchmarking_Patient`: panels, ROC, activity calls, paired estimates |
| `panel_size.py`, `ci_driver_analysis.py` | `Benchmarking_Patient/PanelSize`, `CIDriverAnalysis` |
| `program_scores.py` | ssGSEA signature scores, their gene universe and display z-scores |
| `validation.py` | `Uncertainty`, `Validation_PDX`, `Validation_Patient` runners and per-cohort suites |
| `oof_diagnostics.py`, `activity_calls.py`, `reliability.py`, `interval_coverage.py` | held-out-fold diagnostics, AOR curves, gene reliability, PI90 coverage |
| `ihc.py`, `pam50.py`, `metastasis_composition.py` | IHC agreement, PAM50, CRPC-RA metastasis composition |
| `crpc_ra.py`, `paired_visits.py` | CRPC-RA / Pluvicto overlap, paired panels and paired differential expression |
| `gene_architecture.py`, `specimen_effects.py`, `leave_cohort_out.py`, `cup_analysis.py` | the `Validation_Patient` sub-analyses of those names |
| `discovery.py`, `pluvicto.py` | `Discovery_Patient`: CRPC-UW, CRPC-Pluvicto, NE detection |
| `differential_expression.py`, `limma_de.R`, `enrichment_utils.py` | limma, preranked GSEA, gene-set files |
| `knn_baseline.py` | writes the `kNN_cfDNA` predictions (run before the analysis) |
| `compare_results.py` | compares two result trees |
| `XGBoost/` | comparator training and prediction |
