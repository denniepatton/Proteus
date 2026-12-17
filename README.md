# Proteus <img src="misc/Proteus_logo_v2.png" width="140" align="left">

**Tumor gene expression from cell-free DNA whole-genome sequencing, with uncertainty.**

Proteus predicts the tumor mRNA abundance of every gene, in log₂(CPM + 1), as a
probability distribution, from standard-depth cfDNA whole-genome sequencing. It
runs on the outputs of [Triton](https://github.com/denniepatton/Triton) with
released weights. No tumor-fraction estimate or matched RNA-seq is required for
inference. The methods and their evaluation are described in the accompanying
manuscript (see [Citation](#citation)).
<br clear="all"/>

## Installation

Python ≥ 3.10 and PyTorch ≥ 2.3. Install a PyTorch build for your platform
([pytorch.org](https://pytorch.org)), then:

```bash
git clone https://github.com/denniepatton/Proteus.git
cd Proteus
pip install -e .
```

That is all prediction needs; it runs on a GPU when one is available and on a
CPU otherwise. Optional extras:

```bash
pip install -e '.[train]'      # training and hyperparameter search
pip install -e '.[analysis]'   # program scores, manuscript analyses, interpretation, tests
```

`micromamba create -f environment.yml` builds a complete GPU environment
(CUDA 12.1 PyTorch, the R packages of the analyses, all extras).

## Run the example

[examples/minimal_inference/](examples/minimal_inference/) holds one cfDNA
sample cut down to 131 genes. From the repository root:

```bash
python -m proteus compile examples/minimal_inference/cohort.yaml \
    --input-dir examples/minimal_inference --zarr-dir /tmp/proteus_example_zarr
python -m proteus predict --dataset examples/minimal_inference/cohort.yaml \
    --zarr-dir /tmp/proteus_example_zarr --out /tmp/proteus_example --device cpu --workers 0
```

This writes `/tmp/proteus_example/predictions_tumor.tsv` (131 genes, one
sample) in a few seconds. Verify it against the expected predictions:

```bash
python examples/minimal_inference/check_predictions.py /tmp/proteus_example/predictions_tumor.tsv
```

which ends with `OK: 131 genes within 0.0001 of the expected predictions`.

## Predict expression from your own data

**1. Run Triton v2.1.0** ([release](https://github.com/denniepatton/Triton/releases/tag/v2.1.0))
on each cfDNA BAM/CRAM, once per mode, with the annotations in Triton's
`config/site_lists/`:

```bash
# Promoter profiles: window mode, +/-1000 bp around each MANE TSS
python3 Triton/Triton.py --sample_name SAMPLE --input sample.bam --bias sample.GC_bias \
    --annotation config/site_lists/MANE.GRCh38.v1.3_TSS.bed \
    --reference_genome genome.fa --results_dir triton/TSS/results --run_mode window

# Gene-body features: region mode over the MANE transcript bodies
python3 Triton/Triton.py --sample_name SAMPLE --input sample.bam --bias sample.GC_bias \
    --annotation config/site_lists/MANE.GRCh38.v1.3_TranscriptBodies.bed \
    --reference_genome genome.fa --results_dir triton/GB/results --run_mode region
```

`--bias` is the sample's GC-bias file from Griffin. The released weights are
tied to this Triton version and these two annotation files; outputs of another
version or other intervals are not compatible, even where they load.

**2. Arrange the outputs** as one folder per sample under each mode:

```
/data/triton/my_cohort/
├── TSS/results/<sample>/<sample>_TritonSignalProfiles.npz
├── TSS/results/<sample>/<sample>_TritonFeatures.tsv
└── GB/results/<sample>/<sample>_TritonFeatures.tsv
```

**3. Describe the cohort** in a dataset YAML:

```yaml
# my_cohort.yaml
name: MyCohort
tss_dir: my_cohort/TSS/results   # relative to --input-dir
gb_dir: my_cohort/GB/results
labels:                          # none are needed for prediction
  tfx: null
  tumor_exp: null
  background_exp: null
```

**4. Compile, verify and predict:**

```bash
python -m proteus compile my_cohort.yaml --input-dir /data/triton --zarr-dir /scratch/proteus_zarr
python -m proteus verify  my_cohort.yaml --zarr-dir /scratch/proteus_zarr
python -m proteus predict --dataset my_cohort.yaml --zarr-dir /scratch/proteus_zarr --out results/MyCohort
```

`compile` writes one Zarr store per sample and a `processing_manifest.json`
listing any sample it skipped and why; check it, because `verify` only checks
the stores that exist. Compile into a fresh `--zarr-dir` after changing a
cohort's samples or the Triton version. `predict` uses every available CPU to
read the stores (`--workers N` sets the number, `0` uses the main process) and
takes `--device cpu|cuda`.

From Python:

```python
from pathlib import Path
from proteus.inference import default_device, load_model, predict
from proteus.paths import model_weights_path

device = default_device()
model = load_model(model_weights_path("production_model"), device)
predict(
    model,
    sorted(Path("/scratch/proteus_zarr/MyCohort/zarr_files").glob("*.zarr")),
    Path("results/MyCohort"),
    device,
    workers=0,
)
```

File locations, input preprocessing and the store format are detailed in
[docs/inputs_and_stores.md](docs/inputs_and_stores.md).

## Outputs

`predict` writes `predictions_tumor.tsv` and `predictions_background.tsv`, one
row per gene and sample. Use the tumor file; the background file describes the
non-tumor cfDNA.

| Column | Meaning |
|---|---|
| `prediction_mean` | mean of the predictive distribution, log₂(CPM + 1) |
| `ci_q5`, `ci_q95` | its 5th and 95th percentiles, a 90% predictive interval |
| `pi_delta`, `pi_gamma`, `pi_normal` | weights of the three mixture components: a point mass at 0, a Gamma near 0 and a Normal for expressed genes |
| `gamma_beta`, `normal_mean`, `normal_stdev` | parameters of the Gamma and Normal components |
| `sample` | sample name |

For an optional activity call, use the activity odds ratio
AOR = log₂(π_normal / (1 − π_normal)): call a gene active above a bound, inactive
below its negative, and make no call in between (the manuscript uses 3).

Predictions are most reliable at higher tumor fraction and sequencing depth; the
intervals widen where a sample carries less evidence. Genes without a complete
promoter profile or reference entry are not predicted.

## Model selection

| Intended use | Model |
|---|---|
| Predict expression in new cfDNA samples | `production_model` (the default) |
| Reproduce the published held-out evaluations | `--model manuscript_model` |
| Reproduce the published cross-validation predictions | the TDS fold model that held the sample out |
| Evaluate a cohort that production training includes | the leave-one-cohort-out model that never saw it |

Use `production_model` for new samples. Never score a model on patients it was
trained on. The first two models are in `trained_models/`; the fold models are
produced by `scripts/slurm/train_final.sh` ([docs/training.md](docs/training.md))
and are passed to `--model` as a path to their weights. The manuscript's
ablation models are listed in [docs/model.md](docs/model.md).

## Program scores

To score a gene program (a signature or pathway) on a fixed scale, for one
sample or many and without tumor RNA (needs the `analysis` extra):

```python
import pandas as pd
from analysis.program_scores import ranking_universe, score_expression

predicted = pd.read_csv("results/MyCohort/predictions_tumor.tsv", sep="\t", index_col=0)
predicted = predicted.pivot(columns="sample", values="prediction_mean")   # genes x samples
scores = score_expression(
    predicted, {"AR_program": ["KLK3", "KLK2", "NKX3-1", "FKBP5", "TMPRSS2"]},
    ranking_universe(predicted), min_size=3,
)
scores.standardized   # programs x samples, in s.d. of the reference patients
scores.ssgsea         # ssGSEA enrichment score
scores.membership     # genes listed, usable and scored per program
```

The standardized score is the mean over a program's genes of
(x − mean) / max(sd, 0.5), with each gene's mean and s.d. read from
[reference/TDS_patient_expression_reference.tsv](reference/TDS_patient_expression_reference.tsv)
(tumor RNA of 50 prostate and small-cell lung cancer patients). It expresses a
program relative to that reference population. Both scores depend on the one
sample alone. Definitions, including the score over draws from the predictive
distributions, are in [analysis/README.md](analysis/README.md).

## Training and fine-tuning

With matched cfDNA and tumor RNA-seq you can train a model, alone or together
with the bundled cohorts, or fine-tune the released weights. Compile the
samples with their labels, list them in a split TSV, write an experiment YAML
(start from [configs/experiments/production.yaml](configs/experiments/production.yaml);
add `init_weights: trained_models/production_model.pt` to fine-tune) and run:

```bash
pip install -e '.[train]'
python -m proteus train my_experiment.yaml --fold 1   # one cross-validation fold; omit --fold for all
python -m proteus train-full my_experiment.yaml       # every sample; writes the weights to release
```

Training needs an NVIDIA GPU with at least 11 GB. The experiment schema, split
files, SLURM launchers and hyperparameter search are documented in
[docs/training.md](docs/training.md), and the model in [docs/model.md](docs/model.md).

## Reproducing the manuscript

**[analysis/README.md](analysis/README.md)** documents how the manuscript's
models, benchmarks, figures and tables were produced: cohorts and held-out
routing, model choices, comparator methods, every statistic and the commands
that regenerate each output. In outline: compile every cohort in
`configs/datasets/`, predict with `manuscript_model`
(`scripts/slurm/predict_final.sh all`) and run
`python analysis/run_full_analysis.py --group all`.

## The Pantheon

Proteus is part of the Pantheon suite of cfDNA tools:
[Triton](https://github.com/denniepatton/Triton) derives fragmentomic and
nucleosome profiles from cfDNA alignments, Proteus predicts tumor gene
expression from them, and [Keraon](https://github.com/denniepatton/Keraon)
predicts tumor subtypes and their proportions.

## Citation

If you use Proteus, please cite the accompanying manuscript (reference to be
added on publication) and this repository.

## Contact

Robert D. Patton, <rpatton@fredhutch.org>. Proteus is developed in the
[Gavin Ha Lab](https://gavinhalab.org), Fred Hutchinson Cancer Center.

## License

Modified MIT License; see [LICENSE](LICENSE).
