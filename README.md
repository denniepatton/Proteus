# Proteus <img src="misc/Proteus_logo_v2.png" width="140" align="left">

**Tumor gene expression from cell-free DNA whole-genome sequencing, with uncertainty.**

Proteus reads standard-depth whole-genome sequencing of cell-free DNA and
predicts how strongly each gene is expressed in the tumor. For every gene and
sample it returns a full probability distribution of expression, in
log₂(CPM + 1), so each prediction comes with its own measure of confidence.

It works in two steps. [Triton](https://github.com/denniepatton/Triton) first
summarises the cfDNA fragments around each gene; Proteus then turns those
summaries into expression predictions with a released, pre-trained model.
This guide takes you from installation to predictions on your own samples;
fine-tuning a model and reproducing the accompanying
[manuscript](https://www.biorxiv.org/content/10.64898/2026.02.10.705188v2) are
covered at the end.
<br clear="all"/>

## Installation

Proteus needs Python ≥ 3.10 and PyTorch ≥ 2.3. Install a PyTorch build for
your platform first ([pytorch.org](https://pytorch.org)), then Proteus itself:

```bash
git clone https://github.com/denniepatton/Proteus.git
cd Proteus
pip install -e .
```

That is everything prediction needs. It uses a GPU when one is available and
runs on a CPU otherwise. Two optional extras add the packages for the rest of
the repository:

```bash
pip install -e '.[train]'      # training and hyperparameter search
pip install -e '.[analysis]'   # program scores, manuscript analyses, interpretation, tests
```

If you would rather start from a complete GPU environment,
`micromamba create -f environment.yml` builds one with CUDA 12.1 PyTorch, the R
packages used by the analyses and both extras.

## Run the example

Before using your own data, check the installation with the bundled example:
one cfDNA sample, cut down to 131 genes so that it runs in seconds on a laptop.
[examples/minimal_inference/](examples/minimal_inference/) holds its Triton
outputs. The first command converts them into the format Proteus reads, and
the second predicts expression. Run both from the repository root:

```bash
python -m proteus compile examples/minimal_inference/cohort.yaml \
    --input-dir examples/minimal_inference --zarr-dir /tmp/proteus_example_zarr
python -m proteus predict --dataset examples/minimal_inference/cohort.yaml \
    --zarr-dir /tmp/proteus_example_zarr --out /tmp/proteus_example --device cpu --workers 0
```

You should now have `/tmp/proteus_example/predictions_tumor.tsv`, with one row
for each of the 131 genes. To confirm that the numbers are right, compare them
with the predictions shipped alongside the example:

```bash
python examples/minimal_inference/check_predictions.py /tmp/proteus_example/predictions_tumor.tsv
```

The check prints the largest difference in each output column and ends with
`OK: 131 genes within 0.0001 of the expected predictions`. If it does, the
installation works and you can move on to your own samples.

## Predict expression from your own data

Your samples follow the same route as the example: run Triton, arrange its
outputs, describe the cohort, then compile and predict.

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

`--bias` is the sample's GC-bias file from Griffin. Use this Triton version
and these two annotation files exactly: the released weights were trained on
them, and outputs from another version or other intervals will give wrong
predictions even if they load without error.

**2. Arrange the outputs** so that each mode has one folder per sample:

```
/data/triton/my_cohort/
├── TSS/results/<sample>/<sample>_TritonSignalProfiles.npz
├── TSS/results/<sample>/<sample>_TritonFeatures.tsv
└── GB/results/<sample>/<sample>_TritonFeatures.tsv
```

**3. Describe the cohort** in a short YAML file that names it and points to
the two folders:

```yaml
# my_cohort.yaml
name: MyCohort
tss_dir: my_cohort/TSS/results   # relative to --input-dir
gb_dir: my_cohort/GB/results
```

**4. Compile, verify and predict.** `compile` converts the Triton outputs into
one Zarr store per sample, `verify` checks those stores, and `predict` writes
the predictions:

```bash
python -m proteus compile my_cohort.yaml --input-dir /data/triton --zarr-dir /scratch/proteus_zarr
python -m proteus verify  my_cohort.yaml --zarr-dir /scratch/proteus_zarr
python -m proteus predict --dataset my_cohort.yaml --zarr-dir /scratch/proteus_zarr --out results/MyCohort
```

A few practical points:

- `compile` also writes a `processing_manifest.json` that lists any sample it
  skipped and why. Look at it, because `verify` can only check the stores that
  were written.
- If you change which samples a cohort contains, or rerun Triton, compile into
  a fresh `--zarr-dir` so that no outdated store is left behind.
- `predict` reads the stores with every available CPU. `--workers N` sets the
  number (`0` uses the main process only) and `--device cpu|cuda` chooses the
  device. Neither changes the predictions.

The same prediction can be run from Python:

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

For how the inputs are preprocessed, where Proteus looks for files by default
and what a store contains, see
[docs/inputs_and_stores.md](docs/inputs_and_stores.md).

## Outputs

`predict` writes two tables with one row per gene and sample.
`predictions_tumor.tsv` is the one to use: it holds the predicted tumor
expression. `predictions_background.tsv` has the same columns for the
non-tumor part of the cfDNA. Each row describes a predictive distribution:

| Column | Meaning |
|---|---|
| `prediction_mean` | mean of the predictive distribution, log₂(CPM + 1) |
| `ci_q5`, `ci_q95` | its 5th and 95th percentiles, a 90% predictive interval |
| `pi_delta`, `pi_gamma`, `pi_normal` | weights of the three mixture components: a point mass at 0, a Gamma near 0 and a Normal for expressed genes |
| `gamma_beta`, `normal_mean`, `normal_stdev` | parameters of the Gamma and Normal components |
| `sample` | sample name |

For most uses, `prediction_mean` is the expression estimate and the interval
shows how far to trust it. The mixture columns describe the full distribution:
a gene is modelled as either silent (the point mass and the Gamma near zero) or
expressed (the Normal).

If you want a yes-or-no call of whether a gene is active, `pi_normal` gives the
model's belief that it is. A convenient scale is the activity odds ratio,
AOR = log₂(π_normal / (1 − π_normal)): call a gene active above a chosen bound,
inactive below its negative, and make no call in between. Proteus does not
prescribe that bound. Any threshold on the AOR, or on another confidence
measure such as the interval width, should be calibrated and validated on your
own data for the genes and purpose you have in mind.

Two limits to keep in mind. Predictions are most reliable for samples with a
higher tumor fraction and sequencing depth, and the intervals widen where a
sample carries less evidence. Genes without a complete promoter profile or
reference entry are left out of the output.

## Model selection

Proteus ships with two models, and which one to use depends only on what you
are doing:

| Intended use | Model |
|---|---|
| Predict expression in new cfDNA samples | `production_model` (the default) |
| Reproduce the published held-out evaluations | `--model manuscript_model` |
| Reproduce the published cross-validation predictions | the TDS fold model that held the sample out |
| Evaluate a cohort that production training includes | the leave-one-cohort-out model that never saw it |

For new samples, use `production_model`; it is what `predict` uses when no
model is named. `manuscript_model` exists so that the published evaluations
can be reproduced. Both are in `trained_models/`.

The last two rows matter only if you evaluate accuracy on the cohorts the
models were trained on. A model must never be scored on patients it has seen,
so those cases need a model trained without them. These fold models are not
shipped; `scripts/slurm/train_final.sh` produces them
([docs/training.md](docs/training.md)), and `--model` accepts a path to their
weights. The manuscript's ablation models are listed in
[docs/model.md](docs/model.md).

## Program scores

Often the question is not about one gene but about a program: a signature or a
pathway. Proteus includes a way to score a program from its predictions that
gives each sample the same score whether it is scored alone or with others.
It needs the `analysis` extra:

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

The standardized score compares each gene with a fixed reference population
and averages over the program: the mean of (x − mean) / max(sd, 0.5), where
each gene's mean and s.d. come from
[reference/TDS_patient_expression_reference.tsv](reference/TDS_patient_expression_reference.tsv),
the tumor RNA of 50 prostate and small-cell lung cancer patients. A score of 1
therefore means the program sits about one standard deviation above that
population. The ssGSEA score is the standard single-sample enrichment score.
[analysis/README.md](analysis/README.md) gives the full definitions, including
a version that carries the predictive uncertainty into the score.

## Training and fine-tuning

The released models cover most uses. If you have cfDNA samples with matched
tumor RNA-seq, you can also adapt Proteus to them, most simply by fine-tuning
the released weights on your samples; training a new model on your own data
alone is possible too. The steps are: compile the samples with their
expression labels, list them in a split file, and write an experiment YAML.
The released
[configs/experiments/production.yaml](configs/experiments/production.yaml) is
a good starting point, and adding
`init_weights: trained_models/production_model.pt` to it fine-tunes the
released model instead of training from scratch. Then:

```bash
pip install -e '.[train]'
python -m proteus train my_experiment.yaml --fold 1   # one cross-validation fold; omit --fold for all
python -m proteus train-full my_experiment.yaml       # every sample; writes the weights to release
```

Training needs an NVIDIA GPU with at least 11 GB of memory.
[docs/training.md](docs/training.md) explains the experiment file, the split
file, the SLURM launchers and the hyperparameter search, and
[docs/model.md](docs/model.md) describes the model itself.

## Reproducing the manuscript

Everything behind the manuscript is documented in
**[analysis/README.md](analysis/README.md)**: the cohorts and which samples
were held out, how the models were chosen, the comparator methods, every
statistic, and the commands that regenerate each figure and table.

The sequencing data of the manuscript's cohorts are not distributed with this
repository; they must be obtained from their controlled-access sources and
processed with Triton first. With those outputs in place, reproduction has
three steps: compile every cohort in `configs/datasets/`, predict with
`manuscript_model` (`scripts/slurm/predict_final.sh all`), and run
`python analysis/run_full_analysis.py --group all`.

## The Pantheon

Proteus is part of the Pantheon suite of cfDNA tools:
[Triton](https://github.com/denniepatton/Triton) derives fragmentomic and
nucleosome profiles from cfDNA alignments, Proteus predicts tumor gene
expression from them, and [Keraon](https://github.com/denniepatton/Keraon)
predicts tumor subtypes and their proportions.

## Citation

If you use Proteus, please cite the preprint, pending formal publication:
[bioRxiv, doi:10.64898/2026.02.10.705188](https://www.biorxiv.org/content/10.64898/2026.02.10.705188v2).

## Contact

Robert D. Patton, <rpatton@fredhutch.org>. Proteus is developed in the
[Gavin Ha Lab](https://gavinhalab.org), Fred Hutchinson Cancer Center.

## License

Modified MIT License; see [LICENSE](LICENSE).
