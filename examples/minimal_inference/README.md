# Minimal inference example

One cfDNA sample, small enough to ship, to check an installation end to end:
compile its Triton outputs and predict tumor expression with a released model.

The sample is CRPC-RA patient 23-008 (plasma cfDNA at rapid autopsy, tumor
fraction 0.64), restricted to 131 genes: the phenotype markers, therapeutic
targets and PAM50 genes listed in [reference/](../../reference). It was cut down
with [scripts/make_minimal_example.py](../../scripts/make_minimal_example.py),
which keeps the TSS signal profiles of those genes only and copies the two
feature tables whole. Because the feature scalars are standardised across all
genes of a sample at compile time, the 131 genes receive exactly the inputs,
and so the predictions, they have when the full sample is run.

```
cohort.yaml                 dataset description (no labels)
TSS/23-008/                 Triton window-mode outputs: signal profiles (131 genes), feature table (all genes)
GB/23-008/                  Triton region-mode feature table (all genes)
expected_predictions.tsv    predictions_tumor.tsv of the commands below
```

Run from the repository root (a few seconds on a CPU):

```bash
python -m proteus compile examples/minimal_inference/cohort.yaml \
    --input-dir examples/minimal_inference --zarr-dir /tmp/proteus_example_zarr
python -m proteus predict --dataset examples/minimal_inference/cohort.yaml \
    --zarr-dir /tmp/proteus_example_zarr --out /tmp/proteus_example
```

and compare with the expected output:

```bash
python - <<'PY'
import pandas as pd
new = pd.read_csv("/tmp/proteus_example/predictions_tumor.tsv", sep="\t", index_col=0)
expected = pd.read_csv("examples/minimal_inference/expected_predictions.tsv", sep="\t", index_col=0)
columns = [column for column in expected.columns if column != "sample"]
print("largest difference:", (new.loc[expected.index, columns] - expected[columns]).abs().max().max())
PY
```

Differences of about 1e-5 between machines (CPU against GPU, PyTorch versions)
are expected; anything larger means the installation or the inputs differ.

`predict` uses `production_model` unless `--model` is given. This patient is one
of the training samples of `production_model`, so the example checks the
software, not the accuracy of the model; `--model manuscript_model` predicts the
same sample with a model that never saw this patient.
