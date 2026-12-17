# Inputs, compilation and the Zarr stores

How Proteus reads Triton outputs, where it looks for files and what a compiled
store holds. The commands themselves are in the [README](../README.md).

## Per-gene inputs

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

## Compiling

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

## Locations

Each location resolves from the command-line flag, then an environment variable,
then `configs/paths.yaml` (copy [configs/paths.yaml.example](../configs/paths.yaml.example);
the file is gitignored), then the repository default:

| Location | Flag | Environment variable | Default |
|---|---|---|---|
| Compiled stores | `--zarr-dir` | `PROTEUS_ZARR_DIR` | `data/zarr` |
| Profile base directory | `--input-dir` | `PROTEUS_INPUT_DIR` | `data/inputs` |
| Label TSVs | `--labels-dir` | `PROTEUS_LABELS_DIR` | `labels/` |
| Gene reference | `--reference` | `PROTEUS_REFERENCE` | `reference/MANE.GRCh38.v1.3.UniversalReference.tsv` |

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
