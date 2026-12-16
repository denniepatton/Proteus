#!/usr/bin/env python3
"""Cut one sample's Triton outputs down to a small example that Proteus predicts exactly as it would the full sample.

Only the per-gene TSS signal profiles (hundreds of MB for a transcriptome)
are restricted to the listed genes. The TSS and gene-body feature tables
are copied whole, because their scalars are standardised across all genes
of a sample when it is compiled: with the full tables present, every kept
gene gets the same inputs, and so the same prediction, as in a full run.

    python scripts/make_minimal_example.py --tss-dir <dir with SAMPLE_Triton*> --gb-dir <dir with SAMPLE_Triton*> \\
        --sample SAMPLE --out examples/minimal_inference
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
# Curated lists shipped in reference/: phenotype markers, therapeutic targets and PAM50.
DEFAULT_GENE_LISTS = tuple(
    REPO_ROOT / 'reference' / name
    for name in ('PC_PhenotypingGenes.txt', 'Targets_CRPC.txt', 'Targets_BLCA.txt', 'Targets_SCLC.txt', 'PAM50.txt')
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--tss-dir', type=Path, required=True, help='Folder holding the sample\'s Triton window-mode (TSS) outputs.')
    parser.add_argument('--gb-dir', type=Path, required=True, help='Folder holding the sample\'s Triton region-mode (gene-body) outputs.')
    parser.add_argument('--sample', required=True, help='Sample name, the prefix of its Triton files.')
    parser.add_argument('--genes', type=Path, nargs='+', default=list(DEFAULT_GENE_LISTS), help='Files listing one gene per line.')
    parser.add_argument('--out', type=Path, required=True, help='Example directory; TSS/<sample>/ and GB/<sample>/ are written into it.')
    args = parser.parse_args()

    genes = {line.strip() for path in args.genes for line in path.read_text().splitlines() if line.strip()}
    signal_name = f'{args.sample}_TritonSignalProfiles.npz'
    feature_name = f'{args.sample}_TritonFeatures.tsv'
    tss_out = args.out / 'TSS' / args.sample
    gb_out = args.out / 'GB' / args.sample
    tss_out.mkdir(parents=True, exist_ok=True)
    gb_out.mkdir(parents=True, exist_ok=True)

    with np.load(args.tss_dir / signal_name, allow_pickle=True) as profiles:
        kept = {gene: profiles[gene] for gene in profiles.files if gene in genes}
    kept = {gene: profile for gene, profile in kept.items() if profile.size}
    if not kept:
        raise SystemExit(f'None of the {len(genes)} listed genes has a signal profile in {args.tss_dir / signal_name}.')
    np.savez_compressed(tss_out / signal_name, **kept)
    shutil.copyfile(args.tss_dir / feature_name, tss_out / feature_name)
    shutil.copyfile(args.gb_dir / feature_name, gb_out / feature_name)
    size = sum(path.stat().st_size for path in args.out.rglob('*') if path.is_file()) / 1e6
    print(f'Kept {len(kept)} of {len(genes)} listed genes for {args.sample}; {args.out} now holds {size:.1f} MB')


if __name__ == '__main__':
    main()
