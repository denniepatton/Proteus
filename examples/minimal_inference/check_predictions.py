#!/usr/bin/env python3
"""Compare predictions of the minimal example with the expected ones; exits non-zero when they differ.

    python examples/minimal_inference/check_predictions.py /tmp/proteus_example/predictions_tumor.tsv
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

EXPECTED = Path(__file__).resolve().parent / 'expected_predictions.tsv'
# Machines differ by a few 1e-5 (CPU against GPU, PyTorch and BLAS versions); a wrong model or input differs by far more.
ABSOLUTE_TOLERANCE = 1e-4


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    new = pd.read_csv(sys.argv[1], sep='\t', index_col=0)
    expected = pd.read_csv(EXPECTED, sep='\t', index_col=0)
    assert new.index.is_unique, 'genes repeat in the new predictions'
    assert set(new.index) == set(expected.index), 'the new predictions hold different genes'
    new = new.loc[expected.index]
    assert new['sample'].equals(expected['sample']), 'the new predictions hold different samples'
    columns = expected.columns.drop('sample')
    assert list(new.columns.drop('sample')) == list(columns), 'the new predictions hold different columns'
    assert np.isfinite(new[columns].to_numpy()).all(), 'the new predictions are not finite'
    difference = (new[columns] - expected[columns]).abs().max()
    print(difference.rename('largest absolute difference').to_string())
    assert (difference <= ABSOLUTE_TOLERANCE).all(), f'predictions differ from the expected ones by more than {ABSOLUTE_TOLERANCE:g}'
    print(f'OK: {len(expected)} genes within {ABSOLUTE_TOLERANCE:g} of the expected predictions')


if __name__ == '__main__':
    main()
