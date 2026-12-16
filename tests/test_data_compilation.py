"""Regression checks for the updated Triton input contract."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from proteus.data.compile import _load_features, _load_signal_profiles, _transform_features
from proteus.data.store import (
    PROFILE_LENGTH,
    TRITON_SCALAR_FEATURES,
    encode_signal_profile,
    signal_contract_problems,
)

__all__ = ['CompilationTests']


class CompilationTests(unittest.TestCase):
    def test_sparse_endpoints_and_gini_mask(self) -> None:
        tracks = np.zeros((PROFILE_LENGTH, 8), dtype=np.float32)
        tracks[0, 1:3] = [233.0, 200.0]
        tracks[0, 4:6] = np.nan
        tracks[1, 6] = np.nan
        tracks[2, 1:3] = [70000.0, np.nan]
        encoded = encode_signal_profile(tracks)

        np.testing.assert_array_equal(encoded[0, 1:3], [233.0, 200.0])
        np.testing.assert_array_equal(encoded[0, 4:6], [1.0, 1.0])
        np.testing.assert_array_equal(encoded[:2, -1], [0.0, 1.0])
        self.assertEqual(encoded[1, 6], 0.0)
        np.testing.assert_array_equal(encoded[2, 1:3], [65504.0, 1.0])
        self.assertTrue(np.isfinite(encoded.astype(np.float16)).all())
        self.assertEqual(signal_contract_problems(encoded), [])

    def test_negative_and_zero_excess_kurtosis_are_observations(self) -> None:
        index = TRITON_SCALAR_FEATURES.index('fl-kurtosis')
        features = {}
        for gene, kurtosis in [('negative', -1.0), ('zero', 0.0), ('positive', 1.0), ('missing', np.nan)]:
            row = np.ones(len(TRITON_SCALAR_FEATURES), dtype=np.float32)
            row[index] = kurtosis
            features[gene] = row

        transformed = _transform_features(features)
        np.testing.assert_allclose(
            [transformed[gene][index] for gene in features],
            [-np.sqrt(1.5), 0.0, np.sqrt(1.5), 0.0],
            rtol=1e-6,
        )

    def test_feature_loading_rejects_legacy_tables(self) -> None:
        with TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as directory:
            folder = Path(directory)
            frame = pd.DataFrame(
                [np.arange(len(TRITON_SCALAR_FEATURES), dtype=np.float32)],
                columns=TRITON_SCALAR_FEATURES,
            )
            frame.insert(0, 'site', 'gene')
            path = folder / 'sample_TritonFeatures.tsv'
            frame.to_csv(path, sep='\t', index=False)
            np.testing.assert_array_equal(
                _load_features(folder, 'sample')['gene'],
                np.arange(len(TRITON_SCALAR_FEATURES), dtype=np.float32),
            )
            for column in ['central-entropy', 'window-entropy']:
                with self.subTest(column=column):
                    frame.assign(**{column: 0.0}).to_csv(path, sep='\t', index=False)
                    with self.assertRaisesRegex(ValueError, 'legacy Triton'):
                        _load_features(folder, 'sample')

    def test_signal_layouts_and_skipped_sites(self) -> None:
        profile = np.zeros((12, PROFILE_LENGTH), dtype=np.float32)
        profile[1, 0] = 233.0
        profile[8] = 1.0
        with TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as directory:
            folder = Path(directory)
            np.savez(
                folder / 'sample_TritonSignalProfiles.npz',
                channel_first=profile,
                channel_last=profile.T,
                skipped=np.empty(0),
            )
            signals, nucleotides = _load_signal_profiles(folder, 'sample')

        self.assertEqual(set(signals), {'channel_first', 'channel_last'})
        np.testing.assert_array_equal(signals['channel_first'], signals['channel_last'])
        self.assertEqual(signals['channel_first'][0, 1], 233.0)
        np.testing.assert_array_equal(nucleotides['channel_first'], profile[8:12].T)
        np.testing.assert_array_equal(nucleotides['channel_last'], nucleotides['channel_first'])
