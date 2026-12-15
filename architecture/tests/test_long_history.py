"""Different TTM contexts use the same targets, real rows and frozen Linear layers."""
import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import pipeline
from model import TTM_NAMES
from forecast_contract import MODEL_WINDOWS, MIN_HISTORY, HORIZON
from ttm.calendar_features import calendar_tensor
from history_windows import HistoryWindows, WindowDataset, cache_linear_features


class LongHistoryChecks(unittest.TestCase):
    def test_contexts_share_targets_without_padding_or_future(self):
        reference = None
        for size in (52, 1536, 3072):
            x, y, times = pipeline.load_split('validation', include_origins=True, window_size=size)
            self.assertEqual(len(x), 4575)
            self.assertEqual(np.asarray(x[0]).shape, (size, 3))
            if reference is None:
                reference = np.asarray(x[0]), y, times
            else:
                np.testing.assert_allclose(x[0][-52:], reference[0], rtol=1e-6)
                self.assertEqual(y, reference[1])
                self.assertEqual(times, reference[2])
                self.assertIsInstance(x, HistoryWindows)
                self.assertLess(x.values.nbytes, 1000000)
        rows = pipeline.load_data()
        origins = [i for i in pipeline.valid_origins(rows) if rows[i]['split'] == 'validation']
        first = origins[0]
        np.testing.assert_allclose(x[0], [[float(r[k]) for k in pipeline.DELAYS] for r in rows[first-3071:first+1]], rtol=1e-6)
        self.assertEqual(rows[first-3071]['split'], rows[first+HORIZON]['split'])
        self.assertEqual(MIN_HISTORY, 3072)

    def test_short_csv_is_rejected_for_each_ttm(self):
        from test_pipeline import PipelineChecks
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'history.csv'
            PipelineChecks().history(path, count=52)
            for name in TTM_NAMES:
                with self.assertRaisesRegex(ValueError, str(MODEL_WINDOWS[name])):
                    pipeline.read_history(path, window_size=MODEL_WINDOWS[name])

    def test_frozen_feature_cache_matches_direct_forecasts(self):
        torch.set_num_threads(2)
        for name in ('ttm_r2_linear', 'ttm_r3_linear'):
            with self.subTest(model=name), tempfile.TemporaryDirectory() as folder:
                model = pipeline.create_forecaster(name).eval()
                history = np.random.default_rng(7).uniform(.1, .7, (2, MODEL_WINDOWS[name], 3)).astype('float32')
                calendar = calendar_tensor(['2025-01-01T08:00:00-06:00']*2)
                dataset = WindowDataset(history, [[.2, .3, .4]]*2, calendar)
                cached = cache_linear_features(model, dataset, Path(folder)/'cache.npy', 1, lambda _: None)
                with torch.no_grad():
                    model.backbone.head.weight.normal_(std=.0001)
                    expected = model(torch.from_numpy(history), calendar)
                    result = model.forward_encoded(torch.from_numpy(np.asarray(cached.history)), calendar)
                torch.testing.assert_close(expected, result)
                self.assertFalse(model.backbone.encoder.training)
                cached.history._mmap.close()


if __name__ == '__main__':
    unittest.main()
