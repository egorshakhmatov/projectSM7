"""Diagnostic baselines cannot fit on validation/test labels or alter global RNGs."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from predictability.audit import RandomProxy, evaluate_calendar
from forecast_contract import MIN_HISTORY, HORIZON
from model import MODEL_NAMES, create_model
from pipeline import valid_origins


class PredictabilityChecks(unittest.TestCase):
    def test_r3_is_not_a_working_model(self):
        self.assertEqual(MODEL_NAMES, ('gru', 'arima', 'ttm_r2_linear', 'ttm_r2_full'))
        for name in ('ttm_r3_linear', 'ttm_r3_full'):
            with self.assertRaises(ValueError):
                create_model(name)

    def test_diagnostic_rng_only_changes_requested_streams(self):
        seeds = np.random.SeedSequence(42).spawn(4)
        proxy = RandomProxy(np.random, disable_weather=True, disable_noise=True)
        np.testing.assert_array_equal(proxy.default_rng(seeds[0]).random(10), np.random.default_rng(seeds[0]).random(10))
        self.assertEqual(proxy.default_rng(seeds[1]).random(), 1)
        np.testing.assert_array_equal(proxy.default_rng(seeds[2]).standard_t(5, 3), np.zeros(3))
        self.assertNotEqual(np.random.default_rng(seeds[1]).random(), 1)

    def test_future_test_labels_cannot_change_fitted_predictions(self):
        size = MIN_HISTORY+HORIZON+32
        start = datetime(2024, 1, 1, tzinfo=timezone.utc)
        rows = [dict(timestamp=(start+timedelta(minutes=15*i)).isoformat(),
                     split=('train', 'validation', 'test')[i//size]) for i in range(3*size)]
        values = np.random.default_rng(3).uniform(.1, .8, (len(rows), 3))
        origins = list(valid_origins(rows))
        first = evaluate_calendar(values, rows, origins)
        changed = values.copy()
        targets = [i+HORIZON for i in origins if rows[i]['split'] == 'test']
        changed[targets] = [0, 10, 20]
        second = evaluate_calendar(changed, rows, origins)
        self.assertEqual(first['selected_on_validation'], second['selected_on_validation'])
        for method in first['candidates']:
            self.assertEqual(first['candidates'][method]['train'], second['candidates'][method]['train'])
            self.assertEqual(first['candidates'][method]['validation'], second['candidates'][method]['validation'])
            self.assertEqual(first['candidates'][method]['test']['recommendation_counts'],
                             second['candidates'][method]['test']['recommendation_counts'])


if __name__ == '__main__':
    unittest.main()
