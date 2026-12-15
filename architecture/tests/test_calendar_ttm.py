"""Calendar inputs must be identical for training, batch evaluation and live forecasts."""
import sys
import unittest
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pipeline
from model import TTM_NAMES
from forecast_contract import MODEL_WINDOWS
from ttm.calendar_features import FEATURES, calendar_tensor, features, is_holiday


def fields(t):
    return dict(zip(FEATURES, features(t), strict=True))


class CalendarChecks(unittest.TestCase):
    def test_civil_clock_tracks_both_dst_transitions_without_changing_horizon(self):
        import math
        for target,hour,minute,dst in (
            ('2024-03-10T01:45:00-06:00',1,45,0),
            ('2024-03-10T02:00:00-06:00',3,0,1),
            ('2024-11-03T00:45:00-06:00',1,45,1),
            ('2024-11-03T01:00:00-06:00',1,0,0),
        ):
            origin=datetime.fromisoformat(target)-timedelta(days=30)
            x=fields(origin)
            self.assertEqual(x['civil_is_dst'],dst)
            phase=math.tau*(hour*60+minute)/1440
            self.assertAlmostEqual(x['civil_day_1_sin'],math.sin(phase))
            self.assertAlmostEqual(x['civil_day_1_cos'],math.cos(phase))

    def test_calendar_matches_every_dataset_day(self):
        rows = pipeline.load_data()
        for row in rows:
            day = datetime.fromisoformat(row['timestamp']).date()
            self.assertEqual(int(is_holiday(day)), int(row['is_holiday']))
            self.assertEqual(int(day.weekday() >= 5), int(row['is_weekend']))

    def test_target_rolls_over_to_correct_local_day(self):
        local = fields('2024-12-02T00:15:00-06:00')
        self.assertEqual(local, fields('2024-12-02T06:15:00Z'))
        self.assertEqual([local[k] for k in ('holiday', 'wed', 'winter', 'weekend')], [1, 1, 1, 0])
        self.assertEqual(fields('2024-12-01T23:45:00-06:00')['holiday_tomorrow'], 1)
        self.assertEqual(fields('2024-12-03T10:00:00-06:00')['holiday_yesterday'], 1)
        self.assertEqual(fields('2025-06-05T00:45:00-06:00')['sat'], 1)
        self.assertEqual(fields('2025-06-05T00:45:00-06:00')['weekend'], 1)
        self.assertEqual(fields('2025-06-05T00:45:00-06:00')['holiday'], 0)
        with self.assertRaises(ValueError):
            features('2025-01-01T00:00:00')

    def test_season_boundaries_and_quarter_hours(self):
        for month, name in [(3,'spring'), (6,'summer'), (9,'autumn'), (12,'winter')]:
            t = datetime.fromisoformat(f'2024-{month:02d}-01T00:00:00-06:00')
            sample = fields(t - timedelta(days=30))
            self.assertEqual(sample[name], 1)
            self.assertAlmostEqual(sample['day_1_cos'], 1)
            self.assertGreater(fields(t - timedelta(days=30) + timedelta(minutes=15))['day_1_sin'], 0)
        self.assertTrue(np.isfinite(features('2024-02-29T22:15:00-06:00')).all())

    def test_calendar_contract_matches_across_neural_models(self):
        gru = pipeline.configuration('gru')
        self.assertEqual(len(gru['input']['calendar']['features']), 45)
        for name in TTM_NAMES:
            self.assertEqual(gru['input']['calendar'], pipeline.configuration(name)['input']['calendar'])
            self.assertEqual(pipeline.configuration(name)['input']['window_size'], MODEL_WINDOWS[name])
        self.assertNotIn('calendar', pipeline.configuration('arima')['input'])
        gru['input']['calendar']['features'].clear()
        self.assertEqual(len(pipeline.configuration('gru')['input']['calendar']['features']), 45)
        self.assertEqual(sum(p.numel() for p in pipeline.create_forecaster('gru').parameters()), 8505)

    def test_initial_forecast_and_calendar_gradients(self):
        times = ['2025-07-04T08:15:00-06:00', '2025-01-02T18:15:00-06:00']
        x = torch.linspace(.1, .6, 52).reshape(1,52,1).expand(2,52,3)
        for name in ('gru', *TTM_NAMES):
            x = torch.linspace(.1, .6, MODEL_WINDOWS[name]).reshape(1, MODEL_WINDOWS[name], 1).expand(2, MODEL_WINDOWS[name], 3)
            model = pipeline.create_forecaster(name,pretrained=False).eval()
            prediction = model(x, calendar_tensor(times))
            torch.testing.assert_close(prediction, model.backbone(x))
            prediction.sum().backward()
            self.assertGreater(model.calendar[-1].weight.grad.abs().sum().item(), 0)
            output = model.backbone.output if name == 'gru' else model.backbone.head
            self.assertGreater(output.weight.grad.abs().sum().item(), 0)
            with self.assertRaises(ValueError):
                pipeline.forecast_array(model, x.numpy())
            with self.assertRaises(ValueError):
                pipeline.forecast_array(model, x.numpy(), origins=times[:1])

    def test_real_weights_use_calendar_and_match_history_only_prediction(self):
        x, y, times = pipeline.load_split('test', include_origins=True)
        path = pipeline.ROOT / 'examples' / 'history.csv'
        history, origin = pipeline.read_history(path)
        np.testing.assert_allclose(history, x[0])
        self.assertEqual(origin.isoformat(), times[0])
        self.assertEqual(len(times), len(y))
        for name in ('gru', *TTM_NAMES):
            history, origin = pipeline.read_history(path, window_size=MODEL_WINDOWS[name])
            model, _ = pipeline.load_model(model_name=name)
            forecasts = pipeline.forecast_array(model, [history]*2, batch_size=1,
                                                origins=[origin, origin + timedelta(hours=8)])
            self.assertFalse(np.allclose(forecasts[0], forecasts[1]))
            single = pipeline.predict(path, model_name=name)
            np.testing.assert_allclose(single['predicted_delays_minutes'], forecasts[0], atol=1e-6)
            self.assertEqual(single['target_time'], (origin + timedelta(days=30)).isoformat())
