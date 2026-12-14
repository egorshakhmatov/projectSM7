"""Behavioral checks for training isolation, artifacts, metrics and history inputs."""
import csv
import hashlib
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import pipeline as p
from ttm.calendar_features import calendar_tensor


class PipelineChecks(unittest.TestCase):
    def history(self, path, count=52, gap=False):
        start = datetime(2025, 1, 1, tzinfo=timezone.utc)
        rows = [dict(timestamp=(start+timedelta(minutes=15*(i+(1 if gap and i==7 else 0)))).isoformat(), delay_A=1, delay_B=2, delay_C=3) for i in range(count)]
        with path.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=['timestamp', 'delay_A', 'delay_B', 'delay_C'])
            writer.writeheader()
            writer.writerows(rows)
        return rows

    def metadata(self):
        config = p.configuration()
        return dict(artifact_version=1, input=config['input'], model=config['model'], run_id='test')

    def test_provenance_hash_accepts_only_line_ending_conversion(self):
        content=b'{"source": "synthetic"}\n'
        digest=hashlib.sha256(content.replace(b'\n',b'\r\n')).hexdigest()
        self.assertTrue(p.text_digest_matches(digest,content))
        self.assertFalse(p.text_digest_matches(digest,content.replace(b'synthetic',b'observed_proxy')))

    def test_program_can_record_version_without_git_installed(self):
        with patch.object(p.subprocess,'run',side_effect=FileNotFoundError):
            self.assertIsNone(p.code_version()['commit'])

    def test_metrics_actual_ties_and_first_predicted_minimum(self):
        actual = [[1,1,3], [3,2,1]]
        forecast = [[2,0,4], [0,0,4]]
        result = p.metrics(actual, forecast)
        self.assertEqual(result['correct_choice_rate'], .5)
        self.assertEqual(result['mean_extra_delay_minutes'], 1)
        self.assertEqual(result['mae_minutes'], {'A':2., 'B':1.5, 'C':2.})

    def test_metrics_reject_nonfinite(self):
        with self.assertRaises(ValueError):
            p.metrics([[1,2,3]], [[1,float('nan'),3]])

    def test_history_does_not_need_future_and_ignores_future_values(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'history.csv'
            rows = self.history(path, 53)
            with path.open('a', encoding='utf-8') as stream:
                stream.write('2025-01-01T13:15:00+00:00,nan,-5,garbage\n')
            x, at = p.read_history(path, rows[51]['timestamp'])
            self.assertEqual(x.shape, (52,3))
            self.assertEqual(at.isoformat(), rows[51]['timestamp'])

    def test_history_rejects_short_gapped_and_missing_origin(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'history.csv'
            self.history(path,7)
            with self.assertRaises(ValueError): p.read_history(path)
            self.history(path,52,gap=True)
            with self.assertRaises(ValueError): p.read_history(path)
            self.history(path)
            with self.assertRaises(ValueError): p.read_history(path,'2025-01-01T01:46:00+00:00')
            with self.assertRaises(ValueError): p.parse_time('2025-01-01T01:45:00')

    def test_artifact_roundtrip_and_corruption(self):
        with tempfile.TemporaryDirectory() as folder:
            model = p.create_forecaster('gru').eval()
            p.save_model(model,self.metadata(),folder)
            restored, _ = p.load_model(folder)
            with torch.inference_mode():
                x = torch.zeros(1,52,3)
                calendar = calendar_tensor(['2025-01-01T08:30:00-06:00'])
                self.assertTrue(torch.equal(model(x, calendar),restored(x, calendar)))
            weights = Path(folder)/'best.pt'
            weights.write_bytes(weights.read_bytes()+b'changed')
            with self.assertRaises(ValueError): p.load_model(folder)

    def test_artifact_rejects_wrong_feature_order(self):
        with tempfile.TemporaryDirectory() as folder:
            metadata = self.metadata()
            metadata['input']['feature_names'].reverse()
            p.save_model(p.create_forecaster('gru'),metadata,folder)
            with self.assertRaises(ValueError): p.load_model(folder)

    def test_prediction_output_and_input_preservation(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            p.save_model(p.create_forecaster('gru'),self.metadata(),directory)
            history = directory/'history.csv'
            self.history(history)
            original = history.read_bytes()
            result = p.predict(history,model_directory=directory,output_path=directory/'forecast.json')
            self.assertEqual(result['target_time'],'2025-01-31T06:45:00-06:00')
            self.assertEqual(len(result['predicted_delays_minutes']),3)
            np.testing.assert_allclose(result['predicted_delays_seconds'],np.array(result['predicted_delays_minutes'])*60)
            self.assertIn(result['selected_light'],'ABC')
            self.assertEqual(history.read_bytes(),original)
            with self.assertRaises(ValueError): p.predict(history,model_directory=directory,output_path=history)

    def test_cancelled_training_keeps_published_weights(self):
        tiny = ([[[.1,.2,.3]]*52], [[.2,.3,.4]], ['2025-01-01T08:00:00-06:00'])
        cancel = threading.Event()
        cancel.set()
        with tempfile.TemporaryDirectory() as folder, patch.object(p,'load_split',return_value=tiny):
            p.save_model(p.create_forecaster('gru'),self.metadata(),folder)
            before=(Path(folder)/'best.pt').read_bytes()
            with self.assertRaises(ValueError):
                p.train(cancel=cancel,output_directory=folder)
            self.assertEqual((Path(folder)/'best.pt').read_bytes(),before)

    def test_training_never_requests_test_and_weights_select_validation(self):
        tiny = ([[[.1,.2,.3]]*52]*3, [[.2,.3,.4]]*3, ['2025-01-01T08:00:00-06:00']*3)
        settings = p.configuration()
        settings['training']['max_epochs']=3
        losses = iter([.8,.4,.7,.5,.6,.4])
        with tempfile.TemporaryDirectory() as folder, patch.object(p,'configuration',return_value=settings), patch.object(p,'load_split',return_value=tiny) as loader, patch.object(p,'mean_loss',side_effect=lambda *args: next(losses)), patch('plotting.save_learning_curve',return_value=Path(folder)/'curve.png'):
            result = p.train(output_directory=folder)
            self.assertEqual([call.args[0] for call in loader.call_args_list],['train','validation'])
            self.assertEqual(result['best_epoch'],1)
            self.assertFalse(result['test_used_for_selection'])


if __name__ == '__main__':
    unittest.main()
