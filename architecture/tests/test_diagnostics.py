"""Saved-prediction diagnostics must measure differences and reject misaligned data."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from diagnostics import analyze_comparison


class SavedPredictionDiagnosticChecks(unittest.TestCase):
    def make_report(self,folder,misaligned=False):
        folder=Path(folder)
        for name in ('gru','ttm_r2_full'):
            fields=['forecast_origin','target_time','source',*[f'{prefix}_{d}' for prefix in ('actual','predicted','baseline') for d in 'ABC']]
            with (folder/f'{name}.csv').open('w',newline='',encoding='utf-8') as stream:
                writer=csv.DictWriter(stream,fieldnames=fields)
                writer.writeheader()
                for i,actual in enumerate(((1,2,3),(3,2,1))):
                    forecast=(2,1,0) if name=='ttm_r2_full' and i else (0,1,2)
                    row=dict(forecast_origin=str(i),target_time='different' if misaligned and name=='ttm_r2_full' and i else str(i+4),source='synthetic')
                    for prefix,values in (('actual',actual),('predicted',forecast),('baseline',actual)):
                        row.update({f'{prefix}_{d}':value for d,value in zip('ABC',values)})
                    writer.writerow(row)
        report=folder/'metrics.json'
        report.write_text(json.dumps(dict(comparison_id='sample',csv_sha256_lf='data',model_run_ids={'gru':'g','ttm_r2_full':'m'},prediction_files={'gru':'gru.csv','ttm_r2_full':'ttm_r2_full.csv'})),encoding='utf-8')
        return report

    def test_difference_agreement_constant_reference_and_undefined_correlation(self):
        with tempfile.TemporaryDirectory() as folder:
            report=self.make_report(folder)
            before=report.read_bytes()
            result=analyze_comparison(report)
            self.assertEqual(result['constant_direction_references']['C']['correct_choice_rate'],.5)
            self.assertEqual(result['constant_direction_references']['C']['mean_extra_delay_seconds'],60)
            self.assertEqual(result['pairwise'][0]['choice_agreement_rate'],.5)
            self.assertEqual(result['pairwise'][0]['mean_absolute_prediction_difference_seconds'],40)
            self.assertEqual(result['pairwise'][0]['exactly_equal_prediction_rows'],1)
            self.assertIsNone(result['seasonal_reference_to_target_correlation']['B'])
            self.assertEqual(before,report.read_bytes())

    def test_different_test_targets_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                analyze_comparison(self.make_report(folder,misaligned=True))


if __name__=='__main__':
    unittest.main()
