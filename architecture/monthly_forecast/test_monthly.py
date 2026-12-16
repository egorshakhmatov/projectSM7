import csv
from datetime import datetime,timedelta
from pathlib import Path
import tempfile
import json
import unittest
import numpy as np
import torch
import pipeline as p
from .data import H,STEP,load_external,future_features,MonthData,seasonal
from .models import create
from .facts import import_facts,matched
from .runtime import sha


class MonthChecks(unittest.TestCase):
    def test_external_rejects_bad_time_value_schema_and_flags(self):
        cases=[('timestamp,delay_A,delay_B,delay_C\n2025-01-01T00:01:00-06:00,1,2,3\n'),
               ('timestamp,delay_A,delay_B,delay_C\n2025-01-01T00:15:00,1,2,3\n'),
               ('timestamp,delay_A,delay_B,delay_C\n2025-01-01T00:15:00-06:00,-1,2,3\n'),
               ('timestamp,delay_A,delay_B,delay_C\n2025-01-01T00:15:00-06:00,nan,2,3\n'),
               ('timestamp,delay_A,delay_B,delay_C\n2025-01-01T00:15:00-06:00,1e100,2,3\n'),
               ('timestamp,delay_A,delay_B,delay_C,is_holiday,is_weekend\n2025-01-01T00:15:00-06:00,1,2,3,0,0\n')]
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'input.csv'
            for content in cases:
                path.write_text(content)
                with self.assertRaises(ValueError): load_external(path)

    def test_partial_month_grid_window_and_complete_length(self):
        origin=p.parse_time('2025-01-01T00:00:00-06:00')
        content='timestamp,delay_A,delay_B,delay_C\n'+''.join(f'{(origin+STEP*h).isoformat()},1,2,3\n' for h in (1,3))
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'facts.csv';path.write_text(content)
            times,y=load_external(path,origin=origin,partial=True)
            self.assertEqual(len(times),2)
            with self.assertRaises(ValueError): load_external(path,origin=origin)
            with self.assertRaises(ValueError): load_external(path,origin=origin,partial=True,require_month=True)
            with self.assertRaises(ValueError): load_external(path,origin=origin+STEP,partial=True)

    def test_month_targets_do_not_cross_split_and_use_whole_future(self):
        rows=p.load_data();dataset=MonthData(rows,'validation',1536)
        x,y,c=dataset[0];i=dataset.origins[0]
        self.assertEqual(tuple(y.shape),(2880,3));self.assertEqual(tuple(c.shape),(2880,133))
        self.assertEqual(rows[i-1535]['split'],rows[i+H]['split'])
        np.testing.assert_allclose(x[-1],dataset.truth[i],rtol=1e-6)
        np.testing.assert_allclose(y[0],dataset.truth[i+1],rtol=1e-6)
        np.testing.assert_allclose(y[-1],dataset.truth[i+H],rtol=1e-6)
        expected=dataset.times[i+H]
        dates,_=future_features(dataset.times[i]);self.assertEqual(dates[-1],expected)
        baseline=seasonal(dataset.truth,i)
        self.assertEqual(len(baseline),H)
        np.testing.assert_array_equal(baseline[:672],baseline[672:1344])

    def test_every_neural_network_outputs_full_month_and_trains(self):
        torch.set_num_threads(2)
        _,c=future_features(p.parse_time('2025-01-01T00:00:00-06:00'))
        for name in ('gru','ttm_r2_linear','ttm_r2_full'):
            model=create(name);x=torch.ones(1,model.window,3)*.2
            y=model(x,c[None]);self.assertEqual(tuple(y.shape),(1,H,3));self.assertTrue(torch.isfinite(y).all())
            y.square().mean().backward()
            self.assertIsNotNone(model.context.weight.grad)
            if name=='ttm_r2_linear': self.assertFalse(any(v.requires_grad for v in model.backbone.parameters()))
            if name=='ttm_r2_full': self.assertTrue(all(v.requires_grad for v in model.backbone.parameters()))

    def test_arima_returns_each_recursive_step(self):
        model=create('arima');model.coefficients[:,1]=.9
        x=torch.ones(2,52,3,dtype=torch.float64)
        y=model(x);self.assertEqual(tuple(y.shape),(2,H,3))
        np.testing.assert_allclose(y[0,:10,0],.9**np.arange(1,11),rtol=1e-12)

    def test_import_idempotence_conflict_atomicity_coverage_and_forecast_immutability(self):
        origin=p.parse_time('2025-01-01T00:00:00-06:00')
        with tempfile.TemporaryDirectory() as folder:
            directory=Path(folder);forecast=directory/'forecast.csv'
            with forecast.open('w',newline='') as stream:
                writer=csv.writer(stream);writer.writerow(['timestamp','predicted_A','predicted_B','predicted_C','recommended_direction'])
                for h in range(H):writer.writerow([(origin+STEP*(h+1)).isoformat(),.1,.2,.3,'A'])
            meta=dict(steps=H,step_minutes=15,units='minutes',forecast_id='test',model_name='gru',model_run_id='fixture',
                      forecast_origin=origin.isoformat(),csv_sha256=sha(forecast))
            (directory/'metadata.json').write_text(json.dumps(meta))
            digest=sha(forecast)
            actual=directory/'external.csv'
            def write(count,conflict=False):
                with actual.open('w',newline='') as stream:
                    writer=csv.writer(stream);writer.writerow(['timestamp','delay_A','delay_B','delay_C'])
                    for h in range(count):writer.writerow([(origin+STEP*(h+1)).isoformat(),1 if conflict and h==0 else .2,.1,.3])
            write(96);self.assertEqual(import_facts(directory,actual)['received'],96)
            before=sha(directory/'facts.json')
            self.assertEqual(import_facts(directory,actual)['added'],0)
            self.assertEqual(matched(directory)[4].sum(),96)
            write(97,True)
            with self.assertRaises(ValueError):import_facts(directory,actual)
            self.assertEqual(sha(directory/'facts.json'),before)
            write(H);self.assertEqual(import_facts(directory,actual,complete=True)['received'],H)
            self.assertEqual(matched(directory)[5]['correct_choice_rate'],0)
            self.assertEqual(sha(forecast),digest)


if __name__=='__main__': unittest.main()
