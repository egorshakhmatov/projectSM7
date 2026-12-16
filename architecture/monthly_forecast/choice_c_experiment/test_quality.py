"""Check tail delay units/grouping, partial external facts and the C objective."""
import csv
import json
from pathlib import Path
import tempfile
import tkinter as tk
import unittest
from unittest.mock import patch
import numpy as np
import torch
import pipeline as p
from monthly_forecast.data import H,STEP
from monthly_forecast.facts import import_facts,matched
from monthly_forecast.runtime import loss,sha
from monthly_forecast.ui import open_month
from .experiment import eligible


def fixture(directory):
    origin=p.parse_time('2025-01-01T00:00:00-06:00')
    path=directory/'forecast.csv'
    with path.open('w',newline='',encoding='utf-8') as stream:
        writer=csv.writer(stream);writer.writerow(['timestamp','predicted_A','predicted_B','predicted_C','recommended_direction'])
        for i in range(H):
            d=i%3;value=[1.,1.,1.];value[d]=0.
            writer.writerow([(origin+STEP*(i+1)).isoformat(),*value,'ABC'[d]])
    p.atomic_json(directory/'metadata.json',dict(steps=H,step_minutes=15,units='minutes',forecast_id='test',
        model_name='gru',model_run_id='fixture',forecast_origin=origin.isoformat(),csv_sha256=sha(path)))
    return origin


class QualityChecks(unittest.TestCase):
    def test_p95_includes_correct_zero_delays_and_groups_by_recommendation(self):
        actual=np.array([[0,0,30],[1,0,30],[2,0,30],[20,0,30],[0,0,30],[0,10,30]])/60
        pred=np.array([[0,1,2]]*4+[[1,0,2]]*2)
        result=p.metrics(actual,pred)['by_direction']
        self.assertAlmostEqual(result['A']['p95_extra_delay_minutes']*60,17.3)
        self.assertAlmostEqual(result['B']['p95_extra_delay_minutes']*60,9.5)
        self.assertIsNone(result['C']['p95_extra_delay_minutes'])
        self.assertEqual(result['A']['selected_examples'],4)

    def test_partial_facts_p95_excludes_missing_dates_and_updates_with_upload(self):
        with tempfile.TemporaryDirectory() as folder:
            directory=Path(folder);origin=fixture(directory);digest=sha(directory/'forecast.csv')
            self.assertIsNone(matched(directory)[5])
            path=directory/'input.csv'
            def write(steps):
                with path.open('w',newline='') as stream:
                    writer=csv.writer(stream);writer.writerow(['timestamp','delay_A','delay_B','delay_C'])
                    for step in steps:writer.writerow([(origin+STEP*step).isoformat(),0,1,2])
            write([1,4]);import_facts(directory,path)
            result=matched(directory)[5]['by_direction']
            self.assertEqual(result['A']['p95_extra_delay_minutes'],0)
            self.assertIsNone(result['C']['p95_extra_delay_minutes'])
            write([2,3]);import_facts(directory,path)
            result=matched(directory)[5]['by_direction']
            self.assertEqual(result['B']['p95_extra_delay_minutes'],1)
            self.assertEqual(result['C']['p95_extra_delay_minutes'],2)
            self.assertEqual(matched(directory)[4].sum(),4)
            self.assertEqual(sha(directory/'forecast.csv'),digest)

    def test_test_table_displays_p95_in_seconds_and_missing_direction_as_dash(self):
        from gui import evaluation_rows
        stats=p.metrics([[0,1,2],[0,2,3]],[[1,0,2],[1,0,2]])
        rows=evaluation_rows({'gru':stats})
        self.assertEqual(rows[-3][1],'—')
        self.assertEqual(rows[-2][1],'117,00')
        self.assertEqual(rows[-1][1],'—')

    def test_actual_month_summary_has_unknown_and_uploaded_percentiles(self):
        with tempfile.TemporaryDirectory() as folder:
            directory=Path(folder);origin=fixture(directory)
            root=tk.Tk();root.withdraw();top_level=tk.Toplevel
            def hidden(parent):
                window=top_level(parent);window.withdraw();return window
            try:
                with patch('monthly_forecast.ui.tk.Toplevel',side_effect=hidden):
                    window=open_month(root,directory)
                    rows=[window.quality_summary_table.item(i,'values') for i in window.quality_summary_table.get_children()]
                    self.assertEqual(rows[0],('A','0','—','—'));window.destroy()
                    source=directory/'input.csv'
                    source.write_text('timestamp,delay_A,delay_B,delay_C\n'+(origin+STEP*3).isoformat()+',0,1,2\n')
                    import_facts(directory,source);window=open_month(root,directory)
                    rows=[window.quality_summary_table.item(i,'values') for i in window.quality_summary_table.get_children()]
                    self.assertEqual(rows[2],('C','1','120.000','120.000'))
                    self.assertEqual(rows[0][3],'—')
                    self.assertEqual(len(window.forecast_table.get_children()),H)
            finally:
                root.destroy()

    def test_weight_changes_choice_gradient_without_reweighting_mse_and_accepts_ties(self):
        actual=torch.tensor([[[0.,1.,2.],[2.,1.,0.],[0.,0.,0.]]])
        predicted=torch.tensor([[[.4,.4,.4],[.4,.4,.4],[.4,.4,.4]]],requires_grad=True)
        a=actual.reshape(-1,3);v=predicted.reshape(-1,3)
        target=(a==a.min(1,keepdim=True).values).float();target/=target.sum(1,keepdim=True)
        ordinary=(v-a).square().mean()-.02*(target*torch.log_softmax(-v/.1,1)).sum(1).mean()
        self.assertTrue(torch.allclose(loss(predicted,actual,1),ordinary))
        grad1=torch.autograd.grad(loss(predicted,actual,1),predicted)[0]
        grad3=torch.autograd.grad(loss(predicted,actual,3),predicted)[0]
        self.assertGreater(float(grad3[0,1,2]),float(grad1[0,1,2]))
        self.assertTrue(torch.isfinite(loss(predicted,actual,3)))

    def test_candidate_cannot_trade_overall_validation_accuracy_for_c_recall(self):
        baseline=dict(correct_choice_rate=.66,c_strict_recall=.32,mean_extra_delay_minutes=.03,mean_mae_seconds=6)
        candidate={**baseline,'correct_choice_rate':.659,'c_strict_recall':.5}
        self.assertFalse(eligible(candidate,baseline))
        self.assertTrue(eligible({**candidate,'correct_choice_rate':.661},baseline))
        self.assertFalse(eligible({**candidate,'correct_choice_rate':.661,'mean_extra_delay_minutes':.04},baseline))


if __name__=='__main__':unittest.main()
