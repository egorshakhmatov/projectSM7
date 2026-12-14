"""Isolation, direction denominators, causality and artifact checks for model comparison."""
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
import comparison
import pipeline
from arima_training import fit_arima
from model import MODEL_NAMES, create_model, TrafficARIMA
from forecast_contract import HORIZON


class DirectionMetricChecks(unittest.TestCase):
    def test_conditional_denominators_ties_and_unselected_direction(self):
        result = pipeline.metrics([[1,1,3], [3,2,1]], [[2,0,4], [0,0,4]])
        a, b, c = (result['by_direction'][name] for name in 'ABC')
        self.assertEqual((a['selected_examples'], a['correct_choice_rate'], a['mean_extra_delay_minutes']), (1,0,2))
        self.assertEqual((b['selected_examples'], b['correct_choice_rate'], b['mean_extra_delay_minutes']), (1,1,0))
        self.assertEqual(c['selected_examples'], 0)
        self.assertIsNone(c['correct_choice_rate'])
        self.assertIsNone(c['mean_extra_delay_minutes'])
        self.assertEqual(c['mae_minutes'], 2)
        weighted = sum(item['selected_examples']*(item['correct_choice_rate'] or 0) for item in (a,b,c))/2
        self.assertEqual(weighted, result['correct_choice_rate'])


class ComparisonModelChecks(unittest.TestCase):
    def test_neural_shapes_gradients_and_nonnegative_outputs(self):
        for name in ('gru','ttm_full','ttm_mix'):
            with self.subTest(model=name):
                model = create_model(name)
                x = torch.rand(3,52,3)
                loss = model(x).square().mean()
                loss.backward()
                self.assertEqual(tuple(model(x[:1]).shape), (1,3))
                self.assertTrue(torch.all(model(x) >= 0))
                self.assertTrue(any(parameter.grad is not None and parameter.grad.abs().sum() > 0 for parameter in model.parameters()))

    def test_both_ttm_variants_update_all_stages(self):
        for name, count in [('ttm_full', 67561), ('ttm_mix', 68001)]:
            model = create_model(name)
            self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), count)
            x = torch.rand(4,52,3)
            optimizer = torch.optim.Adam(model.parameters(), lr=.0005)
            before = {k:v.clone() for k,v in model.named_parameters()}
            for _ in range(5):
                optimizer.zero_grad()
                model(x).square().mean().backward()
                optimizer.step()
            for k, v in model.named_parameters():
                self.assertFalse(torch.equal(before[k], v), k)
            model.eval()
            changed = x.clone()
            changed[:,0,0] += 2
            self.assertFalse(torch.equal(model(x), model(changed)))
            if name == 'ttm_full':
                torch.testing.assert_close(model(x)[:,1:], model(changed)[:,1:])
            else:
                self.assertFalse(torch.equal(model(x)[:,1:], model(changed)[:,1:]))
            with self.assertRaises(ValueError):
                model(x[:,1:])

    def test_new_zero_head_starts_both_ttm_at_local_mean(self):
        x = torch.rand(7,52,3)
        full = create_model('ttm_full').eval()
        mixed = create_model('ttm_mix').eval()
        torch.testing.assert_close(full(x), mixed(x))
        torch.testing.assert_close(full(x), x.mean(1))
        self.assertTrue(torch.count_nonzero(full.head.weight)==0)
        torch.testing.assert_close(full(x[:1]), full(x)[:1])

    def test_all_new_models_train_without_test_and_roundtrip(self):
        generator = np.random.default_rng(4)
        x = generator.uniform(.1,1,(12,52,3)).tolist()
        y = generator.uniform(.1,1,(12,3)).tolist()
        tiny = (x,y)
        original_configuration = pipeline.configuration
        def config(name='gru'):
            result = original_configuration(name)
            result['training']['max_epochs'] = 1
            return result
        for name in ('arima','ttm_full','ttm_mix'):
            with self.subTest(model=name), tempfile.TemporaryDirectory() as directory:
                times = ['2025-01-01T10:00:00-06:00'] * len(x)
                samples = tiny if name == 'arima' else (*tiny, times)
                with patch.object(pipeline,'configuration',side_effect=config), patch.object(pipeline,'load_split',return_value=samples) as loader:
                    summary = pipeline.train(output_directory=directory, model_name=name)
                self.assertEqual([call.args[0] for call in loader.call_args_list], ['train','validation'])
                self.assertFalse(summary['test_used_for_selection'])
                first, _ = pipeline.load_model(directory, name)
                second, _ = pipeline.load_model(directory, name)
                self.assertTrue(np.array_equal(pipeline.forecast_array(first,x,origins=times),
                                               pipeline.forecast_array(second,x,origins=times)))
                with self.assertRaises(ValueError):
                    pipeline.load_model(directory, 'gru')

    def test_arima_recovers_known_autoregression_and_forecasts_30_days(self):
        rng = np.random.default_rng(3)
        x = rng.uniform(0,3,(40,52,3))
        for index in range(1,52):
            x[:,index,:] = .2 + .7*x[:,index-1,:]
        target = x[:,-1,:].copy()
        for _ in range(HORIZON):
            target = .2 + .7*target
        model, selection = fit_arima(x,x,target,lambda message: None,None)
        self.assertEqual(len(selection['validation_candidates']),6)
        self.assertTrue(np.allclose(model(torch.tensor(x)).numpy(),target,atol=1e-10))

    def test_arima_companion_matches_recursive_forecast(self):
        x=torch.linspace(.1,.7,2*52*3,dtype=torch.float64).reshape(2,52,3)
        for p in (1,2,4):
            for d in (0,1):
                model=TrafficARIMA()
                model.order.copy_(torch.tensor([p,d]))
                model.coefficients[:,0]=.02
                model.coefficients[:,1:p+1]=.6/p
                state=x.diff(dim=1) if d else x.clone()
                level=x[:,-1,:].clone()
                for _ in range(57):
                    following=.02 + (.6/p*state[:,-p:,:]).sum(1)
                    state=torch.cat((state,following[:,None,:]),1)
                    level=level+following if d else following
                with patch('model.HORIZON',57):
                    torch.testing.assert_close(model(x),level.clamp_min(0),atol=1e-10,rtol=1e-10)

    def test_cancelled_arima_does_not_publish(self):
        cancel = threading.Event()
        cancel.set()
        tiny = ([[[.1,.2,.3]]*52]*6, [[.2,.3,.4]]*6)
        with tempfile.TemporaryDirectory() as folder, patch.object(pipeline,'load_split',return_value=tiny):
            marker = Path(folder)/'best.pt'
            marker.write_bytes(b'previous-model')
            with self.assertRaises(ValueError):
                pipeline.train(cancel=cancel,output_directory=folder,model_name='arima')
            self.assertEqual(marker.read_bytes(),b'previous-model')


class ComparisonProtocolChecks(unittest.TestCase):
    def report(self, name, baseline=None):
        stats = pipeline.metrics([[1,2,3]],[[1,2,3]])
        return dict(csv_sha256_lf='same-data',model_run_id=name,
                    groups={'all': {name:stats,'baseline':baseline or stats}})

    def test_all_models_and_baseline_are_combined_in_stable_order(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(comparison,'load_model'), patch.object(comparison,'evaluate',side_effect=lambda **kw:self.report(kw['model_name'])) as evaluation:
            result = comparison.evaluate_comparison(output_directory=folder)
            self.assertEqual(list(result['groups']['all']), [*MODEL_NAMES,'baseline'])
            self.assertEqual([call.kwargs['model_name'] for call in evaluation.call_args_list],list(MODEL_NAMES))
            self.assertEqual(json.loads((Path(folder)/'metrics.json').read_text(encoding='utf-8')), result)

    def test_missing_model_stops_before_test_access(self):
        with patch.object(comparison,'load_model',side_effect=ValueError('Нет TTM')), patch.object(comparison,'evaluate') as evaluation:
            with self.assertRaises(ValueError):
                comparison.evaluate_comparison()
            evaluation.assert_not_called()

    def test_inconsistent_baseline_preserves_previous_comparison(self):
        wrong = pipeline.metrics([[1,2,3]],[[3,2,1]])
        with tempfile.TemporaryDirectory() as folder, patch.object(comparison,'load_model'), patch.object(comparison,'evaluate',side_effect=lambda **kw:self.report(kw['model_name'],wrong if kw['model_name']=='ttm_full' else None)):
            saved = Path(folder)/'metrics.json'
            saved.write_text('previous',encoding='utf-8')
            with self.assertRaises(ValueError):
                comparison.evaluate_comparison(output_directory=folder)
            self.assertEqual(saved.read_text(encoding='utf-8'), 'previous')


if __name__ == '__main__':
    unittest.main()
