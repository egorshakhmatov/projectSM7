"""The second input view must be causal, preserve spikes and match live filtering."""
import sys
import unittest
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from history_windows import HistoryWindows
from model import TrafficGRU
from filter_experiment.methods import ema,Views,DualGRU,DualTTM


class FilterChecks(unittest.TestCase):
    def test_exact_step_response_and_real_initial_state(self):
        x=np.repeat(np.array([0.,0.,8.,0.])[:,None],3,axis=1)
        np.testing.assert_array_equal(ema(x)[:,0],[0,0,2,1.5])
        np.testing.assert_array_equal(ema(np.ones((5,3))*7),np.ones((5,3))*7)

    def test_future_changes_do_not_change_any_filtered_prefix(self):
        x=np.arange(60,dtype=float).reshape(20,3)
        y=x.copy();y[12:]=10000
        np.testing.assert_array_equal(ema(x)[:12],ema(y)[:12])

    def test_optimized_windows_match_independent_live_calculation(self):
        x=np.random.default_rng(42).uniform(0,5,(300,3)).astype(np.float32)
        history=HistoryWindows(x,[60,90,200,299],52)
        views=Views(history,'ema')
        for i in range(4):
            np.testing.assert_array_equal(views[i][:,:3],history[i])
            np.testing.assert_allclose(views[i][:,3:],ema(history[i]),rtol=1e-6,atol=1e-6)

    def test_data_before_window_is_removed_from_filter_state(self):
        x=np.ones((100,3),dtype=np.float32)
        y=x.copy();y[:40]=100000
        a=Views(HistoryWindows(x,[91],52),'ema')[0]
        b=Views(HistoryWindows(y,[91],52),'ema')[0]
        np.testing.assert_allclose(a,b,rtol=0,atol=1e-6)

    def test_raw_channel_keeps_accident_spike(self):
        x=np.ones((52,3),dtype=np.float32);x[25,1]=100
        y=Views(HistoryWindows(x,[51],52),'ema')[0]
        self.assertEqual(y[25,1],100)
        self.assertLess(y[25,4],100)
        self.assertGreater(y[26,4],1)

    def test_no_padding_and_no_negative_or_missing_inputs(self):
        with self.assertRaises(ValueError):
            HistoryWindows(np.ones((20,3)),[19],52)
        for bad in (np.full((2,3),np.nan),np.full((2,3),-1)):
            with self.assertRaises(ValueError):
                ema(bad)

    def test_six_input_gru_preserves_parent_before_training(self):
        torch.manual_seed(42)
        old=TrafficGRU().eval();new=DualGRU(old).eval()
        x=torch.rand(3,52,3)
        torch.testing.assert_close(old(x),new(torch.cat((x,x*.8),dim=-1)),atol=2e-7,rtol=1e-6)

    def test_dual_ttm_uses_smooth_branch_and_keeps_frozen_encoder(self):
        torch.set_num_threads(2)
        model=DualTTM('ttm_r2_linear').eval()
        x=torch.rand(1,1536,6)
        pred=model(x)
        pred.sum().backward()
        self.assertGreater(model.smooth_head.weight.grad.abs().sum().item(),0)
        self.assertTrue(all(p.grad is None for p in model.encoder.parameters()))
        self.assertTrue(all(p.grad is None for p in model.decoder.parameters()))


if __name__=='__main__':
    unittest.main()
