"""Filter settings must survive preparation and offline inference without leakage."""
import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from history_windows import HistoryWindows
from filter_experiment.methods import Views
from filter_search.experiment import ALPHAS,features_for_prediction,eligible


class SearchChecks(unittest.TestCase):
    def test_all_grid_settings_match_live_filter(self):
        x=np.random.default_rng(42).uniform(0,5,(1600,3)).astype(np.float32)
        history=HistoryWindows(x,[1599],1536)
        for alpha in ALPHAS:
            with self.subTest(alpha=alpha):
                np.testing.assert_allclose(Views(history,'ema',alpha=alpha)[0],features_for_prediction(history[0],alpha),rtol=1e-6,atol=1e-6)

    def test_identity_control_is_exact_duplicate_and_parent_is_raw(self):
        x=np.random.default_rng(42).random((100,3)).astype(np.float32)
        np.testing.assert_array_equal(features_for_prediction(x,1),np.concatenate((x,x),axis=-1))
        np.testing.assert_array_equal(features_for_prediction(x,None),x)

    def test_future_changes_do_not_change_any_grid_prefix(self):
        x=np.ones((100,3),dtype=np.float32);y=x.copy();y[60:]=100
        for alpha in ALPHAS:
            np.testing.assert_array_equal(features_for_prediction(x,alpha)[:60],features_for_prediction(y,alpha)[:60])

    def test_error_guard_requires_both_mae_and_regret(self):
        base=dict(mean_mae_seconds=5.,mean_extra_delay_minutes=.04)
        self.assertTrue(eligible(base,base))
        self.assertFalse(eligible(dict(mean_mae_seconds=5.6,mean_extra_delay_minutes=.04),base))
        self.assertFalse(eligible(dict(mean_mae_seconds=5.,mean_extra_delay_minutes=.045),base))


if __name__=='__main__':
    unittest.main()
