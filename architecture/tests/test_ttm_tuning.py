"""Route-aware loss and causal feature expansion have independent expected behavior."""
import sys
import unittest
from pathlib import Path
import torch
from torch import nn
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ttm.calendar_features import calendar_tensor, CalendarForecaster
from ttm_tuning.methods import expand_calendar, delay_and_choice_loss, InteractionForecaster, selection_key


class TuningChecks(unittest.TestCase):
    def test_loss_prefers_correct_choice_at_equal_mse(self):
        actual = torch.tensor([[.1, .2, .3]])
        correct = torch.tensor([[.1, .3, .2]])
        wrong = torch.tensor([[.2, .1, .3]])
        self.assertAlmostEqual(((correct-actual)**2).mean().item(), ((wrong-actual)**2).mean().item())
        self.assertLess(delay_and_choice_loss(correct, actual), delay_and_choice_loss(wrong, actual))

    def test_tied_best_directions_receive_symmetric_gradients(self):
        pred = torch.tensor([[.2, .2, .2]], requires_grad=True)
        delay_and_choice_loss(pred, torch.tensor([[.1, .1, .3]])).backward()
        self.assertAlmostEqual(pred.grad[0,0].item(), pred.grad[0,1].item())
        # Gradient descent lowers tied A/B and raises the worse C.
        self.assertLess(pred.grad[0,2].item(), 0)
        self.assertGreater(pred.grad[0,0].item(), 0)

    def test_no_choice_weight_is_exact_mse(self):
        x, y = torch.rand(7,3), torch.rand(7,3)
        torch.testing.assert_close(delay_and_choice_loss(x, y, choice_weight=0), nn.functional.mse_loss(x,y))

    def test_interactions_depend_only_on_known_calendar(self):
        c = calendar_tensor(['2025-01-03T08:00:00-06:00'])
        expanded = expand_calendar(c)
        self.assertEqual(expanded.shape, (1,133))
        torch.testing.assert_close(expanded[:, :45], c)
        torch.testing.assert_close(expanded[:,45:101].reshape(1,8,7).sum(2), c[:,25:33])
        torch.testing.assert_close(expanded[:,101:].reshape(1,8,4).sum(2), c[:,25:33])

    def test_interaction_initialization_preserves_predictions(self):
        class Dummy(nn.Module):
            def forward(self, history):
                return history[:, -1]
        old = CalendarForecaster(Dummy(), linear=True)
        with torch.no_grad():
            old.calendar[0].weight.uniform_(-.01,.01)
        x, c = torch.ones(2,7,3), calendar_tensor(['2025-01-01T00:00:00-06:00']*2)
        new = InteractionForecaster.from_standard(old)
        torch.testing.assert_close(new(x,c), old(x,c), rtol=0, atol=0)

    def test_selection_prioritizes_accuracy_then_regret(self):
        a = dict(correct_choice_rate=.7, mean_extra_delay_minutes=.04, mse=.1)
        b = dict(correct_choice_rate=.69, mean_extra_delay_minutes=.03, mse=.05)
        self.assertGreater(selection_key(a), selection_key(b))


if __name__ == '__main__':
    unittest.main()
