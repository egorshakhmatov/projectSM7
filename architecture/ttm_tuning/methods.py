"""Calendar interactions and a tie-aware route loss; forecasts remain three delays."""
import torch
from torch import nn
from ttm.calendar_features import CalendarForecaster, FEATURES

INTERACTION_FEATURES = (
    *(f'{FEATURES[h]}*{FEATURES[d]}' for h in range(25, 33) for d in range(33, 40)),
    *(f'{FEATURES[h]}*{FEATURES[s]}' for h in range(25, 33) for s in range(21, 25)),
)


def expand_calendar(calendar):
    if calendar.ndim != 2 or calendar.shape[1] != len(FEATURES):
        raise ValueError('Expected the 45 known target-date calendar features.')
    hour = calendar[:, 25:33]
    weekday = (hour[:, :, None] * calendar[:, None, 33:40]).flatten(1)
    season = (hour[:, :, None] * calendar[:, None, 21:25]).flatten(1)
    return torch.cat((calendar, weekday, season), dim=1)


class InteractionForecaster(CalendarForecaster):
    """The native TTM and its direct forecast head retain their original structure."""
    def __init__(self, backbone):
        super().__init__(backbone, linear=True)
        self.calendar = nn.Sequential(nn.Linear(len(FEATURES) + len(INTERACTION_FEATURES), 3))
        nn.init.zeros_(self.calendar[0].weight)
        nn.init.zeros_(self.calendar[0].bias)

    def adjust(self, base, calendar):
        if len(calendar) != len(base):
            raise ValueError('Each history needs its target-date calendar.')
        return (base + self.calendar(expand_calendar(calendar))).clamp_min(0)

    @classmethod
    def from_standard(cls, model):
        """Zero added columns make initial forecasts exactly the previous forecasts."""
        result = cls(model.backbone)
        with torch.no_grad():
            result.calendar[0].weight[:, :len(FEATURES)].copy_(model.calendar[0].weight)
            result.calendar[0].bias.copy_(model.calendar[0].bias)
        return result


def delay_and_choice_loss(prediction, actual, *, choice_weight=0.02, temperature=0.10):
    """MSE (min²) plus weighted CE of -delay/temperature; accept every actual minimum."""
    if choice_weight < 0 or temperature <= 0:
        raise ValueError('Invalid choice-loss parameters.')
    prediction, actual = prediction.float(), actual.float()
    mse = (prediction - actual).square().mean()
    best = actual == actual.min(dim=1, keepdim=True).values
    target = best.to(prediction.dtype) / best.sum(dim=1, keepdim=True)
    choice = -(target * torch.log_softmax(-prediction / temperature, dim=1)).sum(dim=1).mean()
    return mse + choice_weight * choice


def selection_key(result):
    """Validation only: accuracy first, then regret, then numeric forecast error."""
    return (result['correct_choice_rate'], -result['mean_extra_delay_minutes'], -result['mse'])
