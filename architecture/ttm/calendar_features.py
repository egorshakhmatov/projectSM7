"""Known calendar at t + 30 days, derived solely from the last observed timestamp."""
from calendar import isleap
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
import math
from zoneinfo import ZoneInfo

import torch
from torch import nn
from forecast_contract import HORIZON_MINUTES

ZONE = timezone(timedelta(hours=-6))
CIVIL_ZONE = ZoneInfo('America/Chicago')
FEATURES = (
    *(f'day_{k}_{part}' for k in range(1, 5) for part in ('sin', 'cos')),
    *('mon', 'tue', 'wed', 'thu', 'fri', 'sat', 'sun'),
    'weekend', 'holiday', 'holiday_yesterday', 'holiday_tomorrow',
    'year_sin', 'year_cos', 'winter', 'spring', 'summer', 'autumn',
    *(f'civil_day_{k}_{part}' for k in range(1, 5) for part in ('sin', 'cos')),
    *(f'civil_{name}' for name in ('mon', 'tue', 'wed', 'thu', 'fri', 'sat', 'sun')),
    'civil_weekend', 'civil_holiday', 'civil_holiday_yesterday', 'civil_holiday_tomorrow', 'civil_is_dst',
)
CALENDAR = dict(version=3, timezone='UTC-06:00', civil_timezone='America/Chicago', horizon_minutes=HORIZON_MINUTES,
                holidays='scenario_us_actual_dates', features=list(FEATURES), hidden=48)


@lru_cache(maxsize=32)
def holidays(year):
    """The scenario uses actual US holiday dates without substitute weekdays."""
    def nth(month, weekday, n):
        first = date(year, month, 1)
        return first + timedelta(days=(weekday-first.weekday()) % 7 + 7*(n-1))
    may_end = date(year, 5, 31)
    return frozenset({
        date(year, 1, 1), nth(1, 0, 3), nth(2, 0, 3),
        may_end - timedelta(days=may_end.weekday()), date(year, 6, 19),
        date(year, 7, 4), nth(9, 0, 1), nth(10, 0, 2), date(year, 11, 11),
        nth(11, 3, 4), date(year, 12, 25),
    })


def is_holiday(day):
    return day in holidays(day.year)


def features(origin):
    if isinstance(origin, str):
        origin = datetime.fromisoformat(origin)
    if origin.utcoffset() is None:
        raise ValueError('Для календаря требуется время со смещением UTC.')
    target = origin.astimezone(ZONE) + timedelta(minutes=CALENDAR['horizon_minutes'])
    day = target.date()
    phase = math.tau * (target.hour * 60 + target.minute) / 1440
    year = math.tau * (day - date(day.year, 1, 1)).days / (366 if isleap(day.year) else 365)
    civil=target.astimezone(CIVIL_ZONE)
    civil_day=civil.date()
    civil_phase=math.tau*(civil.hour*60+civil.minute)/1440
    return [
        *(v for k in range(1, 5) for v in (math.sin(k*phase), math.cos(k*phase))),
        *(int(day.weekday() == i) for i in range(7)),
        int(day.weekday() >= 5), int(is_holiday(day)),
        int(is_holiday(day - timedelta(days=1))), int(is_holiday(day + timedelta(days=1))),
        math.sin(year), math.cos(year), *(int(day.month % 12 // 3 == i) for i in range(4)),
        *(v for k in range(1,5) for v in (math.sin(k*civil_phase),math.cos(k*civil_phase))),
        *(int(civil_day.weekday()==i) for i in range(7)),
        int(civil_day.weekday()>=5),int(is_holiday(civil_day)),
        int(is_holiday(civil_day-timedelta(days=1))),int(is_holiday(civil_day+timedelta(days=1))),
        int(bool(civil.dst())),
    ]


def calendar_tensor(origins):
    return torch.tensor([features(t) for t in origins], dtype=torch.float32)


class CalendarForecaster(nn.Module):
    """A time-dependent multiplier and offset per direction, trained with the backbone."""
    def __init__(self, backbone, *, linear=False):
        super().__init__()
        self.backbone = backbone
        self.linear = linear
        width = CALENDAR['hidden']
        self.calendar = nn.Sequential(nn.Linear(len(FEATURES), width), nn.GELU(),
                                      nn.Linear(width, width), nn.GELU(), nn.Linear(width, 6))
        if linear:
            self.calendar = nn.Sequential(nn.Linear(len(FEATURES), 3))
        # Start with exactly the original backbone forecasts for all calendar dates.
        nn.init.zeros_(self.calendar[-1].weight)
        nn.init.zeros_(self.calendar[-1].bias)

    def forward(self, history, calendar):
        return self.adjust(self.backbone(history), calendar)

    def forward_encoded(self, encoded, calendar):
        return self.adjust(self.backbone.forecast_encoded(encoded), calendar)

    def adjust(self, base, calendar):
        if calendar.shape != (len(base), len(FEATURES)):
            raise ValueError('Для каждого окна нужны календарные признаки.')
        if self.linear:
            return (base + self.calendar(calendar)).clamp_min(0)
        adjustment, offset = self.calendar(calendar).chunk(2, dim=-1)
        return (base * (1 + adjustment.tanh()) + offset).clamp_min(0)
