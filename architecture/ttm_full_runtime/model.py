"""The validated identity control accepts the original three histories, with no filter."""
import torch
from torch import nn
from ttm.long_history import LongHistoryTTM
from ttm.calendar_features import CalendarForecaster,FEATURES


def expand_calendar(calendar):
    if calendar.ndim!=2 or calendar.shape[1]!=len(FEATURES):
        raise ValueError('Ожидаются 45 известных календарных признаков.')
    hour=calendar[:,25:33]
    weekday=(hour[:,:,None]*calendar[:,None,33:40]).flatten(1)
    season=(hour[:,:,None]*calendar[:,None,21:25]).flatten(1)
    return torch.cat((calendar,weekday,season),dim=1)


class RawViewsTTM(LongHistoryTTM):
    """Two identical raw views, shared IBM weights, two readouts. No EMA or padding.

    Training uses independent dropout for both views. At inference dropout is
    disabled: reuse the same encoded history instead of calculating it twice.
    """
    def __init__(self,spec,*,pretrained=True):
        super().__init__(spec,pretrained=pretrained)
        self.aux_head=nn.Linear(self.head.in_features+2,1)
        nn.init.zeros_(self.aux_head.weight);nn.init.zeros_(self.aux_head.bias)

    def encode(self,history):
        if self.training:
            encoded=super().encode(torch.cat((history,history),dim=0))
            raw,second=encoded.chunk(2,dim=0)
        else:
            raw=second=super().encode(history)
        return torch.cat((raw,second),dim=-1)

    def forecast_encoded(self,encoded):
        raw,second=encoded.chunk(2,dim=-1)
        return (super().forecast_encoded(raw)+self.aux_head(second).squeeze(-1)).clamp_min(0)


class FullForecaster(CalendarForecaster):
    def __init__(self,backbone):
        super().__init__(backbone,linear=True)
        self.calendar=nn.Sequential(nn.Linear(133,3))
        nn.init.zeros_(self.calendar[0].weight);nn.init.zeros_(self.calendar[0].bias)

    def adjust(self,base,calendar):
        if len(calendar)!=len(base):
            raise ValueError('Для каждого окна нужен календарь целевого времени.')
        return (base+self.calendar(expand_calendar(calendar))).clamp_min(0)


def convert_state(state):
    """Import the measured raw/raw control or the pinned single-readout parent."""
    converted={k.replace('backbone.smooth_head.','backbone.aux_head.'):v for k,v in state.items()}
    weight=converted.get('calendar.0.weight')
    if weight is not None and weight.shape==(3,45):
        expanded=weight.new_zeros((3,133));expanded[:,:45]=weight
        converted['calendar.0.weight']=expanded
    return converted
