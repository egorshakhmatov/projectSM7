"""Causal EMA and parallel raw/smooth views; no target or CSV modification."""
import copy
import numpy as np
import torch
from torch import nn
from model import MODEL_SPECS, TrafficARIMA
from ttm.long_history import LongHistoryTTM

ALPHA=.25


def ema(values,alpha=ALPHA):
    values=np.asarray(values,dtype=np.float64)
    if not 0<alpha<=1 or values.ndim!=2 or values.shape[1]!=3 or not len(values):
        raise ValueError('EMA requires nonempty [time,3] histories and 0 < alpha <= 1.')
    if not np.isfinite(values).all() or (values<0).any():
        raise ValueError('History must be finite and nonnegative.')
    out=np.empty_like(values)
    out[0]=values[0]
    for i in range(1,len(values)):
        out[i]=alpha*values[i]+(1-alpha)*out[i-1]
    return out


class Views:
    """Window-reset EMA, computed in O(window) from one causal prefix recurrence.

    Subtracting the decayed prefix state removes every observation before the
    requested window. Thus the first EMA value is the first actual input value.
    """
    def __init__(self,history,mode,alpha=ALPHA):
        if mode not in ('raw','duplicate','ema','smooth'):
            raise ValueError('Unknown history view.')
        self.history,self.mode,self.alpha=history,mode,alpha
        self.shape=(*history.shape[:2],3 if mode in ('raw','smooth') else 6)
        self.prefix=ema(history.values,alpha) if mode in ('ema','smooth') else None
        self.decay=(1-alpha)**np.arange(history.window,dtype=np.float64)

    def __len__(self):
        return len(self.history)

    def __getitem__(self,index):
        if not isinstance(index,(int,np.integer)):
            return np.stack([self[int(i)] for i in np.arange(len(self))[index]])
        raw=self.history[index]
        if self.mode=='raw':
            return raw
        if self.mode=='duplicate':
            return np.concatenate((raw,raw),axis=-1)
        end=int(self.history.origins[index])+1
        start=end-self.history.window
        smooth=self.prefix[start:end]+self.decay[:,None]*(raw[0].astype(float)-self.prefix[start])
        smooth=np.maximum(0,smooth).astype(np.float32)
        return smooth if self.mode=='smooth' else np.concatenate((raw,smooth),axis=-1)


class DualGRU(nn.Module):
    def __init__(self,original):
        super().__init__()
        self.gru=nn.GRU(6,32,num_layers=1,batch_first=True)
        self.output=copy.deepcopy(original.output)
        state=copy.deepcopy(original.gru.state_dict())
        state['weight_ih_l0']=torch.cat((state['weight_ih_l0'],torch.zeros_like(state['weight_ih_l0'])),dim=1)
        self.gru.load_state_dict(state,strict=True)

    def forward(self,history):
        if history.ndim!=3 or history.shape[1:]!=(52,6):
            raise ValueError('Expected real [batch,52,6] raw plus second-view inputs.')
        if not torch.isfinite(history).all() or (history<0).any():
            raise ValueError('Invalid history.')
        _,hidden=self.gru(history)
        return nn.functional.softplus(self.output(hidden[0]))


class DualTTM(LongHistoryTTM):
    """Shared IBM encoder for two views; a zero-initialized smooth correction head.

    Each IBM invocation still sees three roads. Both representations feed the
    final three forecasts; smooth channels are not discarded by channel-independent
    native layers. No separate IBM model or copied set of encoder weights is added.
    """
    def __init__(self,family,original=None):
        super().__init__(MODEL_SPECS[family],pretrained=False)
        if original is not None:
            self.load_state_dict(original.state_dict(),strict=True)
        self.smooth_head=nn.Linear(self.head.in_features+2,1)
        nn.init.zeros_(self.smooth_head.weight)
        nn.init.zeros_(self.smooth_head.bias)

    def encode(self,history):
        if history.ndim!=3 or history.shape[1:]!=(self.window_size,6):
            raise ValueError('Expected complete [batch,1536,6] raw plus second-view history.')
        raw,smooth=history.split(3,dim=-1)
        encoded=super().encode(torch.cat((raw,smooth),dim=0))
        a,b=encoded.chunk(2,dim=0)
        return torch.cat((a,b),dim=-1)

    def forecast_encoded(self,encoded):
        raw,smooth=encoded.chunk(2,dim=-1)
        base=super().forecast_encoded(raw)
        return (base+self.smooth_head(smooth).squeeze(-1)).clamp_min(0)


def add_second_view(model,family):
    model.backbone=DualGRU(model.backbone) if family=='gru' else DualTTM(family,model.backbone)
    return model


class EncodedViews:
    def __init__(self,raw,second=None):
        self.raw,self.second=raw,second
    def __len__(self):
        return len(self.raw)
    def __getitem__(self,index):
        a=self.raw[index]
        return a if self.second is None else np.concatenate((a,self.second[index]),axis=-1)


class DualARIMA(nn.Module):
    """Two independent ARIMA forecasts combined with one validation-selected weight."""
    def __init__(self):
        super().__init__()
        self.raw=TrafficARIMA()
        self.smooth=TrafficARIMA()
        self.register_buffer('smooth_weight',torch.tensor(0.,dtype=torch.float64))
    def forward(self,history):
        raw,second=history.split(3,dim=-1)
        return ((1-self.smooth_weight)*self.raw(raw)+self.smooth_weight*self.smooth(second)).clamp_min(0)
