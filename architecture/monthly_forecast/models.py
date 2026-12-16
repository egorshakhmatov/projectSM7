"""Calendar-conditioned low-rank direct multi-horizon outputs, never a t+30 loop."""
import numpy as np
import torch
from torch import nn
from model import MODEL_SPECS
from ttm.long_history import LongHistoryTTM
from .data import H


class MonthNetwork(nn.Module):
    def __init__(self,name):
        super().__init__();self.name=name;self.rank=16
        self.window=52 if name=='gru' else 1536
        if name=='gru':
            self.encoder=nn.GRU(3,32,batch_first=True)
            self.context=nn.Linear(32,3*self.rank)
        else:
            self.backbone=LongHistoryTTM(MODEL_SPECS[name],pretrained=False)
            del self.backbone.head
            self.context=nn.Linear(3074,self.rank)
        self.future=nn.Linear(150,self.rank)
        self.calendar=nn.Linear(150,3)
        nn.init.zeros_(self.context.weight);nn.init.zeros_(self.context.bias)
        nn.init.zeros_(self.calendar.weight);nn.init.zeros_(self.calendar.bias)
        lead=torch.arange(1,H+1,dtype=torch.float32)/H
        harmonics=torch.stack([f(lead*2*torch.pi*k) for k in range(1,9) for f in (torch.sin,torch.cos)],1)
        self.register_buffer('lead',torch.cat((lead[:,None],harmonics),1))

    def forward(self,x,calendar):
        if x.shape[1:]!=(self.window,3) or calendar.shape!=(len(x),H,133):
            raise ValueError('Нужна полная история и календарь всех 2880 будущих отметок.')
        if self.name=='gru':
            _,hidden=self.encoder(x)
            context=self.context(hidden[-1]).reshape(len(x),3,self.rank)
        else:
            context=self.context(self.backbone.encode(x))
        future=torch.cat((calendar,self.lead[None].expand(len(x),-1,-1)),2)
        adjustment=torch.einsum('bcr,bhr->bhc',context,self.future(future))/self.rank**.5
        loc=x.mean(1)[:,None,:];scale=x.std(1,unbiased=False).clamp_min(.01)[:,None,:]
        return (loc+scale*adjustment+self.calendar(future)).clamp_min(0)


class MonthARIMA(nn.Module):
    def __init__(self):
        super().__init__();self.register_buffer('coefficients',torch.zeros(3,5,dtype=torch.float64))
        self.register_buffer('order',torch.tensor([1,0]))

    def forward(self,x,calendar=None):
        if x.ndim!=3 or x.shape[1:]!=(52,3):raise ValueError('ARIMA требует полную историю [B,52,3].')
        values=x.detach().cpu().double().numpy();p,d=self.order.tolist()
        series=np.diff(values,axis=1) if d else values
        lags=series[:,-p:,:][:,::-1,:].copy();level=values[:,-1,:].copy()
        coeff=self.coefficients.cpu().numpy();out=np.empty((len(x),H,3))
        for h in range(H):
            value=coeff[:,0]+np.einsum('bpc,cp->bc',lags,coeff[:,1:p+1])
            level=level+value if d else value
            out[:,h,:]=np.maximum(level,0)
            lags=np.concatenate((value[:,None,:],lags[:,:-1,:]),axis=1)
        return torch.from_numpy(out)


def create(name): return MonthARIMA() if name=='arima' else MonthNetwork(name)
