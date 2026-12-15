"""Offline history-only prediction with the trained causal-filter experiment."""
import argparse
from datetime import timedelta
import json
import sys
import numpy as np
import torch
import pipeline as p
from forecast_contract import MODEL_WINDOWS
from ttm.calendar_features import calendar_tensor
from .experiment import HERE,FAMILIES,restore
from .methods import ema


def predict(family,mode='best',csv_path=None,at=None,device='cpu',checkpoint='selected'):
    torch.set_num_threads(2)
    if mode=='best':
        mode=json.loads((HERE/'selection.json').read_text(encoding='utf-8'))['families'][family]
    model=restore(family,mode,device,checkpoint)
    history,origin=p.read_history(csv_path or p.DATA/'traffic_delays.csv',at,window_size=MODEL_WINDOWS[family])
    raw=history.astype(np.float32)
    values=raw if mode=='raw' else np.concatenate((raw,raw if mode=='duplicate' else ema(raw).astype(np.float32)),axis=1)
    x=torch.as_tensor(values[None],dtype=torch.float64 if family=='arima' else torch.float32,device=device)
    with torch.inference_mode():
        out=model(x) if family=='arima' else model(x,calendar_tensor([origin]).to(device))
    pred=out.cpu().numpy()[0]
    return dict(model_name=family,mode=mode,checkpoint=checkpoint,forecast_origin=origin.isoformat(),
                target_time=(origin+timedelta(days=30)).isoformat(),predicted_delays_seconds=dict(zip('ABC',(pred*60).tolist())),
                selected_light='ABC'[int(pred.argmin())],experimental=True)


if __name__=='__main__':
    if hasattr(sys.stdout,'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',choices=FAMILIES,default='ttm_r2_linear')
    parser.add_argument('--mode',choices=['best','raw','duplicate','ema'],default='best')
    parser.add_argument('--csv')
    parser.add_argument('--at')
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--checkpoint',choices=['selected','trained'],default='selected')
    a=parser.parse_args()
    print(json.dumps(predict(a.model,a.mode,a.csv,a.at,a.device,a.checkpoint),ensure_ascii=False,indent=2))
