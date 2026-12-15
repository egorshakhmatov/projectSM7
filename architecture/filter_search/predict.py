"""Offline prediction using the EMA setting saved with the selected checkpoint."""
import argparse
from datetime import timedelta
import json
import sys
import torch
import pipeline as p
from ttm.calendar_features import calendar_tensor
from .experiment import HERE,restore,features_for_prediction


def predict(csv_path=None,at=None,run=None,checkpoint='selected',device='cpu'):
    torch.set_num_threads(2)
    if run is None:
        run=json.loads((HERE/'selection.json').read_text(encoding='utf-8'))['winner']
    model,alpha=restore(run,checkpoint,device)
    history,origin=p.read_history(csv_path or p.DATA/'traffic_delays.csv',at,window_size=1536)
    x=torch.as_tensor(features_for_prediction(history,alpha)[None],device=device)
    with torch.inference_mode():
        pred=model(x,calendar_tensor([origin]).to(device)).cpu().numpy()[0]
    return dict(run=run,alpha=alpha,checkpoint=checkpoint,forecast_origin=origin.isoformat(),
                target_time=(origin+timedelta(days=30)).isoformat(),
                predicted_delays_seconds=dict(zip('ABC',(pred*60).tolist())),
                selected_light='ABC'[int(pred.argmin())],experimental=True)


if __name__=='__main__':
    if hasattr(sys.stdout,'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv');parser.add_argument('--at');parser.add_argument('--run')
    parser.add_argument('--checkpoint',choices=['selected','trained'],default='selected')
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    args=parser.parse_args()
    print(json.dumps(predict(args.csv,args.at,args.run,args.checkpoint,args.device),ensure_ascii=False,indent=2))
