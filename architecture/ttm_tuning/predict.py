"""Use a selected experimental checkpoint locally without replacing desktop models."""
import argparse
from datetime import timedelta
import json
import sys
import numpy as np
import torch
import pipeline as p
from .experiment import HERE, FAMILIES, restore_candidate


def predict(family, csv_path=None, at=None, *, device=None):
    torch.set_num_threads(2)
    selection = json.loads((HERE/'selection.json').read_text(encoding='utf-8'))
    model = restore_candidate(family, selection['families'][family], device=device)
    history, origin = p.read_history(csv_path or p.DATA/'traffic_delays.csv', at, window_size=1536)
    values = p.forecast_array(model, history[None], origins=[origin])[0]
    return dict(model_name=family, recipe=selection['families'][family]['recipe']['name'],
                forecast_origin=origin.isoformat(), target_time=(origin+timedelta(days=30)).isoformat(),
                predicted_delays_seconds=dict(zip('ABC', (values*60).tolist())),
                selected_light='ABC'[int(np.argmin(values))], experimental=True,
                device=str(next(model.parameters()).device))


if __name__=='__main__':
    if hasattr(sys.stdout,'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',choices=FAMILIES,default=FAMILIES[0])
    parser.add_argument('--csv')
    parser.add_argument('--at')
    parser.add_argument('--device',choices=['cpu','cuda'])
    args=parser.parse_args()
    print(json.dumps(predict(args.model,args.csv,args.at,device=args.device),ensure_ascii=False,indent=2))
