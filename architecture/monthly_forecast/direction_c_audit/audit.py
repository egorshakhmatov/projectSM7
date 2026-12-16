"""Read-only distinction between precision and missed opportunities for direction C."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
import pipeline as p
from monthly_forecast.data import MonthData,H
from monthly_forecast.runtime import load,infer,targets
from monthly_forecast.sampling_revision.sampling import select_origins
from release.verify import protected


def run():
    torch.set_num_threads(2);protected();rows=p.load_data();data=MonthData(rows,'test',1536)
    model,metadata=load('ttm_r2_full')
    if torch.cuda.is_available():model.cuda()
    prediction=infer(model,data)*60;actual=targets(data)*60
    labels=actual.argmin(2);choice=prediction.argmin(2)
    gap=np.sort(actual,axis=2)[:,:,1]-actual.min(2)
    result=dict(model_run_id=metadata['run_id'],origins=len(data),by_actual_best={},split_best_shares={})
    for j,d in enumerate('ABC'):
        mask=labels==j
        result['by_actual_best'][d]=dict(examples=int(mask.sum()),mean_gap_seconds=float(gap[mask].mean()),
          median_gap_seconds=float(np.median(gap[mask])),gap_at_most_5_seconds_percent=float((gap[mask]<=5).mean()*100),
          recall_percent=float((choice[mask]==j).mean()*100),
          conditional_bias_seconds=dict(zip('ABC',(prediction[mask]-actual[mask]).mean(0).tolist())),
          actual_mean_seconds=dict(zip('ABC',actual[mask].mean(0).tolist())),
          predicted_mean_seconds=dict(zip('ABC',prediction[mask].mean(0).tolist())))
    for split in ('train','validation','test'):
        origins=select_origins(rows,split);indices=origins[:,None]+np.arange(1,H+1)[None,:]
        y=data.truth[indices];label=y.argmin(2)
        result['split_best_shares'][split]={d:float((label==j).mean()*100) for j,d in enumerate('ABC')}
    result['c_strict_best_missed_while']={d:int(((labels==2)&(choice==j)).sum()) for j,d in enumerate('ABC')}
    result['c_recommended_percent']=float((choice==2).mean()*100)
    result['overall_bias_seconds']=dict(zip('ABC',(prediction-actual).mean((0,1)).tolist()))
    protected();p.atomic_json(HERE/'findings.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':run()
