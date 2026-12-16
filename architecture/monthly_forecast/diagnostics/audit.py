"""Read-only monthly diagnostics. No fitting, selection or data/model changes."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
import pipeline as p
from history_windows import HistoryWindows
from monthly_forecast.data import MonthData,H
from monthly_forecast.runtime import ROOT,load,infer,targets,score,horizon_scores


def run():
    torch.set_num_threads(2);rows=p.load_data();device='cuda' if torch.cuda.is_available() else 'cpu'
    data=MonthData(rows,'test',1536,sampling='legacy_stride');y=targets(data)
    result=dict(test_origins=len(data),origin_clock_times=sorted({data.times[i].strftime('%H:%M') for i in data.origins}),
                first_origin=data.times[data.origins[0]].isoformat(),last_origin=data.times[data.origins[-1]].isoformat(),models={})
    origins=list(p.valid_origins(rows))
    result['sampling']={split:dict(count=len([i for i in origins if rows[i]['split']==split][::96]),
        origin_clocks=sorted({rows[i]['timestamp'][11:16] for i in [i for i in origins if rows[i]['split']==split][::96]}))
        for split in ('train','validation','test')}
    for name in ('gru','ttm_r2_full'):
        baseline=ROOT/'sampling_revision/before'/name
        model,meta=load(name,baseline if (baseline/'metadata.json').exists() else None);model.to(device)
        data.window=meta['window'];pred=infer(model,data)
        choice=pred.argmin(2);actual=y.argmin(2);chosen=np.take_along_axis(y,choice[:,:,None],2).squeeze(2)
        correct=chosen==y.min(2);regret=(chosen-y.min(2))*60;gap=np.sort(y,axis=2)[:,:,1]-y.min(2)
        history=json.loads((ROOT/'runs'/name/meta['run_id']/'history.json').read_text(encoding='utf-8'))
        clocks=np.array([data.times[i].hour*4+data.times[i].minute//15 for i in data.origins])
        slots=(clocks[:,None]+np.arange(1,H+1)[None,:])%96
        days=[]
        for day in (0,1,6,13,20,29):
            section=slice(day*96,(day+1)*96)
            days.append(dict(day=day+1,accuracy_percent=float(correct[:,section].mean()*100),
                             mae_seconds=float(np.abs(pred[:,section]-y[:,section]).mean()*60),
                             regret_seconds=float(regret[:,section].mean())))
        hours=[]
        for hour in range(24):
            keep=slots//4==hour
            hours.append(dict(hour_utc_minus6=hour,accuracy_percent=float(correct[keep].mean()*100),
                              mae_seconds=float(np.abs(pred-y)[keep].mean()*60),regret_seconds=float(regret[keep].mean())))
        directions={d:dict(actual_first_minimum_count=int((actual==j).sum()),recommended_count=int((choice==j).sum()),
                           recall_percent=float((choice[actual==j]==j).mean()*100),
                           bias_seconds=float((pred[:,:,j]-y[:,:,j]).mean()*60)) for j,d in enumerate('ABC')}
        old,oldmeta=p.load_model(model_name=name);old.to(device)
        x=HistoryWindows(data.values,data.origins,meta['window'])
        old_pred=p.forecast_array(old,x,origins=[data.times[i] for i in data.origins])
        terminal=score(y[:,-1],pred[:,-1]);old_terminal=score(y[:,-1],old_pred)
        stats=score(y,pred)
        old_count=oldmeta['train_examples'];old_batch=oldmeta['training']['batch_size']
        result['models'][name]=dict(overall_accuracy_percent=stats['correct_choice_rate']*100,
          validation_accuracy_percent=meta['validation']['correct_choice_rate']*100,days=days,hours=hours,directions=directions,
          gap_at_most_5_seconds_percent=float((gap<=5/60).mean()*100),
          small_gap_accuracy_percent=float(correct[gap<=5/60].mean()*100),
          large_gap_accuracy_percent=float(correct[gap>10/60].mean()*100),
          old_terminal_same_64_origins_percent=old_terminal['correct_choice_rate']*100,
          new_terminal_same_64_origins_percent=terminal['correct_choice_rate']*100,
          training=dict(old_origins=old_count,new_origins=meta['train_origins'],old_batch=old_batch,new_batch=16,
              old_best_epoch=oldmeta['best_epoch'],new_best_epoch=meta['best_epoch'],
              old_updates_to_best=int(np.ceil(old_count/old_batch)*oldmeta['best_epoch']),
              new_updates_to_best=int(np.ceil(meta['train_origins']/16)*meta['best_epoch'])),
          epochs=[dict(epoch=r['epoch'],train_mse=r['train_mse'],val_mse=r['validation']['mse'],
                       val_accuracy=r['validation']['correct_choice_rate']) for r in history])
        print(name,json.dumps({k:v for k,v in result['models'][name].items() if k not in ('hours','epochs')},ensure_ascii=False),flush=True)
    p.atomic_json(HERE/'findings.json',result)


if __name__=='__main__':run()
