"""Read-only attribution of per-horizon MAE peaks to individual forecast/target pairs."""
import json
import ast
import types
from collections import Counter
from zoneinfo import ZoneInfo
from datetime import datetime,timedelta
from pathlib import Path
import sys
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
import pipeline as p
from monthly_forecast.data import MonthData,H
from monthly_forecast.runtime import load,infer,targets
from release.verify import protected


def run():
    torch.set_num_threads(2);protected();rows=p.load_data();data=MonthData(rows,'test',1536)
    model,meta=load('ttm_r2_full')
    if torch.cuda.is_available():model.cuda()
    prediction=infer(model,data)*60;actual=targets(data)*60;errors=np.abs(actual-prediction)
    saved=np.load(HERE.parent/'results/ttm_r2_full_horizon.npz')
    if str(saved['run_id'])!=meta['run_id']:raise ValueError('Cached graph is for different weights.')
    np.testing.assert_array_equal(saved['origins'],data.origins)
    np.testing.assert_allclose(errors.mean(0),saved['mae_seconds'],atol=1e-4,rtol=1e-5)
    indices=data.origins[:,None]+np.arange(1,H+1)[None,:]
    result=dict(model_run_id=meta['run_id'],origins=len(data),roads={},b_peaks=[])
    for j,d in enumerate('ABC'):
        mean=errors[:,:,j].mean(0)
        result['roads'][d]=dict(mae_seconds=float(errors[:,:,j].mean()),max_error_seconds=float(errors[:,:,j].max()),
             horizon_peaks_over_8_seconds=int((mean>8).sum()),horizon_peaks_over_10_seconds=int((mean>10).sum()),
             forecast_pairs_over_60_seconds=int((errors[:,:,j]>60).sum()),
             unique_actual_times_over_60_seconds=int(len(np.unique(indices[errors[:,:,j]>60]))))
    counts=np.bincount(indices.flatten(),minlength=len(rows));total=np.bincount(indices.flatten(),weights=errors[:,:,1].flatten(),minlength=len(rows))
    top=np.argsort(np.divide(total,counts,out=np.zeros_like(total),where=counts>0))[-12:][::-1]
    events=json.loads((p.DATA/'scenarios/scenario_report.json').read_text(encoding='utf-8'))['accidents']
    result['worst_b_actual_times']=[]
    for index in top:
        t=datetime.fromisoformat(rows[index]['timestamp'])
        related=[e for e in events if e['direction']=='B' and datetime.fromisoformat(e['start'])<=t<=datetime.fromisoformat(e['start'])+timedelta(minutes=e['clearance_minutes']+5*e['recovery_time_constant_minutes'])]
        result['worst_b_actual_times'].append(dict(row=int(index),timestamp=rows[index]['timestamp'],actual_seconds=float(data.truth[index,1]*60),
                   forecast_count=int(counts[index]),mean_error_seconds=float(total[index]/counts[index]),nearby_crash_events=related))
    mean=errors[:,:,1].mean(0)
    worst=errors[:,:,1].argmax(0)
    result['b_spike_dominant_actual_dates']={str(threshold):dict(Counter(rows[int(indices[worst[h],h])]['timestamp'][:10]
                      for h in np.flatnonzero(mean>threshold))) for threshold in (8,10)}
    result['b_large_error_pairs_by_actual_date']=dict(Counter(rows[int(i)]['timestamp'][:10] for i in indices[errors[:,:,1]>60]))
    for h in np.argsort(mean)[-8:][::-1]:
        order=np.argsort(errors[:,h,1])[::-1]
        result['b_peaks'].append(dict(step=int(h+1),mae_seconds=float(mean[h]),top3_share=float(errors[order[:3],h,1].sum()/errors[:,h,1].sum()),
           top_forecasts=[dict(origin=rows[int(data.origins[i])]['timestamp'],target=rows[int(indices[i,h])]['timestamp'],
                    actual_seconds=float(actual[i,h,1]),predicted_seconds=float(prediction[i,h,1]),
                    absolute_error_seconds=float(errors[i,h,1]),contribution_to_mean_seconds=float(errors[i,h,1]/len(data))) for i in order[:3]]))
    # Replay the existing generator IN MEMORY to attribute one peak, preserving
    # the original RNG schedule and checking all resulting values against CSV.
    builder=p.DATA/'scenarios/build_dataset.py'
    tree=ast.parse(builder.read_text(encoding='utf-8'));capture_index=int(top[0]);captured={}
    class Trace(ast.NodeTransformer):
        def visit_FunctionDef(self,node):
            return self.generic_visit(node) if node.name=='generate' else node
        def visit_Expr(self,node):
            value=node.value
            if (isinstance(value,ast.Call) and isinstance(value.func,ast.Attribute) and value.func.attr=='append'
                and isinstance(value.func.value,ast.Name) and value.func.value.id=='result'):
                return [ast.parse('_capture(locals())').body[0],node]
            return node
    module=types.ModuleType('read_only_B_component_trace');module.__file__=str(builder)
    def capture(context):
        if context['i']==capture_index:
            captured.update(background_seconds=(context['background']*60).tolist(),queue_seconds=(context['queue']*60).tolist(),
                            spillover_seconds=(context['spillover']*60).tolist(),weather=context['weather'])
    module.__dict__['_capture']=capture
    exec(compile(ast.fix_missing_locations(Trace().visit(tree)),str(builder),'exec'),module.__dict__)
    calibration=json.loads((p.DATA/'scenarios/calibration.json').read_text(encoding='utf-8'))
    replay,_=module.generate(module.rezone(rows,ZoneInfo('America/Chicago')),calibration)
    values=np.asarray([[float(r[k]) for k in ('delay_A','delay_B','delay_C')] for r in replay])
    if not np.array_equal(values,data.truth):raise ValueError('Replay did not reproduce source CSV.')
    result['largest_B_peak_components']=dict(timestamp=rows[capture_index]['timestamp'],**captured,exact_generator_replay=True)
    protected()
    result['data_and_generator_unchanged']=True
    p.atomic_json(HERE/'findings.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':run()
