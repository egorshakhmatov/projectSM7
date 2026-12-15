"""Read-only data realism audit; counterfactuals exist in memory, never in the CSV."""
from __future__ import annotations
import ast
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import types
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
import pipeline as p
from forecast_contract import HORIZON, MIN_HISTORY
from predictability.audit import NumpyProxy, RandomProxy


def sha(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b'\r\n',b'\n')).hexdigest()


def summary(values):
    return {k:float(v) for k,v in zip(('min','p25','median','p75','p95','p99','max'),
                                    np.quantile(values,[0,.25,.5,.75,.95,.99,1]))}


def replay(rows, calibration, trace=None, no_noise=False):
    path=p.DATA/'scenarios/build_dataset.py'
    tree=ast.parse(path.read_text(encoding='utf-8'))
    if trace is not None:
        class Trace(ast.NodeTransformer):
            def visit_FunctionDef(self,node):
                return self.generic_visit(node) if node.name=='generate' else node

            def visit_Expr(self,node):
                self.generic_visit(node)
                c=node.value
                if (isinstance(c,ast.Call) and isinstance(c.func,ast.Attribute) and c.func.attr=='append'
                    and isinstance(c.func.value,ast.Name) and c.func.value.id=='result'):
                    return [ast.parse('_audit_hook(locals())').body[0],node]
                return node
        tree=Trace().visit(tree)
    module=types.ModuleType('read_only_scenario_replay')
    module.__file__=str(path)
    module.__dict__['_audit_hook']=trace
    exec(compile(ast.fix_missing_locations(tree),str(path),'exec'),module.__dict__)
    if no_noise:
        module.np=NumpyProxy(RandomProxy(np.random,disable_noise=True))
    civil=module.rezone(rows,ZoneInfo('America/Chicago'))
    values,report=module.generate(civil,calibration)
    return np.asarray([[float(r['delay_'+d]) for d in 'ABC'] for r in values]),report


def route_summary(actual,prediction):
    choices=np.asarray(prediction).argmin(1)
    best=actual.min(1)
    chosen=actual[np.arange(len(actual)),choices]
    return dict(examples=len(actual),correct_percent=float(np.mean(chosen==best)*100),
                regret_seconds=float(np.mean(chosen-best)*60))


def calendar_predictions(values,rows,origins):
    keys=[]
    for i in origins:
        target=datetime.fromisoformat(rows[i+HORIZON]['timestamp']).astimezone(ZoneInfo('America/Chicago'))
        keys.append((target.weekday(),target.hour*4+target.minute//15))
    labels=values[origins+HORIZON].argmin(1)
    train=np.asarray([rows[i]['split']=='train' for i in origins])
    prior=(np.bincount(labels[train],minlength=3)+1)/(train.sum()+3)
    counts={}
    for key,label,keep in zip(keys,labels,train):
        if keep:
            counts.setdefault(key,np.zeros(3))[label]+=1
    return np.asarray([(counts.get(k,np.zeros(3))+3*prior).argmax() for k in keys])


def run():
    watched=[p.DATA/'traffic_delays.csv',p.DATA/'provenance.json',p.DATA/'scenarios/build_dataset.py',
             p.DATA/'scenarios/calibration.json',p.DATA/'scenarios/pems/weekly.json',
             p.DATA/'scenarios/profiles/directional_profiles.json']
    before={str(f.relative_to(ROOT.parent)):sha(f) for f in watched}
    rows=p.load_data()
    frame=pd.DataFrame(rows)
    values=frame[['delay_A','delay_B','delay_C']].astype(float).to_numpy()
    times=pd.to_datetime(frame.timestamp,utc=True)
    seconds=values*60
    offsets=sorted({datetime.fromisoformat(r['timestamp']).utcoffset().total_seconds()/3600 for r in rows})
    result=dict(source_hashes=before,rows=len(rows),schema=list(frame.columns),
                time=dict(first=rows[0]['timestamp'],last=rows[-1]['timestamp'],offsets_hours=offsets,
                          duplicated=int(times.duplicated().sum()),
                          wrong_step=int((times.diff().iloc[1:]!=pd.Timedelta(minutes=15)).sum())),
                missing_numeric=int(np.isnan(values).sum()),nonfinite=int((~np.isfinite(values)).sum()),
                negative=int((values<0).sum()),all_zero_rows=int((values==0).all(1).sum()),
                delay_seconds={d:dict(**summary(seconds[:,j]),zero_percent=float((values[:,j]==0).mean()*100))
                               for j,d in enumerate('ABC')},splits={})
    for split in ('train','validation','test'):
        indices=np.flatnonzero(frame.split.to_numpy()==split)
        a=values[indices]
        result['splits'][split]=dict(rows=len(indices),first=rows[indices[0]]['timestamp'],last=rows[indices[-1]]['timestamp'],
                                   mean_delay_seconds=dict(zip('ABC',(a.mean(0)*60).tolist())),
                                   canonical_best_counts=dict(zip('ABC',np.bincount(a.argmin(1),minlength=3).tolist())))
    origins=np.asarray(list(p.valid_origins(rows)))
    target=origins+HORIZON
    test=np.asarray([rows[i]['split']=='test' for i in origins])
    gap=np.sort(seconds,axis=1)[:,1]-seconds.min(1)
    result['best_second_gap_percent']={str(limit):float((gap<=limit).mean()*100) for limit in (0,1,2,3,5,10)}
    result['usable_windows']={s:dict(examples=int(sum(rows[i]['split']==s for i in origins)),
                                   first_target=rows[next(i+HORIZON for i in origins if rows[i]['split']==s)]['timestamp'])
                             for s in ('train','validation','test')}
    path=ROOT/'ttm_tuning/results/ttm_r2_linear_selected_test.npz'
    saved=np.load(path)
    if not np.array_equal(saved['actual'],values[target[test]]):
        raise ValueError('TTM result is from another dataset.')
    truth,prediction=saved['actual'],saved['prediction']
    choice=prediction.argmin(1)
    actual_chosen=truth[np.arange(len(truth)),choice]
    minimum=truth.min(1)
    regret=(actual_chosen-minimum)*60
    correct=actual_chosen==minimum
    test_gap=gap[target[test]]
    result['ttm_linear_test']=dict(**route_summary(truth,prediction),
        errors=int((~correct).sum()),wrong_choices_with_regret_at_most_seconds={
            str(limit):float(np.mean(regret[~correct]<=limit)*100) for limit in (1,3,5,10)},gap_groups=[])
    actual_class=truth.argmin(1)
    result['ttm_linear_test']['canonical_actual_best_counts']=dict(zip('ABC',np.bincount(actual_class,minlength=3).tolist()))
    result['ttm_linear_test']['recommendation_counts']=dict(zip('ABC',np.bincount(choice,minlength=3).tolist()))
    result['ttm_linear_test']['canonical_recall_percent']={d:float((choice[actual_class==j]==j).mean()*100)
                                                         for j,d in enumerate('ABC')}
    for lo,hi in ((0,1),(1,3),(3,5),(5,10),(10,float('inf'))):
        mask=(test_gap>=lo if lo==0 else test_gap>lo)&(test_gap<=hi)
        result['ttm_linear_test']['gap_groups'].append(dict(gap_seconds=f'{lo}–{hi}',examples=int(mask.sum()),
            correct_percent=float(correct[mask].mean()*100),regret_seconds=float(regret[mask].mean())))
    calibration=json.loads((p.DATA/'scenarios/calibration.json').read_text())
    provenance=json.loads((p.DATA/'provenance.json').read_text())
    result['provenance_hash_checks']={key:provenance[key]==sha(p.DATA/name) for key,name in (
        ('builder_sha256_lf','scenarios/build_dataset.py'),
        ('directional_profile_sha256_lf','scenarios/profiles/directional_profiles.json'),
        ('calibration_sha256','scenarios/calibration.json'),('pems_profile_sha256','scenarios/pems/weekly.json'))}
    if not all(result['provenance_hash_checks'].values()):
        raise ValueError('Generator source files do not match provenance.')
    weekly=np.asarray(json.loads((p.DATA/'scenarios/pems/weekly.json').read_text())['excess_by_weekday_slot_direction'])
    factor=1+.3*(weekly-weekly.mean((0,1)))
    result['pems_multipliers']={d:dict(min=float(factor[:,:,j].min()),max=float(factor[:,:,j].max())) for j,d in enumerate('ABC')}
    result['noise_parameters']=dict(lag1=calibration['lag1'],
        decay_efold_minutes=[float(-15/np.log(x)) for x in calibration['lag1']],
        innovation_weight=.50,monthly_survival='AR(1) residual autocorrelation phi**2880 is numerically zero')
    raw_signal=np.empty_like(values)
    raw_noise=np.empty_like(values)
    queues=np.empty_like(values)
    weather=np.empty(len(values),dtype='U5')
    def trace(context):
        i=context['i']
        raw_signal[i]=context['base']*context['season']*context['daily']*context['load']*context['commute']
        raw_noise[i]=context['width']*.50*context['noise']
        queues[i]=context['queue']
        weather[i]=context['weather']
    print('Replaying the current generator in memory; original files remain unchanged.',flush=True)
    replayed,events=replay(rows,calibration,trace=trace)
    if not np.array_equal(replayed,values):
        raise ValueError('Instrumented replay does not reproduce CSV.')
    print('Exact replay verified. Isolating random residual noise.',flush=True)
    no_noise,events2=replay(rows,calibration,no_noise=True)
    if events['accidents']!=events2['accidents'] or events['weather_episodes']!=events2['weather_episodes']:
        raise ValueError('Noise ablation changed weather or crash events.')
    result['generator_replay']=dict(exact_csv_match=True,weather_episodes=len(events['weather_episodes']),
        accidents=len(events['accidents']),same_event_schedule_without_noise=True,
        negative_background_before_clipping_percent=dict(zip('ABC',((raw_signal+raw_noise<0).mean(0)*100).tolist())),
        noise_standard_deviation_seconds=dict(zip('ABC',(raw_noise.std(0)*60).tolist())),
        queue_more_than_one_second_percent=float((queues.max(1)*60>1).mean()*100),
        weather_percent={w:float((weather==w).mean()*100) for w in np.unique(weather)},
        actual_best_switches_without_residual_noise_percent=float((values.argmin(1)!=no_noise.argmin(1)).mean()*100))
    choices=calendar_predictions(values,rows,origins)
    encoded=np.ones((len(choices),3))
    encoded[np.arange(len(choices)),choices]=0
    result['calendar_diagnostic']=dict(method='civil_weekday_quarter_hour; train-only fit; fixed, no new search',
        original=route_summary(values[target[test]],encoded[test]),
        same_predictions_on_no_noise_counterfactual=route_summary(no_noise[target[test]],encoded[test]),
        note='Not an achievable accuracy ceiling; counterfactual truth changed, predictions and events stayed fixed.')
    splitframe=[]
    for season,months in [('winter',[12,1,2]),('spring',[3,4,5]),('summer',[6,7,8]),('autumn',[9,10,11])]:
        mask=np.asarray([datetime.fromisoformat(r['timestamp']).astimezone(ZoneInfo('America/Chicago')).month in months for r in rows])
        splitframe.append(dict(season=season,rows=int(mask.sum()),mean_seconds=dict(zip('ABC',seconds[mask].mean(0).tolist()))))
    result['seasons']=splitframe
    result['raw_lag_correlations']={str(lag):dict(zip('ABC',[float(np.corrcoef(values[:-lag,j],values[lag:,j])[0,1]) for j in range(3)]))
                                    for lag in (1,4,96,672,2880)}
    after={str(f.relative_to(ROOT.parent)):sha(f) for f in watched}
    if before!=after:
        raise ValueError('Protected source files changed during audit.')
    result['source_files_unchanged']=True
    p.atomic_json(HERE/'findings.json',result)
    plot(values,no_noise,times)
    print(json.dumps(dict(schema_ok=result['nonfinite']==result['negative']==result['time']['wrong_step']==0,
                         source_files_unchanged=True,generator=result['generator_replay'],
                         calendar=result['calendar_diagnostic'],model=result['ttm_linear_test']),ensure_ascii=False,indent=2))


def plot(values,no_noise,times):
    from plotting import Figure
    import matplotlib.dates as mdates
    selected=(times>=pd.Timestamp('2025-11-17T00:00:00-06:00'))&(times<pd.Timestamp('2025-11-18T00:00:00-06:00'))
    x=times[selected].dt.tz_convert('Etc/GMT+6')
    figure=Figure(figsize=(13,9),dpi=140,layout='constrained',facecolor='#f3f6f7')
    axes=figure.subplots(3,1,sharex=True,sharey=True)
    for j,ax in enumerate(axes):
        ax.plot(x,values[selected,j]*60,label='Текущий CSV',color='#176a9b')
        ax.plot(x,no_noise[selected,j]*60,label='Без остаточного шума; та же погода и ДТП',color='#d0711e')
        ax.set(ylabel=f'{"ABC"[j]} · задержка, с',ylim=(0,float(max(values[selected].max(),no_noise[selected].max())*60*1.05)))
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%H:%M',tz=x.dt.tz))
    axes[-1].set_xlabel('17 ноября 2025 · фиксированный UTC−06:00')
    figure.suptitle('Откуда берутся колебания: один день текущего сценария\nБез замены исходного набора данных',fontsize=15)
    figure.savefig(HERE/'noise_example.png',dpi=150)


if __name__=='__main__':
    run()
