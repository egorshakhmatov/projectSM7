"""Frozen matched sampling comparison; test is read only after validation selection."""
import json
from pathlib import Path
import shutil
import argparse
import numpy as np
import torch
import pipeline as p
from model import MODEL_NAMES,MODEL_WINDOWS
from monthly_forecast import runtime as m
from monthly_forecast.data import MonthData,seasonal
from .sampling import select_origins,describe,SAMPLING

HERE=Path(__file__).resolve().parent
NAMES=('gru','ttm_r2_linear','ttm_r2_full')


def protected():
    return {str(f.relative_to(p.ROOT.parent)):m.sha(f) for f in p.DATA.rglob('*') if f.is_file() and '__pycache__' not in f.parts}


def check(protocol):
    if protected()!=protocol['data_and_generator']:raise ValueError('Data/generator changed.')
    for name in MODEL_NAMES:
        for file in ('best.pt','metadata.json'):
            path=HERE/'before'/name/file
            if m.sha(path)!=protocol['before_files'][f'{name}/{file}']:raise ValueError('Baseline snapshot changed.')


def search():
    torch.set_num_threads(2);rows=p.load_data()
    protocol_path=HERE/'protocol.json'
    if not protocol_path.exists():
        before={}
        for name in MODEL_NAMES:
            for file in ('best.pt','metadata.json'):
                target=HERE/'before'/name/file
                p.atomic_bytes(target,(m.ROOT/'models'/name/file).read_bytes());before[f'{name}/{file}']=m.sha(target)
        shutil.copytree(m.ROOT/'results',HERE/'before_results',dirs_exist_ok=True)
        protocol=dict(data_and_generator=protected(),before_files=before,sampling=SAMPLING,
           splits={s:describe(rows,select_origins(rows,s)) for s in ('train','validation','test')},
           seed=42,batch=16,max_epochs=m.MAX_EPOCHS,patience=m.PATIENCE,
           change='Only origin selection; same architectures/loss/learning rates and fresh initialisation as first monthly run',
           initialization='GRU fresh seed42; TTM same prior train-fitted point encoder/decoder; new monthly heads',
           selection='Candidate epoch by balanced validation; retain old production model unless validation accuracy improves with <=10% MAE/regret increase',
           test_used_for_selection=False,test_seen_before=True)
        p.atomic_json(protocol_path,protocol)
    protocol=json.loads(protocol_path.read_text(encoding='utf-8'));check(protocol)
    vd=MonthData(rows,'validation',1536);truth=m.targets(vd)
    baselines={};candidates={};device='cuda' if torch.cuda.is_available() else 'cpu'
    for name in NAMES:
        model,_=m.load(name,HERE/'before'/name);model.to(device);vd.window=MODEL_WINDOWS[name]
        baselines[name]=m.score(truth,m.infer(model,vd));del model
        print(f'BASELINE {name}: balanced validation={baselines[name]["correct_choice_rate"]:.3%}',flush=True)
        output=HERE/'candidates'/name
        if not (output/'metadata.json').exists():
            m.train(model_name=name,output_directory=output,restart=True,progress=print)
        _,meta=m.load(name,output);metric=meta['validation']
        allowed=(metric['mean_mae_seconds']<=baselines[name]['mean_mae_seconds']*1.10 and
                 metric['mean_extra_delay_minutes']<=baselines[name]['mean_extra_delay_minutes']*1.10)
        candidates[name]=dict(metadata=meta,eligible=allowed,
                             promote=allowed and m.key(metric)>m.key(baselines[name]),
                             weights_sha256=m.sha(output/'best.pt'))
        check(protocol)
    decision=dict(baseline_validation=baselines,candidates=candidates,selected_before_test=True,test_used_for_selection=False)
    p.atomic_json(HERE/'selection.json',decision)
    print('SELECTION FROZEN BEFORE TEST',flush=True)


def assess():
    torch.set_num_threads(2)
    protocol=json.loads((HERE/'protocol.json').read_text(encoding='utf-8'));check(protocol)
    selection=json.loads((HERE/'selection.json').read_text(encoding='utf-8'));selection_sha=m.sha(HERE/'selection.json')
    rows=p.load_data();td=MonthData(rows,'test',1536);truth=m.targets(td);device='cuda' if torch.cuda.is_available() else 'cpu'
    results={}
    for name in NAMES:
        td.window=MODEL_WINDOWS[name];results[name]={}
        correctness={}
        for label,directory in [('before',HERE/'before'/name),('after',HERE/'candidates'/name)]:
            if label=='after' and m.sha(directory/'best.pt')!=selection['candidates'][name]['weights_sha256']:
                raise ValueError('Candidate weights changed after validation selection.')
            model,meta=m.load(name,directory);model.to(device);pred=m.infer(model,td)
            results[name][label]=m.score(truth,pred)
            choices=pred.argmin(2);actual=np.take_along_axis(truth,choices[:,:,None],2).squeeze(2)
            correctness[label]=(actual==truth.min(2))
            np.savez_compressed(HERE/(name+'_'+label+'_horizon.npz'),**m.horizon_scores(truth,pred),origins=td.origins,run_id=meta['run_id'])
            del model
        delta=correctness['after'].mean(1)-correctness['before'].mean(1)
        rng=np.random.default_rng(42);draw=[];n=len(delta)
        for _ in range(2000):
            start=rng.integers(0,n-7+1,size=int(np.ceil(n/7)))
            index=(start[:,None]+np.arange(7)).flatten()[:n];draw.append(delta[index].mean()*100)
        results[name]['delta_pp']=float(delta.mean()*100)
        results[name]['paired_7origin_block_95_percentile_pp']=np.quantile(draw,[.025,.975]).tolist()
        print(name,'TEST before',results[name]['before']['correct_choice_rate'],'after',results[name]['after']['correct_choice_rate'],flush=True)
    if selection_sha!=m.sha(HERE/'selection.json'):raise ValueError('Selection changed during test.')
    check(protocol)
    # Publish only decisions fixed on validation, never select on the test score.
    for name,decision in selection['candidates'].items():
        if decision['promote']:
            source=HERE/'candidates'/name
            for file in ('best.pt','metadata.json'):p.atomic_bytes(m.ROOT/'models'/name/file,(source/file).read_bytes())
    comparison=m.evaluate_comparison(progress=print)
    if m.sha(m.ROOT/'models/arima/best.pt')!=protocol['before_files']['arima/best.pt']:raise ValueError('ARIMA changed.')
    report=dict(test_origins=len(td),sampling=SAMPLING,models=results,
                promoted={name:d['promote'] for name,d in selection['candidates'].items()},
                data_and_generator_unchanged=True,arima_weights_unchanged=True,
                selection_sha256=selection_sha,test_used_for_selection=False,
                caveat='Exploratory paired comparison on an already inspected, overlapping test period')
    p.atomic_json(HERE/'comparison.json',report)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['search','assess']);args=parser.parse_args()
    search() if args.action=='search' else assess()
