"""Validation-only search of C choice weights; current production weights stay fixed."""
import argparse
import json
import os
from pathlib import Path
import shutil
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import torch
import pipeline as p
from model import MODEL_NAMES,MODEL_WINDOWS
from monthly_forecast import runtime as m
from monthly_forecast.data import MonthData
from monthly_forecast.sampling_revision.sampling import SAMPLING
from release.verify import protected

HERE=Path(__file__).resolve().parent
NAMES=('gru','ttm_r2_linear','ttm_r2_full')
WEIGHTS=(1.,1.5,2.,3.)


def files():
    return {str(f.relative_to(p.ROOT.parent)):m.sha(f) for f in p.DATA.rglob('*') if f.is_file() and '__pycache__' not in f.parts}


def metrics(y,pred):
    result=m.score(y,pred)
    strict=(y[:,:,2]<y[:,:,:2].min(2));chosen=pred.argmin(2)
    result['c_strict_best_examples']=int(strict.sum())
    result['c_strict_recall']=float((chosen[strict]==2).mean())
    return result


def eligible(candidate,baseline):
    return (candidate['correct_choice_rate']>=baseline['correct_choice_rate'] and
            candidate['c_strict_recall']>baseline['c_strict_recall'] and
            candidate['mean_extra_delay_minutes']<=baseline['mean_extra_delay_minutes']*1.05 and
            candidate['mean_mae_seconds']<=baseline['mean_mae_seconds']*1.05)


def ranking(metric):
    return metric['correct_choice_rate'],metric['c_strict_recall'],-metric['mean_extra_delay_minutes'],-metric['mse']


def check(protocol):
    protected()
    if files()!=protocol['data_and_generator']:raise ValueError('Data/generator changed.')
    for name in MODEL_NAMES:
        for file in ('best.pt','metadata.json'):
            expected=protocol['before_files'][f'{name}/{file}']
            if m.sha(HERE/'before'/name/file)!=expected or m.sha(m.ROOT/'models'/name/file)!=expected:
                raise ValueError('Current/baseline model changed during experiment.')


def search():
    torch.set_num_threads(2);protected()
    if not (HERE/'protocol.json').exists():
        before={}
        for name in MODEL_NAMES:
            for file in ('best.pt','metadata.json'):
                destination=HERE/'before'/name/file
                p.atomic_bytes(destination,(m.ROOT/'models'/name/file).read_bytes());before[f'{name}/{file}']=m.sha(destination)
        shutil.copytree(m.ROOT/'results',HERE/'before_results',dirs_exist_ok=True)
        p.atomic_json(HERE/'protocol.json',dict(data_and_generator=files(),before_files=before,sampling=SAMPLING,
            weights=list(WEIGHTS),initialization='Same current monthly checkpoint for all weights including weight=1 continuation control',
            criterion='MSE+.02*sum(choice_CE*(1+(w-1)*target_C))/sum(1+(w-1)*target_C); ties split equally',
            training=dict(seed=42,max_epochs=m.MAX_EPOCHS,patience=m.PATIENCE,batch_size=16,head_lr=5e-4,backbone_lr=2e-5),
            selection='Validation accuracy >= original; C strict recall > original; MAE/regret <=105% original. Rank accuracy, C recall, regret, MSE. Original remains eligible fallback.',
            test_used_for_selection=False,test_seen_before=True,production_weights_unchanged=True))
    protocol=json.loads((HERE/'protocol.json').read_text(encoding='utf-8'));check(protocol)
    rows=p.load_data();vd=MonthData(rows,'validation',1536);y=m.targets(vd)
    device='cuda' if torch.cuda.is_available() else 'cpu';results={}
    for name in NAMES:
        vd.window=MODEL_WINDOWS[name];model,_=m.load(name,HERE/'before'/name);model.to(device)
        baseline=metrics(y,m.infer(model,vd));del model
        result=dict(baseline=baseline,trials={});best=baseline;selected='original'
        for weight in protocol['weights']:
            label=f'w{weight:g}';destination=HERE/'candidates'/name/label
            if not (destination/'metadata.json').exists():
                m.train(model_name=name,output_directory=destination,restart=True,c_choice_weight=weight,
                        initial_directory=HERE/'before'/name,progress=lambda message:print(message,flush=True))
            model,meta=m.load(name,destination);model.to(device);metric=metrics(y,m.infer(model,vd));del model
            allowed=eligible(metric,baseline)
            result['trials'][label]=dict(weight=weight,validation=metric,eligible=allowed,metadata=meta)
            if allowed and ranking(metric)>ranking(best):best=metric;selected=label
            print(f'VALIDATION {name} {label}: accuracy={metric["correct_choice_rate"]:.4%}, C recall={metric["c_strict_recall"]:.4%}, eligible={allowed}',flush=True)
            check(protocol)
        result['selected']=selected;results[name]=result
        p.atomic_json(HERE/'validation.json',results)
    p.atomic_json(HERE/'selection.json',dict(models=results,test_used_for_selection=False,production_weights_unchanged=True))
    print('SELECTION FROZEN BEFORE TEST',flush=True)


def refine():
    if (HERE/'comparison.json').exists():raise ValueError('Refinement is forbidden after test assessment.')
    protocol=json.loads((HERE/'protocol.json').read_text(encoding='utf-8'));check(protocol)
    protocol['validation_only_refinement']=dict(reason='Strong weights mostly fail validation; try gentler weights before any candidate test assessment',
        prior_selection_sha256=m.sha(HERE/'selection.json'),additional_weights=[1.1,1.25])
    protocol['weights']=[1.,1.1,1.25,1.5,2.,3.]
    p.atomic_json(HERE/'protocol.json',protocol)
    search()


def assess():
    torch.set_num_threads(2)
    protocol=json.loads((HERE/'protocol.json').read_text(encoding='utf-8'));check(protocol)
    selection=json.loads((HERE/'selection.json').read_text(encoding='utf-8'));digest=m.sha(HERE/'selection.json')
    rows=p.load_data();td=MonthData(rows,'test',1536);y=m.targets(td);device='cuda' if torch.cuda.is_available() else 'cpu'
    results={}
    for name,item in selection['models'].items():
        td.window=MODEL_WINDOWS[name];chosen=item['selected']
        # Only the chosen weighted candidate and fixed weight=1 control see test; no test grid search.
        labels=list(dict.fromkeys(['original','w1',chosen]));result=dict(selected=chosen,scores={});per_origin={}
        for label in labels:
            folder=HERE/'before'/name if label=='original' else HERE/'candidates'/name/label
            model,meta=m.load(name,folder)
            if label!='original' and meta['weights_sha256']!=item['trials'][label]['metadata']['weights_sha256']:
                raise ValueError('Trial changed after validation selection.')
            model.to(device);pred=m.infer(model,td);del model
            result['scores'][label]=metrics(y,pred)
            actual_chosen=np.take_along_axis(y,pred.argmin(2)[:,:,None],2).squeeze(2)
            per_origin[label]=(actual_chosen==y.min(2)).mean(1)
            np.savez_compressed(HERE/f'{name}_{label}_horizon.npz',**m.horizon_scores(y,pred),run_id=meta['run_id'],origins=td.origins)
        result['delta_pp']=(result['scores'][chosen]['correct_choice_rate']-result['scores']['original']['correct_choice_rate'])*100
        delta=per_origin[chosen]-per_origin['original']
        result['paired_origins']=dict(improved=int((delta>0).sum()),worsened=int((delta<0).sum()),unchanged=int((delta==0).sum()),
            median_delta_pp=float(np.median(delta)*100))
        results[name]=result;print(f'TEST {name}: {json.dumps(result,ensure_ascii=False)}',flush=True)
    check(protocol)
    if digest!=m.sha(HERE/'selection.json'):raise ValueError('Selection changed during test.')
    p.atomic_json(HERE/'comparison.json',dict(models=results,test_origins=len(td),steps=2880,selection_sha256=digest,
        data_and_generator_unchanged=True,production_weights_unchanged=True,test_used_for_selection=False,
        caveat='Exploratory comparison on previously inspected overlapping test months; candidates are not activated.'))
    # Refresh the application's CURRENT model metrics, adding P95 without replacing any weights.
    m.evaluate_comparison(progress=lambda message:print(message,flush=True));check(protocol)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['search','refine','assess']);args=parser.parse_args()
    {'search':search,'refine':refine,'assess':assess}[args.action]()
