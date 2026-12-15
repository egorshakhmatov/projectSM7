"""Fixed EMA grid, matched controls and a frozen validation decision before test."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
import pipeline as p
from history_windows import HistoryWindows,WindowDataset
from ttm.calendar_features import calendar_tensor
from ttm_tuning.experiment import setup,score,predictions,EXPECTED_DATA
from ttm_tuning.methods import delay_and_choice_loss,selection_key
from filter_experiment.methods import Views,add_second_view,ema
from filter_experiment.experiment import (parent as previous_parent,protected as previous_protected,
                                         source,structure,sha,save_state)

HERE=Path(__file__).resolve().parent
RESULTS=HERE/'results'
FAMILY='ttm_r2_full'
ALPHAS=(.05,.10,.25,.50,.75,1.)
SETTINGS=dict(batch_size=128,max_epochs=12,min_epochs=5,patience=3,
              encoder_lr=.00002,head_lr=.0005,choice_weight=.02,temperature_minutes=.10,
              gradient_clip=1.,maximum_error_multiplier=1.10)


def key_for(alpha):
    return 'identity' if alpha==1 else f'ema_{round(alpha*100):02d}'


def protected():
    result=previous_protected()
    paths=[p.ROOT/'filter_experiment'/f for f in ('selection.json','training_results.json','protocol.json','methods.py')]
    paths.extend(p.ROOT/'filter_experiment/results/ttm_r2_full/ema'/f for f in ('state.pt','trained_state.pt','result.json'))
    paths.extend(p.ROOT/'filter_experiment/baselines/ttm_r2_full'/f for f in ('state.pt','lineage.json'))
    paths.extend(p.ROOT/f for f in ('pipeline.py','model.py','forecast_contract.py','ttm/calendar_features.py',
                                 'ttm/long_history.py','ttm_tuning/methods.py','history_windows.py'))
    result.update({str(f.relative_to(p.ROOT.parent)):sha(f) for f in paths})
    return result


def fresh_parent():
    path=HERE/'baselines/parent.pt'
    model=structure(FAMILY,'raw')
    info=json.loads((HERE/'baselines/lineage.json').read_text(encoding='utf-8'))
    if sha(path)!=info['sha256']:
        raise ValueError('Parent snapshot changed.')
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
    return model.eval()


def data(src,alpha):
    x,y,t=src
    history=HistoryWindows(x.values,x.origins,1536)
    mode='raw' if alpha is None else 'ema'
    return WindowDataset(Views(history,mode,alpha=alpha if alpha is not None else .25),y,calendar_tensor(t))


def features_for_prediction(history,alpha):
    raw=np.asarray(history,dtype=np.float32)
    return raw if alpha is None else np.concatenate((raw,ema(raw,alpha).astype(np.float32)),axis=1)


def eligible(metric,baseline):
    return (metric['mean_mae_seconds']<=baseline['mean_mae_seconds']*SETTINGS['maximum_error_multiplier'] and
            metric['mean_extra_delay_minutes']<=baseline['mean_extra_delay_minutes']*SETTINGS['maximum_error_multiplier'])


def fit(alpha,seed,train_src,val_src,baseline):
    setup(seed)
    model=add_second_view(fresh_parent(),FAMILY).cuda()
    setup(seed)
    head=list(model.backbone.head.parameters())+list(model.backbone.smooth_head.parameters())+list(model.calendar.parameters())
    ids={id(v) for v in head}
    optimizer=torch.optim.Adam([dict(params=[v for v in model.parameters() if id(v) not in ids],lr=SETTINGS['encoder_lr']),
                                dict(params=head,lr=SETTINGS['head_lr'])])
    scaler=torch.amp.GradScaler('cuda')
    td,vd=data(train_src,alpha),data(val_src,alpha)
    loader=DataLoader(td,batch_size=SETTINGS['batch_size'],shuffle=True,drop_last=False,
                      generator=torch.Generator().manual_seed(seed))
    validation=DataLoader(vd,batch_size=SETTINGS['batch_size'])
    directory=RESULTS/f'{key_for(alpha)}_seed{seed}'
    directory.mkdir(parents=True,exist_ok=True)
    best,best_epoch=baseline,0
    trained_best,trained_epoch=None,None
    stale=0; history=[];started=time.monotonic()
    save_state(model,directory/'state.pt')
    for epoch in range(1,SETTINGS['max_epochs']+1):
        tick=time.monotonic();model.train()
        mse_total,objective_total=0.,0.
        for x,y,c in loader:
            optimizer.zero_grad(set_to_none=True)
            x,y,c=x.cuda(),y.cuda(),c.cuda()
            with torch.autocast('cuda',dtype=torch.float16):
                pred=model(x,c)
                objective=delay_and_choice_loss(pred,y,choice_weight=SETTINGS['choice_weight'],
                                                temperature=SETTINGS['temperature_minutes'])
            if not torch.isfinite(objective):
                raise ValueError('Nonfinite training loss.')
            scaler.scale(objective).backward();scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(),SETTINGS['gradient_clip'])
            scaler.step(optimizer);scaler.update()
            mse_total+=(pred.float()-y).square().mean().item()*len(y)
            objective_total+=objective.item()*len(y)
        metric=score(val_src[1],predictions(model,validation))
        allowed=eligible(metric,baseline)
        # Patience follows the positive-epoch candidate, allowing a new branch to
        # adapt even while the old parent remains the safer final choice.
        if trained_best is None or selection_key(metric)>selection_key(trained_best):
            trained_best,trained_epoch,stale=metric,epoch,0
            save_state(model,directory/'trained_state.pt')
        else:
            stale+=1
        if allowed and selection_key(metric)>selection_key(best):
            best,best_epoch=metric,epoch
            save_state(model,directory/'state.pt')
        history.append(dict(epoch=epoch,train_mse=mse_total/len(td),train_objective=objective_total/len(td),
                            validation_mse=metric['mse'],validation_accuracy=metric['correct_choice_rate'],
                            validation_mae_seconds=metric['mean_mae_seconds'],
                            validation_regret_seconds=metric['mean_extra_delay_minutes']*60,eligible=allowed))
        p.atomic_json(directory/'history.json',history)
        print(f'{key_for(alpha)} seed={seed} {epoch}/{SETTINGS["max_epochs"]}: '
              f'validation={metric["correct_choice_rate"]:.3%}; MAE={metric["mean_mae_seconds"]:.3f}s; '
              f'best safe={best_epoch}; best trained={trained_epoch}; {time.monotonic()-tick:.1f}s',flush=True)
        if epoch>=SETTINGS['min_epochs'] and stale>=SETTINGS['patience']:
            break
    result=dict(alpha=alpha,seed=seed,run=directory.name,epochs=len(history),best_epoch=best_epoch,validation=best,
                trained_best_epoch=trained_epoch,trained_validation=trained_best,
                trained_eligible=eligible(trained_best,baseline),seconds=round(time.monotonic()-started,2),
                state_sha256=sha(directory/'state.pt'),trained_state_sha256=sha(directory/'trained_state.pt'),
                parent_sha256=sha(HERE/'baselines/parent.pt'),test_used_for_selection=False)
    p.atomic_json(directory/'result.json',result)
    del model,optimizer
    torch.cuda.empty_cache()
    return result


def validate_sources(protocol):
    if protected()!=protocol['protected_files'] or p.csv_digest(p.DATA/'traffic_delays.csv')!=EXPECTED_DATA:
        raise ValueError('Data, generator, prior models or shared implementation changed.')


def search():
    setup()
    if not torch.cuda.is_available():
        raise ValueError('Use the configured CUDA environment for this fixed-budget Full search.')
    baseline_dir=HERE/'baselines';baseline_dir.mkdir(parents=True,exist_ok=True)
    if not (baseline_dir/'parent.pt').exists():
        model=previous_parent(FAMILY)
        save_state(model,baseline_dir/'parent.pt')
        p.atomic_json(baseline_dir/'lineage.json',dict(sha256=sha(baseline_dir/'parent.pt'),
            source='filter_experiment/baselines/ttm_r2_full: latest tuned model without EMA; not old filtered test winner'))
    protocol=dict(dataset_sha256_lf=EXPECTED_DATA,protected_files=protected(),alphas=list(ALPHAS),settings=SETTINGS,
        seed=42,confirmation_seed=43,confirmation_rule='If primary validation winner is a filter: repeat it and identity with seed 43; do not reselect alpha on test',
        initialization='Same tuned no-filter parent per run; zero second-view head; optimizer reset',
        horizon_days=30,split='70/15/15',window=1536,examples=dict(train=44708,validation=6111,test=6112),
        filter='Causal window-reset EMA, raw plus filtered inputs; alpha=1 identity capacity control',
        labels='Original unfiltered future delays',selection='maximum validation accuracy then minimum regret then MSE, with 10% MAE/regret guard; parent eligible',
        early_stopping='Minimum five epochs, patience on best positive-epoch validation score; parent fallback remains eligible',
        difference_from_previous='Common batch size 128 (was 64), longer minimum budget and candidate-based patience; identity and alpha=.25 rerun under matched settings',
        test_used_for_selection=False,caveat='Test was viewed in previous work; results exploratory, no independent holdout claim')
    path=HERE/'protocol.json'
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8'))!=protocol:
            raise ValueError('Frozen protocol differs.')
    else:
        p.atomic_json(path,protocol)
    validate_sources(protocol)
    train_src,val_src=source('train'),source('validation')
    base=fresh_parent().cuda()
    baseline=score(val_src[1],predictions(base,DataLoader(data(val_src,None),batch_size=SETTINGS['batch_size'])))
    del base
    p.atomic_json(HERE/'baseline_validation.json',baseline)
    print(f'PARENT validation={baseline["correct_choice_rate"]:.3%}; MAE={baseline["mean_mae_seconds"]:.3f}s',flush=True)
    candidates=[]
    for alpha in ALPHAS:
        result_path=RESULTS/f'{key_for(alpha)}_seed42/result.json'
        result=json.loads(result_path.read_text(encoding='utf-8')) if result_path.exists() else fit(alpha,42,train_src,val_src,baseline)
        candidates.append(result)
        p.atomic_json(HERE/'search_results.json',dict(baseline=baseline,candidates=candidates))
        validate_sources(protocol)
    best=max(candidates,key=lambda r:selection_key(r['validation']))
    winner='parent' if selection_key(best['validation'])<=selection_key(baseline) else best['run']
    research=max((r for r in candidates if r['alpha']<1),key=lambda r:selection_key(r['trained_validation']))
    identity=next(r for r in candidates if r['alpha']==1)
    confirmation=[]
    if winner!='parent' and best['alpha']<1:
        for alpha in (best['alpha'],1.):
            result_path=RESULTS/f'{key_for(alpha)}_seed43/result.json'
            result=json.loads(result_path.read_text(encoding='utf-8')) if result_path.exists() else fit(alpha,43,train_src,val_src,baseline)
            confirmation.append(result)
    validate_sources(protocol)
    decision=dict(winner=winner,winning_result=None if winner=='parent' else best,
        best_positive_filter=research,identity=identity,baseline=baseline,confirmation=confirmation,
        candidates=candidates,test_used_for_selection=False,selected_before_test=True)
    p.atomic_json(HERE/'selection.json',decision)
    print('FROZEN VALIDATION WINNER',winner,flush=True)


def restore(run,checkpoint='selected',device='cpu'):
    if run=='parent':
        return fresh_parent().to(device).eval(),None
    result=json.loads((RESULTS/run/'result.json').read_text(encoding='utf-8'))
    name='state.pt' if checkpoint=='selected' else 'trained_state.pt'
    expected=result['state_sha256' if checkpoint=='selected' else 'trained_state_sha256']
    if sha(RESULTS/run/name)!=expected:
        raise ValueError('Checkpoint checksum mismatch.')
    model=add_second_view(structure(FAMILY,'raw'),FAMILY)
    model.load_state_dict(torch.load(RESULTS/run/name,map_location='cpu',weights_only=True),strict=True)
    return model.to(device).eval(),result['alpha']


def assess():
    setup()
    protocol=json.loads((HERE/'protocol.json').read_text(encoding='utf-8'))
    decision=json.loads((HERE/'selection.json').read_text(encoding='utf-8'))
    validate_sources(protocol)
    test=source('test')
    chosen=[('parent','parent','selected'),('identity',decision['identity']['run'],'trained'),
            ('best_positive_filter',decision['best_positive_filter']['run'],'trained'),
            ('selected',decision['winner'],'selected')]
    output=dict(selection_sha256=sha(HERE/'selection.json'),models={},evaluated={},test_used_for_selection=False)
    for label,run,checkpoint in chosen:
        device='cuda' if torch.cuda.is_available() else 'cpu'
        model,alpha=restore(run,checkpoint,device)
        pred=predictions(model,DataLoader(data(test,alpha),batch_size=128))
        output['models'][label]=score(test[1],pred)
        output['evaluated'][label]=dict(run=run,checkpoint=checkpoint,alpha=alpha)
        np.savez_compressed(RESULTS/f'{label}_test.npz',prediction=pred,actual=test[1],origins=np.asarray(test[2]))
        print(f'TEST {label}: {output["models"][label]["correct_choice_rate"]:.3%}; '
              f'MAE {output["models"][label]["mean_mae_seconds"]:.3f}s',flush=True)
        del model
    validate_sources(protocol)
    p.atomic_json(HERE/'assessment.json',output)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['search','assess'])
    a=parser.parse_args()
    (search if a.stage=='search' else assess)()
