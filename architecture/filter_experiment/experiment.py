"""Matched warm-start training; search uses only train/validation, assessment is separate."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
import pipeline as p
from model import MODEL_NAMES
from forecast_contract import MODEL_WINDOWS
from history_windows import HistoryWindows,WindowDataset
from ttm.calendar_features import calendar_tensor
from ttm_tuning.methods import InteractionForecaster,delay_and_choice_loss,selection_key
from ttm_tuning.experiment import (setup,score,predictions,restore_candidate as restore_tuned,
                                   feature_cache,EXPECTED_DATA)
from .methods import ALPHA,Views,EncodedViews,add_second_view,DualARIMA

HERE=Path(__file__).resolve().parent
RESULTS=HERE/'results'
BASELINES=HERE/'baselines'
FAMILIES=tuple(MODEL_NAMES)
MODES=('raw','duplicate','ema')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def protected():
    files=list(p.DATA.rglob('*'))
    files=[f for f in files if f.is_file() and f.suffix in ('.csv','.json','.py','.md')]
    for family in FAMILIES:
        files.extend(p.model_paths(model_name=family))
    files.extend([p.ROOT/'ttm_tuning/selection.json'])
    selected=json.loads((p.ROOT/'ttm_tuning/selection.json').read_text(encoding='utf-8'))
    for family,spec in selected['families'].items():
        files.append(p.ROOT/'ttm_tuning/results'/family/spec['recipe']['name']/'best_state.pt')
    return {str(f.relative_to(p.ROOT.parent)):sha(f) for f in files}


def structure(family,mode='raw'):
    if family=='arima':
        return p.create_forecaster(family,pretrained=False) if mode=='raw' else DualARIMA()
    model=p.create_forecaster(family,pretrained=False,legacy=True)
    if family.startswith('ttm_'):
        model=InteractionForecaster.from_standard(model)
    return model if mode=='raw' else add_second_view(model,family)


def snapshot():
    tuned=json.loads((p.ROOT/'ttm_tuning/selection.json').read_text(encoding='utf-8'))
    for family in FAMILIES:
        directory=BASELINES/family
        directory.mkdir(parents=True,exist_ok=True)
        if (directory/'state.pt').exists():
            continue
        if family.startswith('ttm_'):
            model=restore_tuned(family,tuned['families'][family],device='cpu')
            lineage=dict(kind='latest validation-selected tuning',selection_sha256=sha(p.ROOT/'ttm_tuning/selection.json'),
                         source_state_sha256=tuned['families'][family]['state_sha256'])
        else:
            model,metadata=p.load_model(model_name=family)
            lineage=dict(kind='desktop published checkpoint',run_id=metadata['run_id'],source_state_sha256=metadata['weights_sha256'])
        torch.save(model.state_dict(),directory/'state.pt')
        p.atomic_json(directory/'lineage.json',dict(family=family,state_sha256=sha(directory/'state.pt'),**lineage))


def parent(family):
    model=structure(family)
    lineage=json.loads((BASELINES/family/'lineage.json').read_text(encoding='utf-8'))
    path=BASELINES/family/'state.pt'
    if sha(path)!=lineage['state_sha256']:
        raise ValueError('Parent snapshot changed.')
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
    return model.eval()


def source(split):
    x,y,t=p.load_split(split,window_size=1536,include_origins=True)
    return x,np.asarray(y,dtype=np.float64),t


def data(src,family,mode):
    x,y,t=src
    history=HistoryWindows(x.values,x.origins,MODEL_WINDOWS[family])
    return WindowDataset(Views(history,mode),y,calendar_tensor(t))


def save_state(model,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    torch.save({k:v.detach().cpu().clone() for k,v in model.state_dict().items()},path)


def fit(family,mode,train_data,val_data,baseline):
    setup()
    model=parent(family)
    if mode!='raw':
        model=add_second_view(model,family)
    device='cpu' if family=='gru' else 'cuda'
    model.to(device)
    setup()
    linear=family.endswith('linear')
    batch=512 if linear else 128 if family=='gru' else 64
    limit,patience=(15,4) if family!='ttm_r2_full' else (10,3)
    head_lr=.001 if family=='gru' else .0005
    params=[v for v in model.parameters() if v.requires_grad]
    if family=='ttm_r2_full':
        heads=list(model.backbone.head.parameters())+list(model.calendar.parameters())
        if mode!='raw':
            heads+=list(model.backbone.smooth_head.parameters())
        ids={id(v) for v in heads}
        params=[dict(params=[v for v in params if id(v) not in ids],lr=.00002),dict(params=heads,lr=head_lr)]
    optimizer=torch.optim.Adam(params,lr=head_lr)
    scaler=torch.amp.GradScaler('cuda') if family=='ttm_r2_full' else None
    loader=DataLoader(train_data,batch_size=batch,shuffle=True,drop_last=False,
                      generator=torch.Generator().manual_seed(42))
    validation=DataLoader(val_data,batch_size=512 if linear else batch)
    directory=RESULTS/family/mode
    directory.mkdir(parents=True,exist_ok=True)
    path=directory/'state.pt'
    best,best_epoch,stale=baseline,0,0
    trained_best,trained_epoch,trained_eligible=None,None,None
    save_state(model,path)
    history=[]
    started=time.monotonic()
    for epoch in range(1,limit+1):
        tick=time.monotonic(); model.train()
        total_loss,total_mse=0.,0.
        for x,y,c in loader:
            optimizer.zero_grad(set_to_none=True)
            x,y,c=x.to(device),y.to(device),c.to(device)
            with torch.autocast(device_type=device,dtype=torch.float16,enabled=scaler is not None):
                pred=model.forward_encoded(x,c) if linear else model(x,c)
                loss=delay_and_choice_loss(pred,y,choice_weight=0. if family=='gru' else .02)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite training loss.')
            if scaler is None:
                loss.backward()
            else:
                scaler.scale(loss).backward(); scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_((v for v in model.parameters() if v.requires_grad),1.)
            if scaler is None:
                optimizer.step()
            else:
                scaler.step(optimizer); scaler.update()
            total_loss+=loss.item()*len(y)
            total_mse+=(pred.float()-y).square().mean().item()*len(y)
        current=score(val_data.target.numpy(),predictions(model,validation))
        eligible=(current['mean_mae_seconds']<=baseline['mean_mae_seconds']*1.10 and
                  current['mean_extra_delay_minutes']<=baseline['mean_extra_delay_minutes']*1.10)
        # Keep actual learned filter weights even when the parent remains better.
        # Otherwise epoch-zero fallback would hide the outcome of the experiment.
        if trained_best is None or selection_key(current)>selection_key(trained_best):
            trained_best,trained_epoch,trained_eligible=current,epoch,eligible
            save_state(model,directory/'trained_state.pt')
        if eligible and selection_key(current)>selection_key(best):
            best,best_epoch,stale=current,epoch,0
            save_state(model,path)
        else:
            stale+=1
        history.append(dict(epoch=epoch,train_mse=total_mse/len(train_data),train_objective=total_loss/len(train_data),
                            validation_mse=current['mse'],validation_accuracy=current['correct_choice_rate'],
                            validation_regret_minutes=current['mean_extra_delay_minutes'],eligible=eligible))
        p.atomic_json(directory/'history.json',history)
        print(f'{family}/{mode} {epoch}/{limit}: validation {current["correct_choice_rate"]:.3%}; '
              f'MAE {current["mean_mae_seconds"]:.3f}s; best={best_epoch}; {time.monotonic()-tick:.1f}s',flush=True)
        if stale>=patience:
            break
    result=dict(family=family,mode=mode,best_epoch=best_epoch,epochs=len(history),validation=best,
                seconds=round(time.monotonic()-started,2),state_sha256=sha(path),test_used_for_selection=False,
                seed=42,batch_size=batch,max_epochs=limit,patience=patience,
                trainable_parameters=sum(v.numel() for v in model.parameters() if v.requires_grad),
                total_parameters=sum(v.numel() for v in model.parameters()),
                parent_state_sha256=sha(BASELINES/family/'state.pt'),
                trained_validation=trained_best,trained_best_epoch=trained_epoch,trained_eligible=trained_eligible,
                trained_state_sha256=sha(directory/'trained_state.pt'))
    p.atomic_json(directory/'result.json',result)
    del model,optimizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def arima_search(train_src,val_src):
    from arima_training import fit_arima
    train_windows=data(train_src,'arima','ema').history
    val_windows=data(val_src,'arima','ema').history
    train=np.asarray([train_windows[i] for i in range(len(train_src[1]))],dtype=np.float64)
    validation=np.asarray([val_windows[i] for i in range(len(val_src[1]))],dtype=np.float64)
    raw,raw_info=fit_arima(train[...,:3],validation[...,:3],val_src[1],lambda m:print(m,flush=True),None)
    smooth,smooth_info=fit_arima(train[...,3:],validation[...,3:],val_src[1],lambda m:print('Smoothed '+m,flush=True),None)
    base=parent('arima')
    with torch.inference_mode():
        a=raw(torch.as_tensor(validation[...,:3])).numpy()
        b=smooth(torch.as_tensor(validation[...,3:])).numpy()
        baseline=score(val_src[1],base(torch.as_tensor(validation[...,:3])).numpy())
    candidates=[]
    for weight in (0.,.25,.5,.75,1.):
        metric=score(val_src[1],(1-weight)*a+weight*b)
        if metric['mean_mae_seconds']<=baseline['mean_mae_seconds']*1.10 and metric['mean_extra_delay_minutes']<=baseline['mean_extra_delay_minutes']*1.10:
            candidates.append((weight,metric))
    weight,metric=max(candidates,key=lambda x:selection_key(x[1]))
    result={}
    for mode in MODES:
        model=raw if mode=='raw' else DualARIMA()
        if mode!='raw':
            model.raw.load_state_dict(raw.state_dict())
            model.smooth.load_state_dict((raw if mode=='duplicate' else smooth).state_dict())
            model.smooth_weight.fill_(weight if mode=='ema' else .5)
        directory=RESULTS/'arima'/mode
        save_state(model,directory/'state.pt')
        item=dict(family='arima',mode=mode,validation=metric if mode=='ema' else score(val_src[1],a),
                  best_epoch=None,epochs=0,seconds=0.,test_used_for_selection=False,state_sha256=sha(directory/'state.pt'),
                  raw_order=raw_info['selected_order'],smooth_order=smooth_info['selected_order'],
                  smooth_weight=weight if mode=='ema' else .5 if mode=='duplicate' else 0.,
                  validation_blend_candidates=[dict(weight=w,metrics=m) for w,m in candidates])
        p.atomic_json(directory/'result.json',item)
        result[mode]=item
    return baseline,result


def search():
    setup()
    if not torch.cuda.is_available():
        raise ValueError('This fixed-budget experiment expects the configured CUDA environment.')
    if p.csv_digest(p.DATA/'traffic_delays.csv')!=EXPECTED_DATA:
        raise ValueError('Unexpected dataset.')
    snapshot()
    protocol=dict(dataset_sha256_lf=EXPECTED_DATA,protected_files=protected(),alpha=ALPHA,seed=42,
        horizon_days=30,split='70/15/15',common_history=1536,modes=list(MODES),
        initialization='Warm start: published GRU/ARIMA and latest validation-selected tuned TTM weights; reset optimizer',
        filter='EMA with adjust=False; seed first real point; reset at each history window; no future inputs',
        labels='Original unfiltered t+30d delays',selection='validation accuracy, regret, MSE; parent epoch 0 eligible',
        validation_mae_and_regret_guard_multiplier=1.10,
        linear_and_gru_budget=dict(max_epochs=15,patience=4),full_budget=dict(max_epochs=10,patience=3,batch_size=64),
        arima='Two independently fitted ARIMA branches, orders by validation MSE, blend by validation accuracy',
        test_used_for_selection=False,caveat='Exploratory: test has already been viewed in earlier work.')
    if (HERE/'protocol.json').exists():
        if json.loads((HERE/'protocol.json').read_text(encoding='utf-8'))!=protocol:
            raise ValueError('Frozen protocol differs.')
    else:
        p.atomic_json(HERE/'protocol.json',protocol)
    train_src,val_src=source('train'),source('validation')
    summaries={};selection={}
    cache=p.ROOT/'.runtime/filter-features'
    cache.mkdir(parents=True,exist_ok=True)
    for family in ('gru','ttm_r2_linear','ttm_r2_full','arima'):
        if family=='arima':
            baseline,results=arima_search(train_src,val_src)
        else:
            baseline_model=parent(family).to('cpu' if family=='gru' else 'cuda')
            baseline=score(val_src[1],predictions(baseline_model,DataLoader(data(val_src,family,'raw'),batch_size=128)))
            caches={}
            if family.endswith('linear'):
                for split,src in (('train',train_src),('validation',val_src)):
                    for view in ('raw','smooth'):
                        cached=feature_cache(baseline_model,data(src,family,view),cache/f'{split}_{view}.npy')
                        caches[split,view]=cached.history
            del baseline_model
            results={}
            for mode in MODES:
                td,vd=data(train_src,family,mode),data(val_src,family,mode)
                if family.endswith('linear'):
                    for split,ds in (('train',td),('validation',vd)):
                        ds.history=EncodedViews(caches[split,'raw'],None if mode=='raw' else
                                               caches[split,'raw' if mode=='duplicate' else 'smooth'])
                        ds.encoded=True
                path=RESULTS/family/mode/'result.json'
                results[mode]=json.loads(path.read_text(encoding='utf-8')) if path.exists() else fit(family,mode,td,vd,baseline)
        summaries[family]=dict(parent_validation=baseline,candidates=results)
        selection[family]=max(results,key=lambda m:selection_key(results[m]['validation']))
        p.atomic_json(HERE/'training_results.json',summaries)
        print('VALIDATION WINNER',family,selection[family],flush=True)
    if protected()!=protocol['protected_files']:
        raise ValueError('Protected files changed during training.')
    p.atomic_json(HERE/'selection.json',dict(families=selection,test_used_for_selection=False,
                                           selected_before_test=True,results=summaries))


def restore(family,mode,device='cpu',checkpoint='selected'):
    if checkpoint not in ('selected','trained'):
        raise ValueError('Unknown checkpoint kind.')
    path=RESULTS/family/mode/('trained_state.pt' if checkpoint=='trained' else 'state.pt')
    result=json.loads((path.parent/'result.json').read_text(encoding='utf-8'))
    if sha(path)!=result['trained_state_sha256' if checkpoint=='trained' else 'state_sha256']:
        raise ValueError('Checkpoint checksum mismatch.')
    model=structure(family,mode)
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
    return model.to(device).eval()


def assess():
    setup()
    protocol=json.loads((HERE/'protocol.json').read_text(encoding='utf-8'))
    selection=json.loads((HERE/'selection.json').read_text(encoding='utf-8'))
    if protected()!=protocol['protected_files']:
        raise ValueError('Protected inputs changed.')
    test=source('test')
    result=dict(selection_sha256=sha(HERE/'selection.json'),models={},test_used_for_selection=False)
    for family in FAMILIES:
        device='cuda' if family.startswith('ttm_') and torch.cuda.is_available() else 'cpu'
        variants=[('parent','parent'),*((m,'selected') for m in MODES)]
        if family!='arima':
            variants.extend((m,'trained') for m in MODES)
        for mode,checkpoint in variants:
            label=mode if checkpoint!='trained' else mode+'_trained'
            model=parent(family).to(device) if mode=='parent' else restore(family,mode,device,checkpoint)
            ds=data(test,family,'raw' if mode=='parent' else mode)
            if family=='arima':
                chunks=[]
                with torch.inference_mode():
                    for x,_,_ in DataLoader(ds,batch_size=512):
                        chunks.append(model(x.double()).numpy())
                pred=np.concatenate(chunks)
            else:
                pred=predictions(model,DataLoader(ds,batch_size=64 if family.startswith('ttm_') else 512))
            result['models'][f'{family}/{label}']=score(test[1],pred)
            np.savez_compressed(RESULTS/f'{family}_{label}_test.npz',prediction=pred,actual=test[1],origins=np.asarray(test[2]))
            print(f'TEST {family}/{label}: {result["models"][f"{family}/{label}"]["correct_choice_rate"]:.3%}',flush=True)
            del model
    if protected()!=protocol['protected_files']:
        raise ValueError('Protected inputs changed during assessment.')
    p.atomic_json(HERE/'assessment.json',result)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['search','assess'])
    args=parser.parse_args()
    (search if args.stage=='search' else assess)()
