"""Continuation from active weights, or the pinned parent on a fresh checkout."""
from __future__ import annotations
from datetime import datetime,timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import time
import uuid
import numpy as np
import torch
from torch.utils.data import DataLoader
from history_windows import WindowDataset
from ttm.calendar_features import calendar_tensor
from .model import convert_state,FullForecaster
from .rules import TRAINING,objective,rank,eligible

HERE=Path(__file__).resolve().parent
NAME='ttm_r2_full'


def initial_model():
    import pipeline as p
    paths=p.model_paths(model_name=NAME)
    if any(path.exists() for path in paths):
        model,metadata=p.load_model(model_name=NAME)
        if isinstance(model,FullForecaster):
            return model,dict(kind='active_checkpoint',run_id=metadata['run_id'],weights_sha256=metadata['weights_sha256'])
        state=convert_state(model.state_dict())
        lineage=dict(kind='legacy_active_checkpoint',run_id=metadata['run_id'],weights_sha256=metadata['weights_sha256'])
    else:
        content=(HERE/'parent.pt').read_bytes()
        spec=json.loads((HERE/'parent.json').read_text(encoding='utf-8'))
        if hashlib.sha256(content).hexdigest()!=spec['sha256']:
            raise ValueError('Повреждены исходные веса режима TTM Full.')
        import io
        state=convert_state(torch.load(io.BytesIO(content),map_location='cpu',weights_only=True))
        lineage=dict(kind='pinned_parent',weights_sha256=spec['sha256'])
    model=p.create_forecaster(NAME,pretrained=False)
    missing,unexpected=model.load_state_dict(state,strict=False)
    if unexpected or set(missing)!={'backbone.aux_head.weight','backbone.aux_head.bias'}:
        raise ValueError('Несовместимые исходные веса TTM Full.')
    return model.eval(),lineage


def measure(model,loader,cancel=None):
    import pipeline as p
    model.eval();device=next(model.parameters()).device
    actual,predicted=[],[]
    with torch.inference_mode():
        for x,y,c in loader:
            if cancel is not None and cancel.is_set():
                raise ValueError('Обучение отменено. Прежние веса сохранены.')
            predicted.append(model(x.to(device),c.to(device)).float().cpu().numpy())
            actual.append(y.numpy())
    actual,predicted=np.concatenate(actual),np.concatenate(predicted)
    actual=getattr(loader.dataset,'original_targets',actual)
    m=p.metrics(actual,predicted)
    m.update(mse=float(np.mean((actual.astype(float)-predicted)**2)),
             mean_mae_seconds=float(np.abs(actual.astype(float)-predicted).mean()*60))
    return m


def train_epoch(model,loader,optimizer,scaler,cancel):
    model.train();device=next(model.parameters()).device
    total_mse,total_objective=0.,0.
    for x,y,c in loader:
        if cancel is not None and cancel.is_set():
            raise ValueError('Обучение отменено. Прежние веса сохранены.')
        optimizer.zero_grad(set_to_none=True)
        x,y,c=x.to(device),y.to(device),c.to(device)
        with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=scaler is not None):
            pred=model(x,c);loss=objective(pred,y)
        if not torch.isfinite(loss):
            raise ValueError('Обучение TTM Full дало неконечную ошибку.')
        if scaler is None:
            loss.backward()
        else:
            scaler.scale(loss).backward();scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(),TRAINING['gradient_clip_norm'])
        if scaler is None:
            optimizer.step()
        else:
            scaler.step(optimizer);scaler.update()
        total_mse+=(pred.float()-y).square().mean().item()*len(y)
        total_objective+=loss.item()*len(y)
    return total_mse/len(loader.dataset),total_objective/len(loader.dataset)


def train_full(progress=None,cancel=None,output_directory=None):
    import pipeline as p
    report=progress or (lambda message:None)
    config=p.configuration(NAME);settings=config['training']
    random.seed(settings['seed']);np.random.seed(settings['seed']);torch.manual_seed(settings['seed'])
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    hashes=dict(csv=p.csv_digest(p.DATA/'traffic_delays.csv'),provenance=hashlib.sha256((p.DATA/'provenance.json').read_bytes()).hexdigest())
    report('TTM Full: исходная история без сглаживания. Загружаю только train и validation.')
    train_x,train_y,train_t=p.load_split('train',include_origins=True,window_size=1536)
    val_x,val_y,val_t=p.load_split('validation',include_origins=True,window_size=1536)
    td=WindowDataset(train_x,train_y,calendar_tensor(train_t));vd=WindowDataset(val_x,val_y,calendar_tensor(val_t))
    td.original_targets=np.asarray(train_y,dtype=float);vd.original_targets=np.asarray(val_y,dtype=float)
    batch=settings['batch_size']
    train_loader=DataLoader(td,batch_size=batch,shuffle=True,drop_last=False,
                            generator=torch.Generator().manual_seed(settings['seed']))
    val_loader=DataLoader(vd,batch_size=batch)
    model,lineage=initial_model()
    device='cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)
    started=time.monotonic()
    label='исходных проверенных весов' if lineage['kind']=='pinned_parent' else 'сохранённых весов'
    report(f'TTM Full: устройство {device}; дообучение из {label}.')
    baseline=measure(model,val_loader,cancel)
    report('Оцениваю начальные веса на train для точки 0 графика обучения.')
    train_baseline=measure(model,DataLoader(td,batch_size=batch),cancel)
    # Match the experimental dropout and data-order seeds after model creation.
    random.seed(settings['seed']);np.random.seed(settings['seed']);torch.manual_seed(settings['seed'])
    head=list(model.backbone.head.parameters())+list(model.backbone.aux_head.parameters())+list(model.calendar.parameters())
    ids={id(v) for v in head}
    optimizer=torch.optim.Adam([dict(params=[v for v in model.parameters() if id(v) not in ids],lr=settings['learning_rate']),
                                dict(params=head,lr=settings['head_learning_rate'])])
    scaler=torch.amp.GradScaler('cuda') if device=='cuda' else None
    settings.update(mixed_precision='float16' if scaler is not None else None,initial_state_in_history=True)
    run=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8]
    result_base=Path(output_directory)/'training_results' if output_directory else p.ROOT/'results'/NAME
    run_dir=result_base/'runs'/run
    staged=run_dir/'model'
    destination=Path(output_directory) if output_directory else p.default_model_directory(NAME)
    sources=['pipeline.py','model.py','forecast_contract.py','ttm/calendar_features.py','ttm/long_history.py',
             'ttm_full_runtime/model.py','ttm_full_runtime/rules.py','ttm_full_runtime/training.py','ttm_full_runtime/parent.json']
    metadata=dict(artifact_version=1,run_id=run,created_at_utc=datetime.now(timezone.utc).isoformat(),
        input=config['input'],model=config['model'],training=settings,initialization=lineage,baseline_validation=baseline,
        csv_sha256_lf=hashes['csv'],provenance_sha256=hashes['provenance'],
        train_examples=len(td),validation_examples=len(vd),test_used_for_selection=False,
        total_parameters=sum(v.numel() for v in model.parameters()),trainable_parameters=sum(v.numel() for v in model.parameters() if v.requires_grad),
        training_device=device,cpu_threads=2,versions={k:importlib.metadata.version(k) for k in ('torch','numpy','pandas','matplotlib')},
        code=p.code_version(),source_hash_line_endings='LF',source_sha256={s:hashlib.sha256((p.ROOT/s).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for s in sources})
    best,best_epoch=baseline,0
    def publish_stage(epoch,metric):
        p.save_model(model,{**metadata,'best_epoch':epoch,'validation_mse':metric['mse'],
                           'validation_accuracy':metric['correct_choice_rate'],'validation_metrics':metric},staged)
    publish_stage(0,baseline)
    def row(epoch,train_mse,train_objective,metric):
        return dict(epoch=epoch,train_mse=train_mse,train_objective=train_objective,validation_mse=metric['mse'],
                    validation_accuracy=metric['correct_choice_rate'],validation_mae_seconds=metric['mean_mae_seconds'],
                    validation_regret_seconds=metric['mean_extra_delay_minutes']*60,eligible=eligible(metric,baseline))
    history=[row(0,train_baseline['mse'],None,baseline)]
    trained_best,stale=None,0
    for epoch in range(1,settings['max_epochs']+1):
        train_mse,train_objective=train_epoch(model,train_loader,optimizer,scaler,cancel)
        metric=measure(model,val_loader,cancel)
        if trained_best is None or rank(metric)>rank(trained_best):
            trained_best,stale=metric,0
        else:
            stale+=1
        if eligible(metric,baseline) and rank(metric)>rank(best):
            best,best_epoch=metric,epoch;publish_stage(epoch,metric)
        history.append(row(epoch,train_mse,train_objective,metric))
        p.atomic_json(run_dir/'training_history.json',history)
        report(f'Эпоха {epoch}/{settings["max_epochs"]}: MSE train={train_mse:.6f}; validation={metric["mse"]:.6f}; '
               f'верный выбор {metric["correct_choice_rate"]:.2%}; лучшие веса={best_epoch}')
        if epoch>=settings['min_epochs'] and stale>=settings['early_stopping_patience']:
            break
    if cancel is not None and cancel.is_set():
        raise ValueError('Обучение отменено. Прежние веса сохранены.')
    if hashes!=dict(csv=p.csv_digest(p.DATA/'traffic_delays.csv'),provenance=hashlib.sha256((p.DATA/'provenance.json').read_bytes()).hexdigest()):
        raise ValueError('Данные изменились во время обучения; веса не опубликованы.')
    p.load_model(staged,NAME)
    from plotting import save_learning_curve
    curve=save_learning_curve(history,run_dir/'learning_curve.png',model_name=NAME)
    for source_path,target in zip(p.model_paths(staged),p.model_paths(destination)):
        p.atomic_bytes(target,source_path.read_bytes())
    summary=dict(model_name=NAME,run_id=run,best_epoch=best_epoch,validation_mse=best['mse'],validation_accuracy=best['correct_choice_rate'],
                 epochs=len(history)-1,seconds=round(time.monotonic()-started,2),model_directory=str(destination.resolve()),
                 history=str((run_dir/'training_history.json').resolve()),learning_curve=str(curve),test_used_for_selection=False,
                 retained_initial_weights=best_epoch==0,
                 stop_reason='ранняя остановка' if epoch>=settings['min_epochs'] and stale>=settings['early_stopping_patience'] else 'достигнут максимум эпох')
    p.atomic_json(run_dir/'training_summary.json',summary);p.atomic_json(result_base/'latest_training.json',summary)
    report('TTM Full готова. '+('Начальные веса оказались лучше и сохранены.' if best_epoch==0 else 'Опубликованы лучшие веса по validation.'))
    return summary
