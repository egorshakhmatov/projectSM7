"""Independent sequence artifacts: train/validation selection, monthly forecasts and test curves."""
import argparse
import csv
from datetime import datetime,timezone
import hashlib
import io
import json
from pathlib import Path
import random
import time
import uuid
import numpy as np
import torch
from torch.utils.data import DataLoader
from filelock import FileLock
import pipeline as p
from model import MODEL_NAMES,MODEL_WINDOWS
from .data import H,STEP,MonthData,future_features,load_external,seasonal
from .models import create
from .sampling_revision.sampling import SAMPLING

ROOT=Path(__file__).resolve().parent
MAX_EPOCHS=20
PATIENCE=5
STRIDE=96


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(name,directory=None):
    torch.set_num_threads(2)
    folder=Path(directory) if directory else ROOT/'models'/name
    meta=json.loads((folder/'metadata.json').read_text(encoding='utf-8'))
    if meta.get('steps')!=H or meta.get('artifact_version')!=2 or meta.get('model_name')!=name or meta['weights_sha256']!=sha(folder/'best.pt'):
        raise ValueError('Несовместимые или повреждённые месячные веса.')
    model=create(name);model.load_state_dict(torch.load(folder/'best.pt',map_location='cpu',weights_only=True))
    if any(not torch.isfinite(v).all() for v in model.state_dict().values()): raise ValueError('Веса содержат неконечные значения.')
    return model.eval(),meta


def loss(pred,actual,c_choice_weight=1.):
    a=actual.reshape(-1,3);v=pred.float().reshape(-1,3)
    ties=(a==a.min(1,keepdim=True).values).float();target=ties/ties.sum(1,keepdim=True)
    weight=1+(c_choice_weight-1)*target[:,2]
    choice=-(target*torch.log_softmax(-v/.1,1)).sum(1)
    return (v-a).square().mean()+.02*(choice*weight).sum()/weight.sum()


def infer(model,data):
    model.eval();device=next(model.parameters(),torch.empty(0)).device
    out=[]
    with torch.inference_mode():
        for x,_,c in DataLoader(data,batch_size=16):
            out.append(model(x.to(device),c.to(device)).cpu().numpy())
    return np.concatenate(out)


def targets(data): return np.stack([data.truth[i+1:i+H+1] for i in data.origins])


def score(y,pred):
    m=p.metrics(y.reshape(-1,3),pred.reshape(-1,3))
    m['mse']=float(np.square(y-pred).mean());m['mean_mae_seconds']=float(np.abs(y-pred).mean()*60)
    return m


def key(m): return m['correct_choice_rate'],-m['mean_extra_delay_minutes'],-m['mse']


def cancelled(cancel):
    if cancel is not None and cancel.is_set(): raise ValueError('Обучение отменено. Прежние месячные веса сохранены.')


def train(progress=None,cancel=None,model_name='gru',output_directory=None,restart=False,c_choice_weight=None,initial_directory=None,**unused):
    report=progress or print
    (p.ROOT/'.runtime').mkdir(exist_ok=True)
    with FileLock(str(p.ROOT/'.runtime/monthly-training.lock'),timeout=0):
        return _train(model_name,report,cancel,output_directory,restart,c_choice_weight,initial_directory)


def _train(name,report,cancel,output_directory=None,restart=False,c_choice_weight=None,initial_directory=None):
    import os
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    torch.set_num_threads(2);torch.manual_seed(42);np.random.seed(42);random.seed(42)
    torch.use_deterministic_algorithms(True)
    snapshot={str(f.relative_to(p.ROOT.parent)):sha(f) for f in p.DATA.rglob('*') if f.is_file() and '__pycache__' not in f.parts}
    rows=p.load_data();td=MonthData(rows,'train',MODEL_WINDOWS[name],stride=STRIDE)
    vd=MonthData(rows,'validation',MODEL_WINDOWS[name],stride=STRIDE);vy=targets(vd)
    report(f'{name}: train={len(td)}, validation={len(vd)}; один старт в полные сутки с чередованием часов; 2880 целей.')
    model=create(name);started=time.monotonic();run=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:6]
    stage=ROOT/'runs'/name/run;stage.mkdir(parents=True,exist_ok=True)
    history=[];initialization='fresh'
    destination=Path(output_directory) if output_directory else ROOT/'models'/name
    has_monthly=(destination/'metadata.json').exists() and not restart
    if name.startswith('ttm') and not has_monthly and initial_directory is None:
        old,oldmeta=p.load_model(model_name=name)
        model.backbone.encoder.load_state_dict(old.backbone.encoder.state_dict())
        model.backbone.decoder.load_state_dict(old.backbone.decoder.state_dict())
        initialization=dict(kind='existing_train_fitted_encoder',run_id=oldmeta['run_id'])
        del old
    if has_monthly:
        model,oldmeta=load(name,destination);initialization=dict(kind='monthly_resume',run_id=oldmeta['run_id'])
    elif initial_directory is not None:
        model,oldmeta=load(name,initial_directory);initialization=dict(kind='monthly_experiment_resume',run_id=oldmeta['run_id'])
    if c_choice_weight is None:
        c_choice_weight=oldmeta.get('training',{}).get('c_choice_weight',1.) if has_monthly else 1.
    if not np.isfinite(c_choice_weight) or c_choice_weight<1:
        raise ValueError('Вес штрафа C должен быть конечным числом не меньше 1.')
    device='cuda' if name!='arima' and torch.cuda.is_available() else 'cpu'
    if name=='arima':
        train_values=np.asarray([[float(r[k]) for k in ('delay_A','delay_B','delay_C')] for r in rows if r['split']=='train'])
        best=None;best_epoch=0
        for order in (1,2,4):
            for d in (0,1):
                cancelled(cancel);candidate=create(name);candidate.order.copy_(torch.tensor([order,d]))
                s=np.diff(train_values,axis=0) if d else train_values
                for j in range(3):
                    x=np.column_stack([np.ones(len(s)-order)]+[s[order-k-1:len(s)-k-1,j] for k in range(order)])
                    candidate.coefficients[j,:order+1].copy_(torch.from_numpy(np.linalg.lstsq(x,s[order:,j],rcond=None)[0]))
                metric=score(vy,infer(candidate,vd));report(f'ARIMA({order},{d},0): MSE validation={metric["mse"]:.6f}')
                if best is None or metric['mse']<best['mse']:
                    model,best=candidate,metric
        torch.save(model.state_dict(),stage/'best.pt');epochs=0
    else:
        model.to(device)
        params=[v for v in model.parameters() if v.requires_grad]
        backbone_ids={id(v) for v in model.backbone.parameters()} if name.startswith('ttm') else set()
        optimizer=torch.optim.Adam([dict(params=[v for v in params if id(v) not in backbone_ids],lr=5e-4),
                                    dict(params=[v for v in params if id(v) in backbone_ids],lr=2e-5)])
        scaler=torch.amp.GradScaler('cuda') if device=='cuda' else None
        loader=DataLoader(td,batch_size=16,shuffle=True,generator=torch.Generator().manual_seed(42))
        best=score(vy,infer(model,vd));baseline=best;best_epoch=0;stale=0
        torch.save(model.state_dict(),stage/'best.pt')
        history.append(dict(epoch=0,train_mse=None,validation=best))
        for epoch in range(1,MAX_EPOCHS+1):
            tick=time.monotonic();model.train();total=0.
            for x,y,c in loader:
                cancelled(cancel);optimizer.zero_grad(set_to_none=True);x,y,c=x.to(device),y.to(device),c.to(device)
                with torch.autocast(device_type=device,dtype=torch.float16,enabled=scaler is not None):
                    pred=model(x,c);objective=loss(pred,y,c_choice_weight)
                if not torch.isfinite(objective): raise ValueError('Неконечная ошибка обучения.')
                if scaler is None: objective.backward()
                else: scaler.scale(objective).backward();scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params,1.)
                if scaler is None: optimizer.step()
                else: scaler.step(optimizer);scaler.update()
                total+=(pred.float()-y).square().mean().item()*len(y)
            metric=score(vy,infer(model,vd));stale+=1
            safe=metric['mean_mae_seconds']<=baseline['mean_mae_seconds']*1.10 and metric['mean_extra_delay_minutes']<=baseline['mean_extra_delay_minutes']*1.10
            if safe and key(metric)>key(best):
                best,best_epoch,stale=metric,epoch,0;torch.save(model.state_dict(),stage/'best.pt')
            history.append(dict(epoch=epoch,train_mse=total/len(td),validation=metric))
            p.atomic_json(stage/'history.json',history)
            report(f'{name}: эпоха {epoch}/{MAX_EPOCHS}, validation {metric["correct_choice_rate"]:.2%}, MAE {metric["mean_mae_seconds"]:.3f} с, best={best_epoch}, {time.monotonic()-tick:.1f} с')
            if epoch>=5 and stale>=PATIENCE: break
        epochs=epoch
    cancelled(cancel)
    if any(sha(p.ROOT.parent/f)!=digest for f,digest in snapshot.items()): raise ValueError('Исходные данные изменились; веса не опубликованы.')
    meta=dict(artifact_version=2,steps=H,step_minutes=15,model_name=name,run_id=run,best_epoch=best_epoch,epochs=epochs,
              validation=best,validation_mse=best['mse'],seconds=time.monotonic()-started,initialization=initialization,
              window=MODEL_WINDOWS[name],train_origins=len(td),validation_origins=len(vd),origin_stride=STRIDE,sampling=SAMPLING,
              output='direct_calendar_conditioned_low_rank_month_v1' if name!='arima' else 'recursive_arima_month_v1',
              test_used_for_selection=False,csv_sha256_lf=p.csv_digest(p.DATA/'traffic_delays.csv'),
              weights_sha256=sha(stage/'best.pt'),training=dict(seed=42,max_epochs=MAX_EPOCHS,patience=PATIENCE,batch_size=16,
              criterion='MSE+.02*normalized_C_weighted_choice',c_choice_weight=float(c_choice_weight),
              selection='validation_accuracy_then_regret_then_mse_with_10percent_guards'),
              total_parameters=sum(v.numel() for v in model.parameters()),trainable_parameters=sum(v.numel() for v in model.parameters() if v.requires_grad))
    p.atomic_json(stage/'metadata.json',meta)
    destination.mkdir(parents=True,exist_ok=True)
    p.atomic_bytes(destination/'best.pt',(stage/'best.pt').read_bytes());p.atomic_json(destination/'metadata.json',meta)
    return {**meta,'learning_curve':str(stage/'history.json'),
            **({'selected_order':[*model.order.tolist(),0]} if name=='arima' else {})}


def train_all(progress=None,cancel=None):
    return {name:train(progress,cancel,model_name=name) for name in MODEL_NAMES}


def horizon_scores(y,pred):
    chosen=pred.argmin(2);selected=np.take_along_axis(y,chosen[:,:,None],2).squeeze(2)
    minimum=y.min(2)
    return dict(accuracy=(selected==minimum).mean(0),regret_seconds=(selected-minimum).mean(0)*60,
                mae_seconds=np.abs(y-pred).mean(0)*60,count=np.full(H,len(y)))


def evaluate_comparison(progress=None,output_directory=None):
    report=progress or print;torch.set_num_threads(2)
    loaded={name:load(name) for name in MODEL_NAMES};rows=p.load_data();all_metrics={};ids={}
    destination=Path(output_directory) if output_directory else ROOT/'results';destination.mkdir(parents=True,exist_ok=True)
    for name,(model,meta) in loaded.items():
        if meta['csv_sha256_lf']!=p.csv_digest(p.DATA/'traffic_delays.csv'): raise ValueError('Данные отличаются от обучения.')
        data=MonthData(rows,'test',MODEL_WINDOWS[name],stride=STRIDE);y=targets(data)
        if name!='arima' and torch.cuda.is_available(): model.cuda()
        pred=infer(model,data);base=np.stack([seasonal(data.truth,i) for i in data.origins])
        all_metrics[name]=score(y,pred);ids[name]=meta['run_id']
        all_metrics['baseline']=score(y,base)
        curves=horizon_scores(y,pred)
        np.savez_compressed(destination/(name+'_horizon.npz'),**curves,run_id=meta['run_id'],origins=data.origins)
        if name=='gru': np.savez_compressed(destination/'baseline_horizon.npz',**horizon_scores(y,base))
        report(f'{name}: test {all_metrics[name]["correct_choice_rate"]:.2%}, запусков {len(data)}, по 2880 шагов.')
    combined=dict(artifact_version=2,steps=H,groups=dict(all={name:all_metrics[name] for name in (*MODEL_NAMES,'baseline')}),
                  model_run_ids=ids,origin_stride=STRIDE,sampling=SAMPLING,test_origins=len(data),test_used_for_selection=False)
    p.atomic_json(destination/'comparison.json',combined);return combined


def evaluate(model_directory=None,output_directory=None,progress=None,model_name='gru'):
    torch.set_num_threads(2);model,meta=load(model_name,model_directory)
    data=MonthData(p.load_data(),'test',MODEL_WINDOWS[model_name],stride=STRIDE)
    y=targets(data);pred=infer(model,data);base=np.stack([seasonal(data.truth,i) for i in data.origins])
    result=dict(artifact_version=2,steps=H,model_run_id=meta['run_id'],groups=dict(all={model_name:score(y,pred),'baseline':score(y,base)}))
    if output_directory:p.atomic_json(Path(output_directory)/'metrics.json',result)
    return result


def predict(csv_path=None,at=None,model_directory=None,output_path=None,model_name='gru'):
    model,meta=load(model_name,model_directory)
    if output_path and Path(output_path).suffix.lower()!='.json': raise ValueError('Параметр output — JSON метаданных; таблица forecast.csv сохраняется рядом с основным metadata.json.')
    times,values=load_external(csv_path or p.DATA/'traffic_delays.csv')
    if at:
        cutoff=p.parse_time(at).astimezone(p.PROJECT_TZ)
        if cutoff not in times: raise ValueError('В истории нет выбранной даты t.')
        end=times.index(cutoff)+1;times,values=times[:end],values[:end]
    if len(times)<meta['window']: raise ValueError(f'Нужно минимум {meta["window"]} реальных наблюдений.')
    dates,calendar=future_features(times[-1]);torch.set_num_threads(2)
    with torch.inference_mode():
        pred=model(torch.tensor(values[-meta['window']:][None],dtype=torch.float32),calendar[None]).numpy()[0]
    if pred.shape!=(H,3) or not np.isfinite(pred).all() or (pred<0).any():
        raise ValueError('Модель не смогла выдать конечные неотрицательные значения; проверьте масштаб входных задержек.')
    forecast_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8]
    destination=ROOT/'forecasts'/forecast_id;destination.mkdir(parents=True)
    stream=io.StringIO(newline='');writer=csv.writer(stream)
    writer.writerow(['timestamp','predicted_A','predicted_B','predicted_C','recommended_direction'])
    for t,v in zip(dates,pred): writer.writerow([t.isoformat(),*map(float,v),'ABC'[v.argmin()]])
    p.atomic_bytes(destination/'forecast.csv',stream.getvalue().encode('utf-8'))
    result=dict(forecast_id=forecast_id,forecast_origin=times[-1].isoformat(),steps=H,step_minutes=15,units='minutes',
                model_name=model_name,model_run_id=meta['run_id'],weights_sha256=meta['weights_sha256'],
                csv='forecast.csv',csv_sha256=sha(destination/'forecast.csv'),window=meta['window'])
    p.atomic_json(destination/'metadata.json',result)
    result['directory']=str(destination)
    if output_path:p.atomic_json(output_path,result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['train-all','compare','predict'])
    parser.add_argument('--model',default='gru',choices=MODEL_NAMES);parser.add_argument('--history',type=Path);parser.add_argument('--at')
    args=parser.parse_args()
    if args.action=='train-all': train_all()
    elif args.action=='compare': evaluate_comparison()
    else: print(json.dumps(predict(args.history,args.at,model_name=args.model),ensure_ascii=False))
