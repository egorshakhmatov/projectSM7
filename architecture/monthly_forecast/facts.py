"""Append-only audit records for facts; the original forecast is immutable."""
import csv
import json
from pathlib import Path
import numpy as np
from filelock import FileLock
import pipeline as p
from .data import H,STEP,load_external
from .runtime import sha,horizon_scores


def read_forecast(directory):
    directory=Path(directory)
    meta=json.loads((directory/'metadata.json').read_text(encoding='utf-8'))
    path=directory/'forecast.csv'
    if meta['steps']!=H or meta['step_minutes']!=15 or meta['units']!='minutes' or sha(path)!=meta['csv_sha256']:
        raise ValueError('Повреждены файл или метаданные прогноза.')
    origin=p.parse_time(meta['forecast_origin'])
    with path.open(encoding='utf-8-sig',newline='') as stream: rows=list(csv.DictReader(stream))
    if len(rows)!=H: raise ValueError('В прогнозе требуется 2880 строк.')
    times=[p.parse_time(r['timestamp']).astimezone(p.PROJECT_TZ) for r in rows]
    values=np.asarray([[float(r['predicted_'+d]) for d in 'ABC'] for r in rows])
    if times!=[origin+STEP*(h+1) for h in range(H)] or not np.isfinite(values).all() or (values<0).any():
        raise ValueError('Неверные отметки времени или задержки прогноза.')
    if any(r['recommended_direction']!='ABC'[v.argmin()] for r,v in zip(rows,values)):
        raise ValueError('Направления не соответствуют прогнозу.')
    return meta,times,values


def read_facts(directory):
    path=Path(directory)/'facts.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}


def import_facts(directory,path,*,complete=False):
    with FileLock(str(Path(directory)/'facts.lock'),timeout=0):
        return _import_facts(directory,path,complete=complete)


def _import_facts(directory,path,*,complete=False):
    directory=Path(directory);meta,times,pred=read_forecast(directory)
    dates,actual=load_external(path,origin=p.parse_time(meta['forecast_origin']),partial=not complete,require_month=complete)
    merged=read_facts(directory);added=0
    # Validate the WHOLE import, including conflicts, before writing any file.
    for t,value in zip(dates,actual):
        key=t.isoformat()
        if key in merged and not np.array_equal(merged[key],value):
            raise ValueError(f'Конфликт показаний {key}. Ранее загруженное значение отличается; импорт отклонён.')
        if key not in merged: merged[key]=value.tolist();added+=1
    if len(merged)>H: raise ValueError('Слишком много показаний.')
    source_digest=sha(path)
    audit=directory/'imports'/source_digest
    if not audit.with_suffix('.json').exists():
        p.atomic_bytes(audit.with_suffix('.csv'),Path(path).read_bytes())
        p.atomic_json(audit.with_suffix('.json'),dict(source_sha256=source_digest,rows=len(actual),added=added,
                      forecast_id=meta['forecast_id'],forecast_csv_sha256=meta['csv_sha256']))
    p.atomic_json(directory/'facts.json',dict(sorted(merged.items())))
    return dict(added=added,received=len(merged),expected=H)


def matched(directory):
    meta,times,pred=read_forecast(directory);facts=read_facts(directory)
    if set(facts)-{t.isoformat() for t in times}:
        raise ValueError('В сохранённых показаниях есть даты вне прогноза.')
    if any(np.asarray(v).shape!=(3,) or not np.isfinite(np.asarray(v,dtype=float)).all() or min(v)<0 for v in facts.values()):
        raise ValueError('Повреждены сохранённые фактические показания.')
    actual=np.asarray([facts.get(t.isoformat(),[float('nan')]*3) for t in times])
    mask=np.isfinite(actual).all(1)
    scores=None
    if mask.any():
        scores=p.metrics(actual[mask],pred[mask])
    return meta,times,pred,actual,mask,scores
