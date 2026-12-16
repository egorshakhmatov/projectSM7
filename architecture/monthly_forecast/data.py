"""Lazy complete monthly targets, known calendars and strict external CSV validation."""
import csv
from datetime import datetime,timedelta,timezone
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
import pipeline as p
from ttm.calendar_features import calendar_tensor,is_holiday
from ttm_full_runtime.model import expand_calendar
from .sampling_revision.sampling import select_origins,SAMPLING

H=2880
STEP=timedelta(minutes=15)
FIELDS=('timestamp','delay_A','delay_B','delay_C')


def load_external(path,*,origin=None,partial=False,require_month=False):
    """No two-year length/split requirement for external observations. Never mutate input."""
    with Path(path).open(encoding='utf-8-sig',newline='') as stream:
        reader=csv.DictReader(stream);fields=reader.fieldnames or []
        if len(set(fields))!=len(fields) or not set(FIELDS)<=set(fields):
            raise ValueError('Нужны уникальные столбцы timestamp, delay_A, delay_B, delay_C.')
        allowed=set(FIELDS)|{'is_holiday','is_weekend','split'}
        if set(fields)-allowed:
            raise ValueError('Неизвестные столбцы: '+', '.join(sorted(set(fields)-allowed)))
        if ('is_holiday' in fields)!=('is_weekend' in fields):
            raise ValueError('Флаги is_holiday и is_weekend передаются вместе.')
        times=[];values=[];previous=None
        for line,row in enumerate(reader,2):
            try:
                if None in row or any(v is None or not v.strip() for v in row.values()):
                    raise ValueError('пустое поле или неверное число значений')
                t=p.parse_time(row['timestamp']).astimezone(p.PROJECT_TZ)
                if t.second or t.microsecond or t.minute%15:
                    raise ValueError('время должно попадать на сетку 15 минут')
                if previous is not None:
                    if t<=previous: raise ValueError('даты не возрастают или повторяются')
                    if not partial and t-previous!=STEP: raise ValueError('пропуск интервала 15 минут')
                y=[float(row[k]) for k in FIELDS[1:]]
                if not np.isfinite(y).all() or min(y)<0: raise ValueError('задержки должны быть конечными и неотрицательными, в минутах')
                if max(y)>float(np.finfo(np.float32).max): raise ValueError('значения не представимы в числовом формате модели float32')
                if 'is_weekend' in fields:
                    if row['is_weekend']!=str(int(t.weekday()>=5)) or row['is_holiday']!=str(int(is_holiday(t.date()))):
                        raise ValueError('календарные флаги не соответствуют дате UTC−06:00')
                if 'split' in fields and row['split'] not in ('train','validation','test'):
                    raise ValueError('неверный split')
                if origin is not None:
                    delta=t-origin
                    if not STEP<=delta<=H*STEP or delta.total_seconds()%900:
                        raise ValueError('дата вне интервала выбранного прогноза')
                times.append(t);values.append(y);previous=t
            except (ValueError,TypeError,OverflowError) as error:
                raise ValueError(f'Строка {line}: {error}') from error
    if not times: raise ValueError('CSV не содержит показаний.')
    if require_month and len(times)!=H: raise ValueError('Для полного месяца требуется ровно 2880 строк.')
    return times,np.asarray(values,dtype=float)


def time_features(times):
    # Existing features() adds 30 days: subtract that constant to describe each
    # requested timestamp. Dates alone are known, no future delay is accessed.
    base=calendar_tensor([t-STEP*H for t in times])
    return expand_calendar(base)


def future_features(origin):
    dates=[origin+STEP*(h+1) for h in range(H)]
    return dates,time_features(dates)


class MonthData(Dataset):
    def __init__(self,rows,split,window,*,stride=96,sampling=SAMPLING):
        self.values=np.asarray([[float(r[k]) for k in FIELDS[1:]] for r in rows],dtype=np.float32)
        self.truth=np.asarray([[float(r[k]) for k in FIELDS[1:]] for r in rows],dtype=float)
        self.times=[datetime.fromisoformat(r['timestamp']) for r in rows]
        self.calendar=time_features(self.times)
        self.origins=select_origins(rows,split,stride=stride,sampling=sampling)
        self.sampling=sampling
        self.window=window
        if not len(self.origins): raise ValueError('Недостаточно данных для полного месяца и истории внутри выборки.')

    def __len__(self): return len(self.origins)

    def __getitem__(self,index):
        i=int(self.origins[index])
        return (torch.from_numpy(self.values[i-self.window+1:i+1].copy()),
                torch.from_numpy(self.values[i+1:i+H+1].copy()),self.calendar[i+1:i+H+1])


def seasonal(values,origin):
    # Repeat the last fully observed week. Every source index is <= origin.
    return values[origin-671+np.arange(H)%672]
