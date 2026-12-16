"""Label-independent, calendar-anchored coverage of every hour and quarter hour."""
from collections import Counter
from datetime import datetime
import numpy as np
import pipeline as p

SAMPLING='balanced_civil_quarter_daily_v1'


def select_origins(rows,split,*,stride=96,sampling=SAMPLING):
    eligible=[i for i in p.valid_origins(rows) if rows[i]['split']==split]
    if sampling=='legacy_stride':return np.asarray(eligible[::stride],dtype=np.int64)
    if sampling!=SAMPLING or stride!=96:raise ValueError('Unsupported forecast-origin sampling.')
    days={}
    for i in eligible:
        t=datetime.fromisoformat(rows[i]['timestamp']).astimezone(p.PROJECT_TZ)
        days.setdefault(t.date(),{})[t.hour*4+t.minute//15]=i
    result=[]
    for day,slots in sorted(days.items()):
        # Ignore incomplete boundary days rather than bias their requested phase.
        if len(slots)!=96:continue
        ordinal=day.toordinal()
        hour=(ordinal*5+7)%24
        quarter=(ordinal+ordinal//24)%4
        result.append(slots[hour*4+quarter])
    return np.asarray(result,dtype=np.int64)


def describe(rows,origins):
    times=[datetime.fromisoformat(rows[int(i)]['timestamp']).astimezone(p.PROJECT_TZ) for i in origins]
    return dict(count=len(times),hours=dict(sorted(Counter(t.hour for t in times).items())),
                quarters=dict(sorted(Counter(t.minute for t in times).items())),
                first=times[0].isoformat(),last=times[-1].isoformat(),
                origins=[int(i) for i in origins])
