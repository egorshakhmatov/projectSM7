"""Standalone standard-library replay utility for the other computer. Does not invent facts.

python simulate_external.py --dataset traffic_delays.csv --origin ISO_WITH_OFFSET --output facts.csv --offset 0 --steps 96
"""
import argparse
import csv
from datetime import datetime,timedelta,timezone
from pathlib import Path


def export(dataset,origin,output,offset=0,steps=2880):
    origin=datetime.fromisoformat(origin)
    if origin.utcoffset() is None or offset<0 or steps<1 or offset+steps>2880:
        raise ValueError('Нужны дата с UTC-смещением и диапазон внутри 2880 шагов.')
    if Path(dataset).resolve()==Path(output).resolve(): raise ValueError('Нельзя перезаписать исходный датасет.')
    with Path(dataset).open(encoding='utf-8-sig',newline='') as stream:
        reader=csv.DictReader(stream);fields=reader.fieldnames
        rows={datetime.fromisoformat(r['timestamp']).astimezone(timezone.utc):r for r in reader}
    wanted=[(origin+timedelta(minutes=15*(h+1))).astimezone(timezone.utc) for h in range(offset,offset+steps)]
    if any(t not in rows for t in wanted): raise ValueError('В исходном датасете нет полного запрошенного периода; даты не подменяются.')
    with Path(output).open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows([rows[t] for t in wanted])
    return len(wanted)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',required=True,type=Path);parser.add_argument('--origin',required=True)
    parser.add_argument('--output',required=True,type=Path);parser.add_argument('--offset',type=int,default=0)
    parser.add_argument('--steps',type=int,default=2880)
    args=parser.parse_args();print(export(args.dataset,args.origin,args.output,args.offset,args.steps))
