"""Read-only independent arithmetic after native GUI imports; never import facts here."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from monthly_forecast.facts import matched

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[2]


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify(label,expected_rows):
    session=json.loads((HERE/'session.json').read_text(encoding='utf-8'))
    folder=HERE/session['forecast_directory']
    before=json.loads((HERE/'protected-before.json').read_text(encoding='utf-8'))
    assert all(sha(PROJECT/path)==digest for path,digest in before.items())
    assert sha(folder/'forecast.csv')==session['forecast_sha256']
    meta,times,pred,actual,mask,stats=matched(folder)
    assert int(mask.sum())==expected_rows
    source=HERE/('received_first_day.csv' if expected_rows==96 else 'received_full_month.csv')
    with source.open(encoding='utf-8',newline='') as stream:rows=list(csv.DictReader(stream))
    reference={row['timestamp']:[float(row['delay_'+d]) for d in 'ABC'] for row in rows}
    assert len(reference)==expected_rows
    for i,t in enumerate(times):
        if mask[i]:np.testing.assert_array_equal(actual[i],reference[t.isoformat()])
        else:assert np.isnan(actual[i]).all()
    chosen=np.argmin(pred[mask],axis=1);truth=actual[mask];prediction=pred[mask]
    regret=(truth[np.arange(len(truth)),chosen]-np.min(truth,axis=1))*60
    correct=(regret==0);mae=np.abs(truth-prediction).mean(0)*60
    assert abs(float(correct.mean())-stats['correct_choice_rate'])<1e-12
    assert abs(float(regret.mean())-stats['mean_extra_delay_minutes']*60)<1e-12
    directions={}
    for j,d in enumerate('ABC'):
        selected=regret[chosen==j]
        # Explicit order-statistic interpolation, independent of production np.quantile.
        ordered=sorted(selected);position=(len(ordered)-1)*.95
        low=int(position) if ordered else 0;high=min(low+1,len(ordered)-1)
        p95=ordered[low]+(ordered[high]-ordered[low])*(position-low) if ordered else None
        saved=stats['by_direction'][d]['p95_extra_delay_minutes']
        assert (saved is None and p95 is None) or abs(saved*60-p95)<1e-10
        directions[d]=dict(recommendations=len(selected),mean_extra_seconds=float(selected.mean()) if len(selected) else None,
            p95_extra_seconds=None if p95 is None else float(p95),mae_seconds=float(mae[j]))
    result=dict(label=label,forecast_id=meta['forecast_id'],received=int(mask.sum()),unknown=int((~mask).sum()),
        accuracy_percent=float(correct.mean()*100),mean_mae_seconds=float(mae.mean()),mean_extra_seconds=float(regret.mean()),
        directions=directions,facts_sha256=sha(folder/'facts.json'),forecast_unchanged=True,
        protected_files_unchanged=len(before),matched_by_timestamp=True,units_verified_seconds=True)
    (HERE/(label+'.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False))
    return result


if __name__=='__main__':verify(sys.argv[1],int(sys.argv[2]))
