"""Verify shipped artifacts, predictions, GUI and links; never train/replace weights."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import statistics
import time
import types
from urllib.parse import unquote
from unittest.mock import patch
import numpy as np
import torch
import pipeline as p
from model import MODEL_NAMES, MODEL_WINDOWS
from ttm.long_history import LongHistoryTTM

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parent.parent


def protected(portable=False):
    snapshot=json.loads((HERE/'protected-files.json').read_text(encoding='utf-8-sig'))
    differences=[]
    for relative,digests in snapshot.items():
        content=(PROJECT/relative).read_bytes()
        raw=hashlib.sha256(content).hexdigest()
        normalized=hashlib.sha256(content.replace(b'\r\n',b'\n')).hexdigest()
        if raw!=digests['sha256']:
            if not portable or normalized!=digests['sha256_lf']:
                raise ValueError(f'Protected data/model file changed: {relative}')
            differences.append(relative)
    return dict(checked=len(snapshot),data_and_weights_unchanged=True,permitted_eol_differences=differences)


def document_links():
    failures=[]; count=0
    for document in PROJECT.rglob('*.md'):
        relative=document.relative_to(PROJECT)
        if any(part in ('.venv','.runtime','.git') for part in relative.parts):
            continue
        content=document.read_text(encoding='utf-8-sig')
        if '\ufffd' in content:
            failures.append(f'{relative}: replacement character')
        for target in re.findall(r'!?\[[^\]]*\]\(([^)]+)\)',content):
            target=target.strip().strip('<>')
            if re.match(r'^[a-zA-Z]+:',target) or target.startswith('#'):
                continue
            target=unquote(target.split('#',1)[0])
            generated_report=(document.parent/target).resolve()==(HERE/'verification.json').resolve()
            if target and not generated_report and not (document.parent/target).exists():
                failures.append(f'{relative}: {target}')
            count+=1
    if failures:
        raise ValueError('Broken documentation links: '+str(failures))
    return count


def old_two_view_encode(self,history):
    encoded=LongHistoryTTM.encode(self,torch.cat((history,history),dim=0))
    first,second=encoded.chunk(2,dim=0)
    return torch.cat((first,second),dim=-1)


def benchmark(model,histories,calendar):
    device=next(model.parameters()).device
    x=torch.as_tensor(histories[:128]).to(device)
    c=calendar[:len(x)].to(device)
    def synchronize():
        if device.type=='cuda':
            torch.cuda.synchronize()
    def calculate(old):
        if old:
            with patch.object(model.backbone,'encode',new=types.MethodType(old_two_view_encode,model.backbone)):
                return model(x,c)
        return model(x,c)
    timings={True:[],False:[]}
    with torch.inference_mode():
        for old in (True,False):
            for _ in range(2):
                calculate(old)
        synchronize()
        for _ in range(10):
            for old in (True,False):
                synchronize();start=time.perf_counter();calculate(old)
                synchronize();timings[old].append((time.perf_counter()-start)*1000)
        reference=calculate(True).float().cpu().numpy()
        actual=calculate(False).float().cpu().numpy()
    np.testing.assert_allclose(actual,reference,atol=2e-6,rtol=1e-5)
    before,after=statistics.median(timings[True]),statistics.median(timings[False])
    return dict(device=str(device),batch=len(x),repeats=10,before_median_ms=before,after_median_ms=after,
                speedup=before/after,max_prediction_difference_minutes=float(np.abs(actual-reference).max()))


def verify(portable=False):
    torch.set_num_threads(2)
    initial=protected(portable)
    report_path=p.ROOT/'results/comparison/metrics.json'
    report=json.loads(report_path.read_text(encoding='utf-8-sig'))
    if tuple(report['model_run_ids'])!=MODEL_NAMES:
        raise ValueError('Wrong supported model registry in cached report.')
    verified={}; performance=None
    for name in MODEL_NAMES:
        model,metadata=p.load_model(model_name=name)
        if metadata['run_id']!=report['model_run_ids'][name]:
            raise ValueError('Cached comparison is from another model.')
        path=report_path.parent/report['prediction_files'][name]
        with path.open(encoding='utf-8-sig',newline='') as stream:
            cached=list(csv.DictReader(stream))
        histories,target,origins=p.load_split('test',include_origins=True,window_size=MODEL_WINDOWS[name])
        actual=np.asarray(target,dtype=float)
        np.testing.assert_array_equal(actual,np.array([[float(r['actual_'+d]) for d in 'ABC'] for r in cached]))
        if list(origins)!=[r['forecast_origin'] for r in cached] or len(cached)!=6112:
            raise ValueError('Mismatched test origins.')
        prediction=p.forecast_array(model,histories,origins=origins)
        reference=np.array([[float(r['predicted_'+d]) for d in 'ABC'] for r in cached])
        np.testing.assert_allclose(prediction,reference,atol=2e-6,rtol=1e-5)
        np.testing.assert_array_equal(prediction.argmin(1),reference.argmin(1))
        metric=p.metrics(actual,prediction)
        if metric['correct_choice_rate']!=report['groups']['all'][name]['correct_choice_rate']:
            raise ValueError('Recommendation accuracy changed.')
        with patch('torch.cuda.is_available',return_value=False), \
             patch('ttm.long_history.checkpoint_file',side_effect=AssertionError('Network')):
            sample=p.predict(p.ROOT/'examples/history.csv',model_name=name)
        expected=json.loads((p.ROOT/'examples'/f'{name}_prediction.json').read_text(encoding='utf-8-sig'))
        np.testing.assert_allclose(sample['predicted_delays_minutes'],expected['predicted_delays_minutes'],atol=2e-6,rtol=1e-5)
        verified[name]=dict(run_id=metadata['run_id'],test_examples=len(actual),correct_choice_rate=metric['correct_choice_rate'],
                            mean_mae_seconds=float(np.abs(prediction-actual).mean()*60),
                            max_prediction_difference_minutes=float(np.abs(prediction-reference).max()),
                            cpu_forecast_matches_example=True,all_route_choices_unchanged=True)
        if name=='ttm_r2_full':
            from ttm.calendar_features import calendar_tensor
            performance=benchmark(model,histories,calendar_tensor(origins[:128]))
        print(f'{name}: all 6112 test route choices unchanged.',flush=True)
    from learning_curves import load_curves,learning_curves_figure
    curves,errors=load_curves()
    if errors:
        raise ValueError(f'Missing active learning curves: {errors}')
    diagnostic=p.ROOT/'results/diagnostics'
    diagnostic.mkdir(exist_ok=True)
    learning_curves_figure(curves).savefig(diagnostic/'learning-curves.png',dpi=130)
    from direction_matrices import matrices_figure
    matrices_figure(report['groups']['all']).savefig(diagnostic/'direction-matrices.png',dpi=130)
    import tkinter as tk
    import gui
    root=tk.Tk();root.withdraw()
    try:
        app=gui.Application(root);app.show_evaluation(report)
        values=[app.metrics_table.item(i,'values') for i in app.metrics_table.get_children()]
        if values[4][4]!='67,34':
            raise ValueError('Full metric not shown in actual Tk table.')
    finally:
        for callback in root.tk.call('after','info'):
            root.after_cancel(callback)
        root.destroy()
    links=document_links()
    protected(portable)
    result=dict(protected=initial,models=verified,full_inference_benchmark=performance,
                actual_tk_table=True,active_neural_curves=len(curves),five_direction_matrices=True,
                checked_document_links=links,training_executed=False)
    p.atomic_json(HERE/'verification.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--portable',action='store_true')
    verify(parser.parse_args().portable)
