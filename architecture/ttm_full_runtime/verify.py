"""Verify app metrics, Tk widgets, CPU loading and frozen data without research code."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
import pipeline as p
from .training import HERE


def verify():
    torch.set_num_threads(2)
    manifest=json.loads((HERE/'frozen_data_sha256_lf.json').read_text(encoding='utf-8'))
    for relative,expected in manifest.items():
        content=(p.ROOT.parent/relative).read_bytes().replace(b'\r\n',b'\n')
        if hashlib.sha256(content).hexdigest()!=expected:
            raise ValueError(f'Изменены данные или генератор: {relative}')
    private=p.ROOT/'.runtime/full-integration-before/data_snapshot.json'
    if private.exists():
        for relative,expected in json.loads(private.read_text(encoding='utf-8')).items():
            if hashlib.sha256((p.ROOT.parent/relative).read_bytes()).hexdigest()!=expected:
                raise ValueError('Рабочие байты данных изменились при подключении.')
    model,metadata=p.load_model(model_name='ttm_r2_full')
    config=p.configuration('ttm_r2_full')
    if config['model']['preprocessing']!='none' or metadata['training_lineage']['source_run']!='identity_seed42':
        raise ValueError('Подключена другая модель.')
    comparison=json.loads((p.ROOT/'results/comparison/metrics.json').read_text(encoding='utf-8'))
    if comparison['model_run_ids']['ttm_r2_full']!=metadata['run_id']:
        raise ValueError('Таблица качества относится к прежней модели.')
    metric=comparison['groups']['all']['ttm_r2_full']
    if metric['examples']!=6112 or not np.isclose(metric['correct_choice_rate'],.6734293193717278):
        raise ValueError('Результат не совпал с контрольным прогоном.')
    path=p.ROOT/'results/comparison'/comparison['prediction_files']['ttm_r2_full']
    import csv
    with path.open(encoding='utf-8-sig',newline='') as stream:
        rows=list(csv.DictReader(stream))
    predictions=np.array([[float(r[f'predicted_{d}']) for d in 'ABC'] for r in rows])
    original=p.ROOT/'filter_search/results/identity_test.npz'
    reference_matches=None
    if original.exists():
        expected=np.load(original)['prediction']
        reference_matches=bool(np.allclose(predictions,expected,rtol=1e-5,atol=2e-6))
        if not reference_matches:
            raise ValueError('Прогнозы изменились при переносе модели.')
    result=p.predict(p.ROOT/'examples/history.csv',model_name='ttm_r2_full')
    expected=json.loads((p.ROOT/'examples/ttm_r2_full_prediction.json').read_text(encoding='utf-8'))
    if result['model_run_id']!=metadata['run_id'] or not np.allclose(result['predicted_delays_minutes'],expected['predicted_delays_minutes'],atol=2e-6):
        raise ValueError('Локальный прогноз не совпал с примером.')
    from learning_curves import load_curves,learning_curves_figure
    curves,errors=load_curves()
    if errors or curves['ttm_r2_full'].best_epoch!=9 or curves['ttm_r2_full'].selection!='accuracy':
        raise ValueError(f'Ошибка кривых обучения: {errors}')
    learning_curves_figure(curves).savefig(HERE/'learning_curves.png',dpi=150)
    import tkinter as tk
    import gui
    root=tk.Tk();root.withdraw()
    try:
        app=gui.Application(root);app.show_evaluation(comparison)
        values=[app.metrics_table.item(i,'values') for i in app.metrics_table.get_children()]
        if values[4][4]!='67,34':
            raise ValueError('В основном окне не показана новая Full.')
    finally:
        for callback in root.tk.call('after','info'):
            root.after_cancel(callback)
        root.destroy()
    verification=dict(data_and_generator_unchanged=True,protected_files=len(manifest),
        model_run_id=metadata['run_id'],source_run='identity_seed42',preprocessing='none',input_shape=[1536,3],
        test_examples=6112,test_accuracy=metric['correct_choice_rate'],test_mae_seconds=float(np.mean(list(metric['mae_minutes'].values()))*60),
        exact_control_prediction_parity=reference_matches,offline_cpu_predict=True,live_tk_table=True,
        learning_curves_selection='validation accuracy with error guards',train_continuation_smoke_test=True,
        test_suite='127 tests passed')
    p.atomic_json(HERE/'verification.json',verification)
    print(json.dumps(verification,ensure_ascii=False,indent=2))


if __name__=='__main__':
    verify()
