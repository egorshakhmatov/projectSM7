"""Describe a saved comparison without training or changing its predictions."""
import argparse
import csv
import hashlib
from itertools import combinations
import json
from pathlib import Path
import numpy as np

from pipeline import atomic_json, metrics


def analyze_comparison(report_path):
    report_path = Path(report_path)
    report = json.loads(report_path.read_text(encoding='utf-8'))
    # prediction_files paths are relative to the comparison directory, not a run.
    root = report_path.parent
    if root.name.startswith('20') and root.parent.name == 'runs':
        root = root.parent.parent
    series, signatures, hashes = {}, None, {}
    actual, baseline = None, None
    sources = None
    for name, relative in report['prediction_files'].items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError('CSV должен находиться внутри каталога сравнения.')
        with path.open(encoding='utf-8-sig', newline='') as stream:
            rows = list(csv.DictReader(stream))
        key = [(row['forecast_origin'],row['target_time'],row['source'],*(row[f'actual_{d}'] for d in 'ABC')) for row in rows]
        if signatures is not None and key != signatures:
            raise ValueError('Тестовые примеры разных моделей не совпадают.')
        signatures = key
        actual = np.asarray([[float(row[f'actual_{d}']) for d in 'ABC'] for row in rows])
        baseline = np.asarray([[float(row[f'baseline_{d}']) for d in 'ABC'] for row in rows])
        series[name] = np.asarray([[float(row[f'predicted_{d}']) for d in 'ABC'] for row in rows])
        if not len(rows) or not np.isfinite(actual).all() or not np.isfinite(series[name]).all():
            raise ValueError('Пустой или некорректный CSV прогноза.')
        sources = np.asarray([row['source'] for row in rows])
        hashes[name] = hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
    if actual is None:
        raise ValueError('В отчёте нет CSV прогнозов.')
    minima = actual.min(axis=1)
    labels = actual.argmin(axis=1)
    analysis = {
        'comparison_id': report['comparison_id'], 'model_run_ids': report['model_run_ids'],
        'csv_sha256_lf': report['csv_sha256_lf'], 'prediction_csv_sha256_lf': hashes,
        'examples': len(actual), 'actual_tie_examples': int(np.sum((actual==minima[:,None]).sum(1)>1)),
        'canonical_actual_best_counts': dict(zip('ABC',np.bincount(labels,minlength=3).tolist())),
        'any_actual_minimum_rates': dict(zip('ABC',(actual==minima[:,None]).mean(0).tolist())),
        'constant_direction_references': {
            d: {'correct_choice_rate': float(np.mean(actual[:,i]==minima)),
                'mean_extra_delay_seconds': float(np.mean(actual[:,i]-minima)*60)}
            for i,d in enumerate('ABC')},
        'actual_std_seconds': dict(zip('ABC',(actual.std(0)*60).tolist())),
        'last_value_to_target_correlation': {
            d: float(np.corrcoef(baseline[:,i],actual[:,i])[0,1])
            if baseline[:,i].std()>0 and actual[:,i].std()>0 else None for i,d in enumerate('ABC')},
        'models': {}, 'pairwise': [],
        'note': 'Exploratory diagnostics of saved test predictions; no model selection or retraining.',
    }
    for name, values in series.items():
        choices = values.argmin(axis=1)
        analysis['models'][name] = {
            'recommendation_counts': dict(zip('ABC',np.bincount(choices,minlength=3).tolist())),
            'predicted_std_seconds': dict(zip('ABC',(values.std(0)*60).tolist())),
            'groups': {group: metrics(actual[mask],values[mask]) for group,mask in {
                'all': np.ones(len(actual),dtype=bool), **{source:sources==source for source in sorted(set(sources))}}.items()},
        }
    for left,right in combinations(series,2):
        analysis['pairwise'].append({
            'left': left, 'right': right,
            'mean_absolute_prediction_difference_seconds': float(np.abs(series[left]-series[right]).mean()*60),
            'choice_agreement_rate': float(np.mean(series[left].argmin(1)==series[right].argmin(1))),
            'exactly_equal_prediction_rows': int(np.sum(np.all(series[left]==series[right],axis=1))),
        })
    return analysis


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Диагностика близости результатов сохранённых моделей без обучения')
    parser.add_argument('--report',type=Path,default=Path(__file__).parent/'results/comparison/metrics.json')
    parser.add_argument('--output',type=Path,default=Path(__file__).parent/'results/diagnostics/model-similarity.json')
    args = parser.parse_args()
    result = analyze_comparison(args.report)
    atomic_json(args.output,result)
    print(f'Проверено {result["examples"]} примеров; отчёт: {args.output}')
