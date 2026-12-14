"""One comparison protocol for GRU, ARIMA, TTM Full, TTM Full + Channel-Mixing and Seasonal Naive."""
from datetime import datetime, timezone
from pathlib import Path
import uuid

from model import MODEL_NAMES, MODEL_LABELS
from forecast_contract import HORIZON, BASELINE_SPEC
from pipeline import ROOT, atomic_json, evaluate, load_model, train


def train_all(progress=None, cancel=None):
    report = progress or (lambda message: None)
    results = {}
    for name in MODEL_NAMES:
        if cancel is not None and cancel.is_set():
            raise ValueError('Обучение остановлено. Уже завершённые модели сохранены; остальные не изменены.')
        report(f'Модель {len(results)+1}/{len(MODEL_NAMES)}: {MODEL_LABELS[name]}')
        results[name] = train(progress=report, cancel=cancel, model_name=name)
    return results


def evaluate_comparison(progress=None, output_directory=None):
    report = progress or (lambda message: None)
    # Require every model before reading test; never silently compare only a subset.
    for name in MODEL_NAMES:
        load_model(model_name=name)
    destination = Path(output_directory) if output_directory else ROOT / 'results' / 'comparison'
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:8]
    run_directory = destination / 'runs' / run_id
    combined = {'comparison_id': run_id, 'created_at_utc': datetime.now(timezone.utc).isoformat(),
                'model_run_ids': {}, 'groups': {}, 'prediction_files': {},
                'direction_metric_basis': 'conditioned_on_recommended_direction',
                'horizon_steps': HORIZON, 'baseline_spec': BASELINE_SPEC,
                'test_used_for_selection': False}
    for name in MODEL_NAMES:
        report(f'Оценка {MODEL_LABELS[name]} на тех же тестовых окнах…')
        single = evaluate(output_directory=run_directory / name, progress=report, model_name=name)
        if combined.get('csv_sha256_lf', single['csv_sha256_lf']) != single['csv_sha256_lf']:
            raise ValueError('Набор данных изменился во время сравнения. Повторите оценку.')
        combined['csv_sha256_lf'] = single['csv_sha256_lf']
        combined['model_run_ids'][name] = single['model_run_id']
        combined['prediction_files'][name] = (Path('runs') / run_id / name / 'test_predictions.csv').as_posix()
        for group, pair in single['groups'].items():
            target = combined['groups'].setdefault(group, {})
            if 'baseline' in target and target['baseline'] != pair['baseline']:
                raise ValueError('Тестовые примеры не совпали между моделями.')
            target[name] = pair[name]
            target['baseline'] = pair['baseline']
    # Stable column order, Seasonal Naive always last.
    combined['groups'] = {group: {name: pair[name] for name in (*MODEL_NAMES, 'baseline')}
                          for group, pair in combined['groups'].items()}
    atomic_json(run_directory / 'metrics.json', combined)
    atomic_json(destination / 'metrics.json', combined)
    report('Сравнение завершено: GRU, ARIMA, TTM Full, TTM Full + Channel-Mixing и Baseline.')
    return combined
