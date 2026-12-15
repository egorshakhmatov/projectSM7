"""Training, immutable model artifacts, evaluation and history-only forecasting."""
from __future__ import annotations

import csv
from datetime import datetime, timedelta, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import threading
import time
import uuid

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from model import MODEL_NAMES, MODEL_SPECS, TTM_NAMES, TrafficARIMA, create_model
from forecast_contract import (WINDOW, HORIZON, HORIZON_MINUTES, STEP_MINUTES,
                               SEASONAL_LOOKBACK, BASELINE_SPEC, MODEL_WINDOWS, MIN_HISTORY)
from history_windows import WindowDataset, cache_linear_features
from ttm.calendar_features import CALENDAR, CalendarForecaster, calendar_tensor

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / 'data-project'
sys.path.insert(0, str(DATA))
from prepare_data import PROJECT_TZ, DELAYS, COUNTS, csv_digest, load_data, load_split, valid_origins, seasonal_naive

TRAIN_LOCK = threading.Lock()


def configuration(model_name='gru', *, legacy=False):
    config = json.loads((ROOT / 'config.json').read_text(encoding='utf-8'))
    expected_model = dict(type='GRU', input_size=3, hidden_size=32, num_layers=1,
                          bidirectional=False, bias=True, dropout=0, batch_first=True,
                          output_size=3, output_activation='softplus')
    if config['model'] != expected_model or config['input'] != dict(
        window_size=WINDOW, feature_names=list(DELAYS), units='minutes', step_minutes=STEP_MINUTES, horizon_minutes=HORIZON_MINUTES
    ):
        raise ValueError('Конфигурация несовместима с реализованной GRU 52 × 3 → 3.')
    if config.get('baseline') != BASELINE_SPEC:
        raise ValueError('Неверная конфигурация Seasonal Naive.')
    if config['training']['loss'] != 'MSELoss' or config['training']['optimizer'] != 'Adam':
        raise ValueError('Поддерживаются MSELoss и Adam.')
    if model_name not in MODEL_NAMES:
        raise ValueError(f'Неизвестная модель: {model_name}')
    # Copy nested specifications so callers cannot change the registry.
    config['model'] = json.loads(json.dumps(MODEL_SPECS[model_name]))
    config['input']['window_size'] = MODEL_WINDOWS[model_name]
    config['input']['comparison_min_history'] = MIN_HISTORY
    if model_name != 'arima':
        config['input']['calendar'] = json.loads(json.dumps(CALENDAR))
        config['model']['calendar_head'] = ('linear_additive_per_direction_v1' if model_name in TTM_NAMES
                                          else 'affine_per_direction_v1')
    if model_name in TTM_NAMES:
        linear = model_name.endswith('_linear')
        config['training'].update(trainable=MODEL_SPECS[model_name]['trainable'],
                                  batch_size=512 if linear else 128,
                                  learning_rate=0.0005 if linear else 0.00002,
                                  head_learning_rate=0.0005, max_epochs=30, early_stopping_patience=5)
    if model_name=='ttm_r2_full' and not legacy:
        from ttm_full_runtime.rules import MODEL,TRAINING
        config['model'].update(MODEL)
        config['training'].update(TRAINING)
    return config


def create_forecaster(name, *, pretrained=True, legacy=False):
    """Desktop models include the calendar head. Legacy experiments use the bare network."""
    if name=='ttm_r2_full' and not legacy:
        from ttm_full_runtime.model import RawViewsTTM,FullForecaster
        return FullForecaster(RawViewsTTM(MODEL_SPECS[name],pretrained=pretrained))
    model = create_model(name, pretrained=pretrained)
    return CalendarForecaster(model, linear=name in TTM_NAMES) if name != 'arima' else model


def atomic_json(path, payload):
    path = Path(path)
    atomic_bytes(path, (json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8'))


def atomic_bytes(path, content):
    path = Path(path)
    if path.resolve().is_relative_to(DATA.resolve()):
        raise ValueError('Исходные данные и карта происхождения защищены от записи.')
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp = tempfile.mkstemp(dir=path.parent, prefix=path.name + '.', suffix='.tmp')
    try:
        with os.fdopen(descriptor, 'wb') as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def default_model_directory(model_name='gru'):
    return ROOT / 'models' if model_name == 'gru' else ROOT / 'models' / model_name


def model_paths(directory=None, model_name='gru'):
    base = Path(directory) if directory else default_model_directory(model_name)
    return base / 'best.pt', base / 'metadata.json'


def save_model(model, metadata, directory):
    import io
    weights, info = model_paths(directory)
    buffer = io.BytesIO()
    torch.save({'state_dict': model.state_dict(), 'metadata': metadata}, buffer)
    content = buffer.getvalue()
    atomic_bytes(weights, content)
    atomic_json(info, {**metadata, 'weights_sha256': hashlib.sha256(content).hexdigest()})


def load_model(directory=None, model_name='gru'):
    config = configuration(model_name)
    weights, info = model_paths(directory, model_name)
    if not weights.is_file() or not info.is_file():
        raise ValueError(f'Обученная {model_name.upper()} отсутствует. Нажмите «Обучить все модели» или обучите выбранную модель.')
    metadata = json.loads(info.read_text(encoding='utf-8'))
    content = weights.read_bytes()
    if metadata.get('weights_sha256') != hashlib.sha256(content).hexdigest():
        raise ValueError('Контрольная сумма весов не совпала с метаданными.')
    legacy=False
    if model_name=='ttm_r2_full' and metadata.get('model')!=config['model']:
        previous=configuration(model_name,legacy=True)
        if metadata.get('input')==previous['input'] and metadata.get('model')==previous['model']:
            config,legacy=previous,True
    if metadata.get('artifact_version') != 1 or metadata.get('input') != config['input'] or metadata.get('model') != config['model']:
        raise ValueError('Несовместимые настройки сохранённой модели.')
    import io
    payload = torch.load(io.BytesIO(content), map_location='cpu', weights_only=True)
    if payload.get('metadata') != {k: v for k, v in metadata.items() if k != 'weights_sha256'}:
        raise ValueError('Веса и метаданные относятся к разным запускам.')
    model = create_forecaster(model_name, pretrained=False,legacy=legacy).cpu()
    model.load_state_dict(payload['state_dict'], strict=True)
    if any(not torch.isfinite(value).all() for value in model.state_dict().values()):
        raise ValueError('Веса содержат неконечные значения.')
    if model_name == 'arima' and metadata.get('selected_order') != [*model.order.tolist(), 0]:
        raise ValueError('Порядок ARIMA не совпадает с метаданными.')
    model.eval()
    return model, metadata


def code_version():
    try:
        result = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True)
        dirty = subprocess.run(['git', 'status', '--porcelain', '--untracked-files=normal'], cwd=ROOT, capture_output=True, text=True)
    except OSError:
        return {'commit': None, 'working_tree_dirty': None}
    return {'commit': result.stdout.strip() if result.returncode == 0 else None,
            'working_tree_dirty': bool(dirty.stdout.strip())}


def mean_loss(model, loader, criterion, optimizer=None, scaler=None):
    model.train(optimizer is not None)
    device = next(model.parameters()).device
    total, count = 0.0, 0
    with torch.set_grad_enabled(optimizer is not None):
        for history, target, *context in loader:
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            target = target.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=scaler is not None):
                forward = model.forward_encoded if getattr(loader.dataset, 'encoded', False) else model
                predictions = forward(history.to(device), *(x.to(device) for x in context))
                loss = criterion(predictions, target)
            if not torch.isfinite(loss):
                raise ValueError('Потеря обучения стала неконечной.')
            if optimizer is not None:
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                else:
                    loss.backward()
                torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
            total += loss.item() * len(history)
            count += len(history)
    if not count:
        raise ValueError('Пустая выборка.')
    return total / count


def train(progress=None, cancel=None, output_directory=None, model_name='gru'):
    """Only train and validation samples are requested; test never selects weights."""
    if not TRAIN_LOCK.acquire(blocking=False):
        raise ValueError('Обучение уже выполняется.')
    try:
        from filelock import FileLock, Timeout
        (ROOT / '.runtime').mkdir(exist_ok=True)
        try:
            with FileLock(str(ROOT / '.runtime' / 'training.lock'), timeout=0):
                if model_name == 'arima':
                    return _train_arima(progress, cancel, output_directory)
                if model_name=='ttm_r2_full':
                    from ttm_full_runtime.training import train_full
                    return train_full(progress,cancel,output_directory)
                with tempfile.TemporaryDirectory(dir=ROOT / '.runtime', prefix='linear-features-',
                                                 ignore_cleanup_errors=True) as cache_directory:
                    return _train(progress, cancel, output_directory, model_name, Path(cache_directory))
        except Timeout:
            raise ValueError('Обучение уже запущено в другом процессе.') from None
    finally:
        TRAIN_LOCK.release()


def _train(progress, cancel, output_directory, model_name='gru', cache_directory=None):
    config = configuration(model_name)
    settings = config['training']
    random.seed(settings['seed'])
    np.random.seed(settings['seed'])
    torch.manual_seed(settings['seed'])
    torch.set_num_threads(2)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True)
    report = progress or (lambda message: None)
    dataset_hash = csv_digest(DATA / 'traffic_delays.csv')
    provenance_hash = hashlib.sha256((DATA / 'provenance.json').read_bytes()).hexdigest()
    report('Загрузка train и validation. Тестовые примеры не используются для выбора модели.')
    timed = 'calendar' in config['input']
    x_train, y_train, *train_times = load_split('train', include_origins=timed, window_size=MODEL_WINDOWS[model_name])
    x_val, y_val, *val_times = load_split('validation', include_origins=timed, window_size=MODEL_WINDOWS[model_name])
    started = time.monotonic()
    model = create_forecaster(model_name)
    device = 'cuda' if model_name in TTM_NAMES and torch.cuda.is_available() else 'cpu'
    model.to(device)
    scaler = torch.amp.GradScaler('cuda') if device == 'cuda' else None
    settings['mixed_precision'] = 'float16' if scaler is not None else None
    settings['gradient_clip_norm'] = 1.0
    report(f'Устройство {device}. Обучаемых параметров: {sum(p.numel() for p in model.parameters() if p.requires_grad)}.')

    def make_dataset(x, y, origins=None):
        return WindowDataset(x, y, calendar_tensor(origins) if timed else None)

    train_dataset = make_dataset(x_train, y_train, *train_times)
    val_dataset = make_dataset(x_val, y_val, *val_times)
    if model_name.endswith('_linear') and cache_directory is not None:
        train_dataset = cache_linear_features(model, train_dataset, cache_directory / 'train.npy', settings['batch_size'], report, cancel)
        val_dataset = cache_linear_features(model, val_dataset, cache_directory / 'validation.npy', settings['batch_size'], report, cancel)
        settings['frozen_feature_cache'] = dict(dtype='float32', includes='real_context_features_and_local_scale', temporary=True)
    train_loader = DataLoader(train_dataset, batch_size=settings['batch_size'], shuffle=True,
                              drop_last=settings['drop_last'], num_workers=0, generator=torch.Generator().manual_seed(settings['seed']))
    val_loader = DataLoader(val_dataset, batch_size=settings['batch_size'], shuffle=False, num_workers=0)
    parameters = [p for p in model.parameters() if p.requires_grad]
    if model_name in TTM_NAMES and model_name.endswith('_full'):
        head = list(model.backbone.head.parameters()) + list(model.calendar.parameters())
        head_ids = {id(p) for p in head}
        parameters = [{'params': [p for p in parameters if id(p) not in head_ids], 'lr': settings['learning_rate']},
                      {'params': head, 'lr': settings['head_learning_rate']}]
    optimizer = torch.optim.Adam(parameters, lr=settings['learning_rate'])
    criterion = nn.MSELoss()
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:8]
    result_base = (Path(output_directory) / 'training_results' if output_directory
                   else ROOT / 'results' if model_name == 'gru' else ROOT / 'results' / model_name)
    run_dir = result_base / 'runs' / run_id
    staged_models = run_dir / 'model'
    model_dir = Path(output_directory) if output_directory else default_model_directory(model_name)
    best_loss, best_epoch, stale = float('inf'), 0, 0
    history = []
    versions = {name: importlib.metadata.version(name) for name in ('torch', 'numpy', 'pandas', 'matplotlib')}
    sources = ['pipeline.py', 'model.py', 'config.json', 'ttm/calendar_features.py', 'forecast_contract.py', '../data-project/prepare_data.py']
    if model_name in TTM_NAMES:
        sources.extend(['ttm/long_history.py', 'ttm/checkpoints.json', 'history_windows.py',
                        'ttm/vendor/modeling_tinytimemixer.py', 'ttm/vendor/configuration_tinytimemixer.py'])
    training_metadata = {
        'artifact_version': 1, 'run_id': run_id, 'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'input': config['input'], 'model': config['model'], 'training': settings,
        'csv_sha256_lf': dataset_hash,
        'provenance_sha256': provenance_hash,
        'versions': versions, 'code': code_version(), 'train_examples': len(x_train),
        'validation_examples': len(x_val), 'test_used_for_selection': False,
        'source_sha256': {name: hashlib.sha256((ROOT / name).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
                          for name in sources},
        'source_hash_line_endings': 'LF',
        'cpu_threads': 2, 'training_device': device,
        'total_parameters': sum(p.numel() for p in model.parameters()),
        'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
    for epoch in range(1, settings['max_epochs'] + 1):
        if cancel is not None and cancel.is_set():
            raise ValueError('Обучение отменено. Ранее опубликованная модель сохранена.')
        epoch_start = time.monotonic()
        train_loss = mean_loss(model, train_loader, criterion, optimizer, scaler)
        validation_loss = mean_loss(model, val_loader, criterion, None, scaler)
        history.append(dict(epoch=epoch, train_mse=train_loss, validation_mse=validation_loss))
        if validation_loss < best_loss:
            best_loss, best_epoch, stale = validation_loss, epoch, 0
            save_model(model, {**training_metadata, 'best_epoch': epoch, 'validation_mse': validation_loss}, staged_models)
        else:
            stale += 1
        report(f'Эпоха {epoch}/{settings["max_epochs"]}: MSE train={train_loss:.6f}; validation={validation_loss:.6f}; лучшая={best_epoch}, {time.monotonic()-epoch_start:.1f} с')
        atomic_json(run_dir / 'training_history.json', history)
        if stale >= settings['early_stopping_patience']:
            break
    if cancel is not None and cancel.is_set():
        raise ValueError('Обучение отменено. Ранее опубликованная модель сохранена.')
    # Validate the completed run before publishing; never overwrite active weights mid-training.
    if csv_digest(DATA / 'traffic_delays.csv') != dataset_hash or hashlib.sha256((DATA / 'provenance.json').read_bytes()).hexdigest() != provenance_hash:
        raise ValueError('Данные изменились во время обучения; модель не опубликована.')
    load_model(staged_models, model_name)
    from plotting import save_learning_curve
    curve = save_learning_curve(history, run_dir / 'learning_curve.png', model_name=model_name)
    weights, info = model_paths(staged_models)
    target_weights, target_info = model_paths(model_dir)
    atomic_bytes(target_weights, weights.read_bytes())
    atomic_bytes(target_info, info.read_bytes())
    summary = {'model_name': model_name, 'run_id': run_id, 'best_epoch': best_epoch, 'validation_mse': best_loss, 'epochs': len(history),
               'seconds': round(time.monotonic() - started, 2), 'model_directory': str(model_dir.resolve()),
               'history': str((run_dir / 'training_history.json').resolve()), 'learning_curve': str(curve),
               'test_used_for_selection': False}
    atomic_json(run_dir / 'training_summary.json', summary)
    atomic_json(result_base / 'latest_training.json', summary)
    report('Обучение завершено. Лучшие веса сохранены.')
    return summary


def _train_arima(progress, cancel, output_directory):
    from arima_training import fit_arima
    config = configuration('arima')
    report = progress or (lambda message: None)
    started = time.monotonic()
    dataset_hash = csv_digest(DATA / 'traffic_delays.csv')
    provenance_hash = hashlib.sha256((DATA / 'provenance.json').read_bytes()).hexdigest()
    report('ARIMA: загрузка train и validation; test не используется для выбора порядка.')
    x_train, _ = load_split('train')
    x_val, y_val = load_split('validation')
    model, selection = fit_arima(x_train, x_val, y_val, report, cancel)
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:8]
    metadata = {
        'artifact_version': 1, 'run_id': run_id, 'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'input': config['input'], 'model': config['model'], 'training': {'method': 'conditional_least_squares'},
        'csv_sha256_lf': dataset_hash, 'provenance_sha256': provenance_hash,
        'versions': {name: importlib.metadata.version(name) for name in ('torch', 'numpy')},
        'code': code_version(), 'train_examples': len(x_train), 'validation_examples': len(x_val),
        'test_used_for_selection': False, **selection,
        'source_sha256': {name: hashlib.sha256((ROOT / name).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
                          for name in ('pipeline.py', 'model.py', 'arima_training.py', 'config.json', 'forecast_contract.py', '../data-project/prepare_data.py')},
        'source_hash_line_endings': 'LF',
    }
    result_base = Path(output_directory) / 'training_results' if output_directory else ROOT / 'results' / 'arima'
    run_dir = result_base / 'runs' / run_id
    staged = run_dir / 'model'
    save_model(model, metadata, staged)
    load_model(staged, 'arima')
    if cancel is not None and cancel.is_set():
        raise ValueError('Обучение отменено. Ранее опубликованная модель сохранена.')
    if csv_digest(DATA / 'traffic_delays.csv') != dataset_hash or hashlib.sha256((DATA / 'provenance.json').read_bytes()).hexdigest() != provenance_hash:
        raise ValueError('Данные изменились во время обучения; модель не опубликована.')
    destination = Path(output_directory) if output_directory else default_model_directory('arima')
    for source, target in zip(model_paths(staged), model_paths(destination)):
        atomic_bytes(target, source.read_bytes())
    summary = dict(model_name='arima', run_id=run_id, **selection, epochs=0, best_epoch=None,
                   seconds=round(time.monotonic()-started, 2), model_directory=str(destination.resolve()),
                   learning_curve=None, test_used_for_selection=False)
    atomic_json(run_dir / 'training_summary.json', summary)
    atomic_json(result_base / 'latest_training.json', summary)
    report('ARIMA обучена; порядок выбран только по validation.')
    return summary


def forecast_array(model, histories, batch_size=512, *, origins=None):
    # Large contexts need small inference batches too, particularly on CPU.
    backbone = model.backbone if isinstance(model, CalendarForecaster) else model
    if hasattr(backbone, 'window_size'):
        batch_size = min(batch_size, 128)
    timed = isinstance(model, CalendarForecaster)
    if timed and (origins is None or len(origins) != len(histories)):
        raise ValueError('Укажите время последнего наблюдения каждого окна нейросети.')
    result = []
    device = next(model.parameters(), torch.empty(0)).device
    with torch.inference_mode():
        for start in range(0, len(histories), batch_size):
            dtype = torch.float64 if isinstance(model, TrafficARIMA) else torch.float32
            batch = torch.tensor(np.asarray(histories[start:start+batch_size]), dtype=dtype)
            if not torch.isfinite(batch).all() or (batch < 0).any():
                raise ValueError('Входные задержки не представимы конечными неотрицательными float32.')
            context = (calendar_tensor(origins[start:start+batch_size]),) if timed else ()
            result.append(model(batch.to(device), *(x.to(device) for x in context)).cpu().numpy())
    if not result:
        raise ValueError('Нет входных окон.')
    predictions = np.concatenate(result).astype(np.float64)
    if not np.isfinite(predictions).all() or (predictions < 0).any():
        raise ValueError('Модель выдала некорректные задержки.')
    return predictions


def metrics(actual, predicted):
    actual, predicted = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    if actual.ndim != 2 or actual.shape[1] != 3 or actual.shape != predicted.shape or not len(actual):
        raise ValueError('Для метрик нужны два непустых массива [N,3].')
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all() or (actual < 0).any() or (predicted < 0).any():
        raise ValueError('Некорректные значения для метрик.')
    selected = predicted.argmin(axis=1)
    minima = actual.min(axis=1)
    chosen_actual = actual[np.arange(len(actual)), selected]
    # Rows are recommendations, columns are actual best directions (user's orientation).
    # Keep both the canonical argmin and a tie-aware view whose diagonal agrees
    # with our existing "any actual minimum is correct" decision metric.
    canonical = actual.argmin(axis=1)
    accepted = chosen_actual == minima
    tie_aware = np.where(accepted, selected, canonical)
    canonical_counts = np.zeros((3, 3), dtype=np.int64)
    accepted_counts = np.zeros((3, 3), dtype=np.int64)
    np.add.at(canonical_counts, (selected, canonical), 1)
    np.add.at(accepted_counts, (selected, tie_aware), 1)
    by_direction = {}
    for index, direction in enumerate('ABC'):
        mask = selected == index
        count = int(mask.sum())
        by_direction[direction] = {
            'selected_examples': count,
            'mae_minutes': float(np.abs(actual[:, index]-predicted[:, index]).mean()),
            'correct_choice_rate': float(np.mean(chosen_actual[mask] == minima[mask])) if count else None,
            'mean_extra_delay_minutes': float(np.mean(chosen_actual[mask]-minima[mask])) if count else None,
        }
    return {'examples': len(actual), 'mae_minutes': dict(zip('ABC', np.abs(actual-predicted).mean(axis=0).tolist())),
            'correct_choice_rate': float(np.mean(chosen_actual == minima)),
            'mean_extra_delay_minutes': float(np.mean(chosen_actual-minima)), 'by_direction': by_direction,
            'direction_matrix': {
                'labels': list('ABC'), 'rows': 'predicted', 'columns': 'actual',
                'tie_aware_counts': accepted_counts.tolist(), 'canonical_counts': canonical_counts.tolist(),
                'actual_tie_examples': int(np.sum((actual == minima[:, None]).sum(axis=1) > 1)),
                'canonical_tie_break': 'first_minimum_A_B_C',
                'tie_aware_rule': 'predicted_if_actual_minimum_else_first_actual_minimum',
            }}


def text_digest_matches(expected, content):
    normalized = content.replace(b'\r\n', b'\n')
    variants = (content, normalized, normalized.replace(b'\n', b'\r\n'))
    return expected in {hashlib.sha256(value).hexdigest() for value in variants}


def evaluate(model_directory=None, output_directory=None, progress=None, model_name='gru'):
    report = progress or (lambda message: None)
    model, metadata = load_model(model_directory, model_name)
    if model_name in TTM_NAMES and torch.cuda.is_available():
        model.to('cuda')
    if csv_digest(DATA / 'traffic_delays.csv') != metadata['csv_sha256_lf']:
        raise ValueError('Набор данных отличается от использованного при обучении.')
    if not text_digest_matches(metadata['provenance_sha256'], (DATA / 'provenance.json').read_bytes()):
        raise ValueError('Изменилось описание обучающего набора.')
    report('Оценка на отложенных тестовых окнах.')
    x, y = load_split('test', window_size=MODEL_WINDOWS[model_name])
    actual = np.asarray(y, dtype=np.float64)
    rows = load_data()
    origins = [i for i in valid_origins(rows) if rows[i]['split'] == 'test']
    if len(origins) != len(y):
        raise ValueError('Не совпало число временных меток и тестовых примеров.')
    predictions = forecast_array(model, x, origins=[rows[i]['timestamp'] for i in origins])
    baseline = np.asarray(seasonal_naive(rows, origins), dtype=np.float64)
    result = {'model_run_id': metadata['run_id'], 'csv_sha256_lf': metadata['csv_sha256_lf'],
              'horizon_steps': HORIZON, 'baseline_spec': BASELINE_SPEC,
              'groups': {'all': {model_name: metrics(actual, predictions), 'baseline': metrics(actual, baseline)}}}
    import io
    stream = io.StringIO(newline='')
    fields = ['forecast_origin', 'target_time', 'baseline_reference_time'] + [f'{prefix}_{name}' for prefix in ('actual', 'predicted', 'baseline') for name in 'ABC'] + ['model_choice', 'baseline_choice', 'model_extra_delay', 'baseline_extra_delay']
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    for index, origin in enumerate(origins):
        chosen, base_choice = int(predictions[index].argmin()), int(baseline[index].argmin())
        record = {'forecast_origin': rows[origin]['timestamp'], 'target_time': rows[origin+HORIZON]['timestamp'],
                  'baseline_reference_time': rows[origin-SEASONAL_LOOKBACK]['timestamp'],
                  'model_choice': 'ABC'[chosen], 'baseline_choice': 'ABC'[base_choice],
                  'model_extra_delay': float(actual[index, chosen]-actual[index].min()),
                  'baseline_extra_delay': float(actual[index, base_choice]-actual[index].min())}
        for prefix, values in (('actual', actual), ('predicted', predictions), ('baseline', baseline)):
            record.update({f'{prefix}_{name}': float(values[index, j]) for j, name in enumerate('ABC')})
        writer.writerow(record)
    destination = Path(output_directory) if output_directory else ROOT / 'results' if model_name == 'gru' else ROOT / 'results' / model_name
    atomic_bytes(destination / 'test_predictions.csv', stream.getvalue().encode('utf-8'))
    atomic_json(destination / 'metrics.json', result)
    return result


def parse_time(value):
    stamp = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if stamp.tzinfo is None or stamp.utcoffset() is None:
        raise ValueError('Укажите полную дату и время со смещением UTC, например 2025-12-01T12:00:00+00:00.')
    return stamp


def read_history(csv_path, at=None, *, window_size=WINDOW):
    with Path(csv_path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        names = reader.fieldnames or []
        if len(set(names)) != len(names) or not {'timestamp', *DELAYS} <= set(names):
            raise ValueError('Нужны столбцы timestamp, delay_A, delay_B, delay_C.')
        selected = []
        cutoff = parse_time(at) if at else None
        previous = None
        for row in reader:
            if None in row:
                raise ValueError('Неверное число полей CSV.')
            stamp = parse_time(row['timestamp'])
            if previous is not None and stamp <= previous:
                raise ValueError('Временные метки должны возрастать без дубликатов.')
            previous = stamp
            if cutoff is None or stamp <= cutoff:
                selected.append((stamp, row))
        if len(selected) < window_size:
            raise ValueError(f'Для этой модели нужны минимум {window_size} наблюдения до выбранного времени.')
        selected = selected[-window_size:]
        if cutoff is not None and selected[-1][0] != cutoff:
            raise ValueError('В истории нет строки с выбранным временем t.')
        times = [entry[0] for entry in selected]
        if any(right-left != timedelta(minutes=15) for left, right in zip(times, times[1:])):
            raise ValueError(f'В последних {window_size} наблюдениях нужен шаг ровно 15 минут.')
        history = [[float(row[name]) for name in DELAYS] for _, row in selected]
        values = np.asarray(history, dtype=np.float64)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError('Задержки должны быть конечными неотрицательными числами.')
        return values, times[-1]


def predict(csv_path=None, at=None, model_directory=None, output_path=None, model_name='gru'):
    if output_path and Path(output_path).resolve() == Path(csv_path or DATA / 'traffic_delays.csv').resolve():
        raise ValueError('Файл прогноза не должен перезаписывать входную историю.')
    model, metadata = load_model(model_directory, model_name)
    history, origin = read_history(csv_path or DATA / 'traffic_delays.csv', at, window_size=MODEL_WINDOWS[model_name])
    values = forecast_array(model, history[None, :, :], origins=[origin])[0].tolist()
    result = {'forecast_origin': origin.astimezone(PROJECT_TZ).isoformat(),
              'target_time': (origin.astimezone(PROJECT_TZ) + timedelta(minutes=HORIZON_MINUTES)).isoformat(),
              'predicted_delays_minutes': values, 'predicted_delays_seconds': [value*60 for value in values],
              'selected_light': 'ABC'[int(np.argmin(values))],
              'model_run_id': metadata['run_id'], 'model_name': model_name}
    if output_path:
        atomic_json(output_path, result)
    return result


def make_control_example(model_directory=None):
    rows = load_data()
    origin = next(i for i in valid_origins(rows) if rows[i]['split'] == 'test')
    import io
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=['timestamp', *DELAYS])
    writer.writeheader()
    for row in rows[origin-MIN_HISTORY+1:origin+1]:
        writer.writerow({name: row[name] for name in writer.fieldnames})
    destination = ROOT / 'examples'
    atomic_bytes(destination / 'history.csv', stream.getvalue().encode('utf-8'))
    result = predict(destination / 'history.csv', model_directory=model_directory)
    atomic_json(destination / 'expected_prediction.json', result)
    atomic_json(destination / 'actual_target.json', {key: rows[origin+HORIZON][key] for key in ['timestamp', *DELAYS]})
    return result
