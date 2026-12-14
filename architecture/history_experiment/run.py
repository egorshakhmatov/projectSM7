"""Compare history lengths on identical origins. Run from any directory."""
from __future__ import annotations

import argparse
import hashlib
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn

ARCHITECTURE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ARCHITECTURE))

from arima_training import fit_arima
from model import MODEL_NAMES, TrafficGRU, create_model
from pipeline import DATA, atomic_bytes, atomic_json, configuration, metrics
from prepare_data import DELAYS, HORIZON, WINDOW, csv_digest, load_data

DEFAULT_WINDOWS = (52, 96, 192, 672)
# Keep the most recent seven hours at full resolution for IBM's 52-point checkpoint.
RECENT_POINTS = 28
SEED = 42


class History:
    def __init__(self, rows, common_window, device):
        self.rows = rows
        self.values = np.array([[float(row[col]) for col in DELAYS] for row in rows])
        values = torch.as_tensor(self.values, dtype=torch.float32, device=device)
        self.tensor = values
        self.sums = torch.cat((values.new_zeros(1, 3), values.cumsum(0, dtype=torch.float64)))
        self.common_window = common_window
        self.device = device

    def origins(self, split):
        # load_data has validated a contiguous grid and contiguous splits.
        indices = np.flatnonzero([row['split'] == split for row in self.rows])
        if len(indices) < self.common_window + HORIZON:
            return torch.empty(0, dtype=torch.long, device=self.device)
        return torch.arange(indices[0] + self.common_window - 1, indices[-1] - HORIZON + 1,
                            device=self.device)

    def inputs(self, origins, length, ttm=False):
        if ttm and length > WINDOW:
            count = WINDOW - RECENT_POINTS
            # Disjoint contiguous bins covering every older measurement exactly once.
            edges = torch.arange(count + 1, device=self.device) * (length - RECENT_POINTS) // count
            starts = origins[:, None] - length + 1 + edges
            averages = ((self.sums[starts[:, 1:]] - self.sums[starts[:, :-1]]) /
                        edges.diff()[None, :, None]).to(self.tensor.dtype)
            recent = self.inputs(origins, RECENT_POINTS)
            return torch.cat((averages, recent), dim=1)
        offsets = torch.arange(1 - length, 1, device=self.device)
        return self.tensor[origins[:, None] + offsets]

    def targets(self, origins):
        return self.values[origins.cpu().numpy() + HORIZON]


class VariableHistoryGRU(TrafficGRU):
    """The same layers and forecast horizon as the desktop GRU."""
    def forward(self, history):
        _, hidden = self.gru(history)
        return nn.functional.softplus(self.output(hidden[0]))


def fit_neural(name, length, history, train, validation, max_epochs):
    torch.manual_seed(SEED)
    config = configuration(name)['training']
    is_ttm = name.startswith('ttm_')
    model = (create_model(name) if is_ttm else VariableHistoryGRU()).to(history.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])
    batch_size = config['batch_size']
    best_state = None
    best_epoch, best_loss = 0, math.inf
    log = []
    started = time.monotonic()
    for epoch in range(1, max_epochs + 1):
        step_start = time.monotonic()
        model.train()
        order = torch.randperm(len(train), device=train.device)
        train_total = history.tensor.new_zeros(())
        for batch in train[order].split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            forecast = model(history.inputs(batch, length, is_ttm))
            loss = nn.functional.mse_loss(forecast, history.tensor[batch + HORIZON])
            loss.backward()
            optimizer.step()
            train_total += loss.detach() * len(batch)
        predictions = forecast_all(model, history, validation, length, is_ttm)
        valid_loss = float(np.square(predictions - history.targets(validation)).mean())
        train_loss = (train_total / len(train)).item()
        if not math.isfinite(valid_loss) or not math.isfinite(train_loss):
            raise ValueError(f'Неконечная ошибка {name}, окно {length}')
        if valid_loss < best_loss:
            best_loss, best_epoch = valid_loss, epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        log.append(dict(epoch=epoch, train_mse=train_loss, validation_mse=valid_loss))
        print(f'{name} / {length} | {epoch}/{max_epochs} | validation MSE {valid_loss:.6f} | '
              f'{time.monotonic() - step_start:.1f} с', flush=True)
        if epoch - best_epoch >= config['early_stopping_patience']:
            break
    model.load_state_dict(best_state)
    return model, dict(best_epoch=best_epoch, validation_mse=best_loss, history=log,
                       seconds=round(time.monotonic() - started, 2))


@torch.inference_mode()
def forecast_all(model, history, origins, length, is_ttm):
    model.eval()
    return torch.cat([model(history.inputs(batch, length, is_ttm)).cpu()
                      for batch in origins.split(256)]).numpy()


def interval(rows, origins):
    return [rows[int(i) + HORIZON]['timestamp'] for i in (origins[0].item(), origins[-1].item())]


def main():
    if HORIZON != 4:
        raise SystemExit("Исторический эксперимент на 60 минут: используйте версию af902b7.")
    parser = argparse.ArgumentParser(description='Сравнение длительности истории СМ7')
    parser.add_argument('--windows', type=int, nargs='+', default=DEFAULT_WINDOWS)
    parser.add_argument('--max-epochs', type=int, default=30)
    parser.add_argument('--output', type=Path, default=ARCHITECTURE / 'results/history_experiment')
    args = parser.parse_args()
    windows = sorted(set(args.windows))
    if min(windows) < WINDOW or args.max_epochs < 1:
        parser.error(f'Длина истории должна быть от {WINDOW}, число эпох от 1.')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    dataset_hash = csv_digest(DATA / 'traffic_delays.csv')
    rows = load_data()
    history = History(rows, max(windows), device)
    train, validation, test = (history.origins(split) for split in ('train', 'validation', 'test'))
    if not all(len(origins) for origins in (train, validation, test)):
        parser.error('В каждой выборке должно быть хотя бы одно полное окно.')
    print(f'{device} | train {len(train)}, validation {len(validation)}, test {len(test)}', flush=True)
    report = {
        'dataset_sha256_lf': dataset_hash,
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes().replace(b'\r\n', b'\n')).hexdigest(),
        'windows': windows,
        'seed': SEED,
        'torch': torch.__version__,
        'device': torch.cuda.get_device_name() if device == 'cuda' else 'cpu',
        'max_epochs': args.max_epochs,
        'frequency_minutes': 15,
        'horizon_steps': HORIZON,
        'ttm_recent_points_at_full_resolution': RECENT_POINTS,
        'ttm_bins_for_older_points': WINDOW - RECENT_POINTS,
        'splits': {name: dict(examples=len(origins), target_interval=interval(rows, origins))
                   for name, origins in zip(('train','validation','test'), (train,validation,test))},
        'models': {},
    }
    trained = {}
    # ARIMA uses the same last lags regardless of input length.
    arima, details = fit_arima(history.inputs(train, WINDOW).cpu().numpy(),
                               history.inputs(validation, WINDOW).cpu().numpy(),
                               history.targets(validation), print, None)
    trained['arima'] = {WINDOW: (arima.to(device), details)}
    for name in MODEL_NAMES:
        if name != 'arima':
            trained[name] = {length: fit_neural(name, length, history, train, validation, args.max_epochs)
                             for length in windows}

    # The test decision is computed once after selection on validation.
    for name, variants in trained.items():
        report['models'][name] = {}
        for length, (model, details) in variants.items():
            is_ttm = name.startswith('ttm_')
            results = {}
            for split, origins in (('validation', validation), ('test', test)):
                actual = history.targets(origins)
                predicted = forecast_all(model, history, origins, length, is_ttm)
                results[split] = metrics(actual, predicted)
                results[split]['mean_mae_seconds'] = float(np.abs(actual - predicted).mean() * 60)
            report['models'][name][str(length)] = {**details, **results}
    report['baseline'] = {split: metrics(history.targets(origins), history.values[origins.cpu().numpy()])
                          for split, origins in (('validation', validation), ('test', test))}
    if dataset_hash != csv_digest(DATA / 'traffic_delays.csv'):
        raise ValueError('Датасет изменился во время эксперимента.')
    import io
    for name, variants in trained.items():
        for length, (model, _) in variants.items():
            buffer = io.BytesIO()
            torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, buffer)
            atomic_bytes(args.output / 'weights' / f'{name}_{length}.pt', buffer.getvalue())
    atomic_json(args.output / 'metrics.json', report)
    print(args.output / 'metrics.json', flush=True)


if __name__ == '__main__':
    main()
