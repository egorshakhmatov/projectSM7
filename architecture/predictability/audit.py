"""Read-only ablation of the traffic generator and calendar-only forecasting.

Diagnostic variants are computed in memory, never written over the dataset.
They establish sensitivity to assumptions, not an achievable-accuracy bound.
"""
from __future__ import annotations
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline import DATA, atomic_json, metrics, load_data, valid_origins
from forecast_contract import HORIZON, MIN_HISTORY, SEASONAL_LOOKBACK
from ttm.calendar_features import calendar_tensor

MODES = ('original', 'daily_direction_randomness_off',
         'noise_weather_accidents_off', 'all_stochastic_off')


class RandomProxy:
    def __init__(self, original, disable_weather=False, disable_noise=False):
        self.original = original
        self.disable_weather = disable_weather
        self.disable_noise = disable_noise

    def default_rng(self, seed):
        generator = self.original.default_rng(seed)
        role = seed.spawn_key[-1]
        weather, noise = self.disable_weather and role == 1, self.disable_noise and role == 2
        class Generator:
            def __getattr__(self, name):
                return getattr(generator, name)
            def random(self, *args, **kwargs):
                return 1.0 if weather else generator.random(*args, **kwargs)
            def standard_t(self, df, size):
                return np.zeros(size) if noise else generator.standard_t(df, size)
        return Generator()

    def __getattr__(self, name):
        return getattr(self.original, name)


class NumpyProxy:
    def __init__(self, random):
        self.random = random
    def __getattr__(self, name):
        return getattr(np, name)


def generate_variant(rows, calibration, mode):
    if mode not in MODES:
        raise ValueError('Unknown diagnostic variant')
    path = DATA/'scenarios/build_dataset.py'
    spec = importlib.util.spec_from_file_location('diagnostic_scenario', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    contexts = {}
    original_context = module.context_for_days
    def context(days, holidays, rng):
        result = original_context(days, holidays, rng)
        for day, item in result.items():
            if mode in ('daily_direction_randomness_off', 'all_stochastic_off'):
                item['weights'] = np.ones(3)
            if mode == 'all_stochastic_off':
                item.update(volume=1.0, balanced=False)
            contexts[day.isoformat()] = dict(weights=np.asarray(item['weights']).tolist(), volume=item['volume'])
        return result
    module.context_for_days = context
    disable = mode in ('noise_weather_accidents_off', 'all_stochastic_off')
    module.np = NumpyProxy(RandomProxy(np.random, disable_weather=disable, disable_noise=disable))
    if disable:
        module.draw_accident = lambda *args: None
    civil = module.rezone(rows, ZoneInfo('America/Chicago'))
    result, report = module.generate(civil, calibration)
    values = np.asarray([[float(r['delay_'+d]) for d in 'ABC'] for r in result])
    return values, contexts, dict(accidents=len(report['accidents']), weather_episodes=len(report['weather_episodes']))


def evaluate_calendar(values, rows, origins):
    from datetime import datetime
    times = [rows[i]['timestamp'] for i in origins]
    target_times = [datetime.fromisoformat(rows[i+HORIZON]['timestamp']) for i in origins]
    civil_times = [t.astimezone(ZoneInfo('America/Chicago')) for t in target_times]
    actual = values[np.asarray(origins)+HORIZON]
    labels = actual.argmin(1)
    split = np.asarray([rows[i]['split'] for i in origins])
    train = split == 'train'
    probabilities = (np.bincount(labels[train], minlength=3)+1)/(train.sum()+3)
    candidates = {'train_majority': np.full(len(labels), int(probabilities.argmax())),
                  'seasonal_naive': values[np.asarray(origins)-SEASONAL_LOOKBACK].argmin(1)}
    for name, keys in (
        ('weekday_quarter_hour', [(t.weekday(), t.hour*4+t.minute//15) for t in target_times]),
        ('season_weekday_hour', [(t.month%12//3, t.weekday(), t.hour) for t in target_times]),
        ('civil_weekday_quarter_hour', [(t.weekday(), t.hour*4+t.minute//15) for t in civil_times]),
        ('civil_season_weekday_hour', [(t.month%12//3, t.weekday(), t.hour) for t in civil_times]),
    ):
        counts = {}
        for key, label, eligible in zip(keys, labels, train):
            if eligible:
                counts.setdefault(key, np.zeros(3))[label] += 1
        candidates[name] = np.asarray([(counts.get(key, np.zeros(3))+3*probabilities).argmax() for key in keys])
    # Both regressions use exactly the known target calendar and train rows only.
    features = calendar_tensor(times).numpy().astype('float64')
    mean, scale = features[train].mean(0), features[train].std(0)
    x = np.c_[np.ones(len(features)), (features-mean)/np.maximum(scale, 1e-6)]
    penalty = np.eye(x.shape[1])*10
    penalty[0, 0] = 0
    gram = x[train].T@x[train]+penalty
    for name, target, maximum in (
        ('calendar_ridge_classification', np.eye(3)[labels], True),
        ('calendar_ridge_delay_regression', actual, False),
    ):
        weights = np.linalg.solve(gram, x[train].T@target[train])
        output = x@weights
        candidates[name] = output.argmax(1) if maximum else output.argmin(1)
    results = {}
    for name, predicted in candidates.items():
        results[name] = {}
        for group in ('train', 'validation', 'test'):
            mask = split == group
            truth, choices = actual[mask], predicted[mask]
            chosen = truth[np.arange(mask.sum()), choices]
            correct = chosen == truth.min(1)
            per_class = [np.mean(choices[labels[mask] == d] == d) for d in range(3) if np.any(labels[mask] == d)]
            results[name][group] = dict(examples=int(mask.sum()), accuracy=float(correct.mean()),
                balanced_accuracy=float(np.mean(per_class)), extra_delay_seconds=float(np.mean(chosen-truth.min(1))*60),
                actual_best_counts=np.bincount(labels[mask], minlength=3).tolist(),
                recommendation_counts=np.bincount(choices, minlength=3).tolist())
    learned = [name for name in candidates if name not in ('train_majority', 'seasonal_naive')]
    best = max(learned, key=lambda name: results[name]['validation']['accuracy'])
    # Resample whole target dates, not highly correlated individual 15-minute rows.
    test = split == 'test'
    correct = actual[test][np.arange(test.sum()), candidates[best][test]] == actual[test].min(1)
    days = np.asarray([t.date().isoformat() for t in target_times])[test]
    unique, inverse = np.unique(days, return_inverse=True)
    totals = np.bincount(inverse)
    successes = np.bincount(inverse, weights=correct)
    indices = np.random.default_rng(42).integers(len(unique), size=(1000, len(unique)))
    bootstrap = successes[indices].sum(1)/totals[indices].sum(1)
    return dict(candidates=results, selected_on_validation=best,
                selected_test_accuracy_day_bootstrap_95=np.quantile(bootstrap, [.025, .975]).tolist(),
                test_calendar_days=len(unique),
                test_direction_margin_seconds=dict(
                    median=float(np.median(np.diff(np.sort(actual[test], axis=1)[:, :2], axis=1))*60),
                    within_one_second=float(np.mean(np.diff(np.sort(actual[test], axis=1)[:, :2], axis=1)[:, 0]*60 <= 1)),
                    within_two_seconds=float(np.mean(np.diff(np.sort(actual[test], axis=1)[:, :2], axis=1)[:, 0]*60 <= 2))),
                selected_test_daily_scores={str(day): dict(examples=int(n), correct=int(c))
                                            for day, n, c in zip(unique, totals, successes)})


def run(output=None):
    rows = load_data()
    files = [DATA/'traffic_delays.csv', DATA/'provenance.json', DATA/'scenarios/build_dataset.py']
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    origins = list(valid_origins(rows))
    calibration = json.loads((DATA/'scenarios/calibration.json').read_text(encoding='utf-8'))
    original = np.asarray([[float(r['delay_'+d]) for d in 'ABC'] for r in rows])
    result = dict(method='Controlled in-memory generator ablations; no production dataset replacement',
                  horizon_steps=HORIZON, common_min_history=MIN_HISTORY, seed=20261205,
                  source_hashes=before, audit_sha256_lf=hashlib.sha256(Path(__file__).read_bytes().replace(b'\r\n', b'\n')).hexdigest(), variants={},
                  limits=['Not a Bayes-accuracy ceiling or a promise of 60–75%.',
                          'Counterfactual variants change the learning problem; reported for diagnosis only.',
                          'Best calendar method selected on validation, test is exploratory and already viewed.',
                          'One generator seed; day bootstrap addresses within-day dependence, not all model uncertainty.'])
    for mode in MODES:
        print('Generating diagnostic variant:', mode, flush=True)
        values, contexts, events = generate_variant(rows, calibration, mode)
        if mode == 'original':
            np.testing.assert_array_equal(values, original)
        info = evaluate_calendar(values, rows, origins)
        info.update(events=events, direction_label_changed_from_original=float(np.mean(values.argmin(1) != original.argmin(1))))
        if mode == 'original':
            weights = np.asarray([item['weights'] for item in contexts.values()])
            info['daily_weights'] = dict(days=len(weights),
                least_loaded_direction_counts=np.bincount(weights.argmin(1), minlength=3).tolist(),
                lag_correlations={str(lag): [float(np.corrcoef(weights[:-lag, d], weights[lag:, d])[0, 1]) for d in range(3)] for lag in (1, 7, 30)})
        result['variants'][mode] = info
        best = info['selected_on_validation']
        print(mode, best, 'validation', info['candidates'][best]['validation']['accuracy'],
              'test', info['candidates'][best]['test']['accuracy'], flush=True)
    assert before == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    result['dataset_and_generator_unchanged'] = True
    target = Path(output) if output else ROOT/'results/predictability/audit.json'
    atomic_json(target, result)
    print('Saved', target, flush=True)
    return result


if __name__ == '__main__':
    run()
