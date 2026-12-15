"""Fixed-budget warm-start ablations. Search never loads test; assessment is separate.

Run with the architecture Python environment: python -m ttm_tuning.experiment search
and, after selection.json exists, python -m ttm_tuning.experiment assess.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

import pipeline as p
from history_windows import WindowDataset
from ttm.calendar_features import calendar_tensor
from .methods import InteractionForecaster, delay_and_choice_loss, selection_key

HERE = Path(__file__).resolve().parent
RESULTS = HERE / 'results'
BASELINES = HERE / 'baselines'
FAMILIES = ('ttm_r2_linear', 'ttm_r2_full')
EXPECTED_DATA = 'cb5247b99b50299aea4c967e918f089f76ae254d240d95ac6aaa89766c558275'
RECIPES = [
    dict(name='continue_mse', interactions=False, choice_weight=0., conservative=False),
    dict(name='choice_loss', interactions=False, choice_weight=.02, conservative=False),
    dict(name='calendar_interactions', interactions=True, choice_weight=0., conservative=False),
    dict(name='combined', interactions=True, choice_weight=.02, conservative=False),
    dict(name='combined_conservative', interactions=True, choice_weight=.02, conservative=True),
]


def setup(seed=42):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)


def verify_data():
    if p.csv_digest(p.DATA / 'traffic_delays.csv') != EXPECTED_DATA:
        raise ValueError('Dataset changed; this frozen experiment protocol is no longer applicable.')


def dataset(split):
    x, y, origins = p.load_split(split, include_origins=True, window_size=1536)
    return WindowDataset(x, y, calendar_tensor(origins)), x, y, origins


def predictions(model, loader):
    model.eval()
    device = next(model.parameters()).device
    out = []
    with torch.inference_mode():
        for x, _, c in loader:
            forward = model.forward_encoded if getattr(loader.dataset, 'encoded', False) else model
            out.append(forward(x.to(device), c.to(device)).float().cpu().numpy())
    return np.concatenate(out)


def score(y, pred):
    result = p.metrics(y, pred)
    actual_class = np.asarray(y).argmin(axis=1)
    chosen = pred.argmin(axis=1)
    correct = np.asarray(y)[np.arange(len(y)), chosen] == np.asarray(y).min(axis=1)
    result.update(mse=float(np.mean((np.asarray(y, dtype=float)-pred)**2)),
                  mean_mae_seconds=float(np.abs(np.asarray(y)-pred).mean()*60),
                  balanced_accuracy=float(np.mean([correct[actual_class==i].mean() for i in range(3)
                                                   if (actual_class==i).any()])),
                  zero_prediction_share=float(np.mean(pred==0)))
    return result


def baseline_model(family):
    return p.load_model(BASELINES / family, family)[0]


def feature_cache(model, source, path):
    """FP32 cache equals the production FP32 inference path, not AMP approximations."""
    model.eval()
    width = model.backbone.head.in_features + 2
    memory = np.lib.format.open_memmap(path, mode='w+', dtype=np.float32,
                                      shape=(len(source), 3, width))
    position = 0
    with torch.inference_mode():
        for x, *_ in DataLoader(source, batch_size=128):
            z = model.backbone.encode(x.cuda()).cpu().numpy()
            memory[position:position+len(x)] = z
            position += len(x)
    memory.flush()
    result = WindowDataset(memory, source.target.numpy(), source.calendar)
    result.encoded = True
    return result


def fit(family, recipe, train_data, validation_data, baseline_score, *, seed=42, suffix=''):
    setup(seed)
    model = baseline_model(family)
    if recipe['interactions']:
        model = InteractionForecaster.from_standard(model)
    model.cuda()
    # Constructors consume random numbers even when their weights are overwritten.
    # Reset here so added zero columns do not change Full's dropout sequence.
    setup(seed)
    linear = family.endswith('linear')
    conservative = recipe['conservative']
    encoder_lr = 5e-6 if conservative else 2e-5
    head_lr = 3e-4 if conservative else 5e-4
    head = list(model.backbone.head.parameters()) + list(model.calendar.parameters())
    if linear:
        parameters = head
    else:
        head_ids = {id(v) for v in head}
        parameters = [dict(params=[v for v in model.parameters() if id(v) not in head_ids], lr=encoder_lr),
                      dict(params=head, lr=head_lr)]
    optimizer_class = torch.optim.AdamW if conservative else torch.optim.Adam
    kwargs = dict(lr=head_lr)
    if conservative:
        kwargs['weight_decay'] = 1e-4
    optimizer = optimizer_class(parameters, **kwargs)
    scaler = torch.amp.GradScaler('cuda') if not linear else None
    batch = 512 if linear else 128
    loader = DataLoader(train_data, batch_size=batch, shuffle=True, drop_last=False,
                        generator=torch.Generator().manual_seed(seed))
    validation = DataLoader(validation_data, batch_size=512 if linear else 128)
    out = RESULTS / family / (recipe['name'] + suffix)
    out.mkdir(parents=True, exist_ok=True)
    epochs, patience = (15, 4) if linear else (10, 3)
    # Epoch zero is the already trained parent. New features initially add zero.
    best = baseline_score
    best_epoch, stale = 0, 0
    history = []
    torch.save({k:v.detach().cpu().clone() for k,v in model.state_dict().items()}, out / 'best_state.pt')
    started = time.monotonic()
    for epoch in range(1, epochs+1):
        tick = time.monotonic()
        model.train()
        total_loss, total_mse = 0., 0.
        for x, y, c in loader:
            optimizer.zero_grad(set_to_none=True)
            x, y, c = x.cuda(), y.cuda(), c.cuda()
            with torch.autocast('cuda', dtype=torch.float16, enabled=scaler is not None):
                pred = model.forward_encoded(x, c) if linear else model(x, c)
                loss = delay_and_choice_loss(pred, y, choice_weight=recipe['choice_weight'])
            if not torch.isfinite(loss):
                raise ValueError('Non-finite training loss.')
            if scaler is None:
                loss.backward()
            else:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_((v for v in model.parameters() if v.requires_grad), 1.)
            if scaler is None:
                optimizer.step()
            else:
                scaler.step(optimizer)
                scaler.update()
            total_loss += loss.item()*len(y)
            total_mse += (pred.float()-y).square().mean().item()*len(y)
        pred = predictions(model, validation)
        current = score(validation_data.target.numpy(), pred)
        # A predeclared numeric-error guard prevents a classifier from wrecking delays.
        eligible = (current['mean_mae_seconds'] <= baseline_score['mean_mae_seconds']*1.10 and
                    current['mean_extra_delay_minutes'] <= baseline_score['mean_extra_delay_minutes']*1.10)
        if eligible and selection_key(current) > selection_key(best):
            best, best_epoch, stale = current, epoch, 0
            torch.save({k:v.detach().cpu().clone() for k,v in model.state_dict().items()}, out / 'best_state.pt')
        else:
            stale += 1
        history.append(dict(epoch=epoch, train_objective=total_loss/len(train_data),
                            train_mse=total_mse/len(train_data), validation_mse=current['mse'],
                            validation_accuracy=current['correct_choice_rate'],
                            validation_regret_minutes=current['mean_extra_delay_minutes'],
                            eligible=eligible))
        p.atomic_json(out / 'history.json', history)
        print(f'{family}/{recipe["name"]}{suffix} {epoch}/{epochs}: '
              f'val choice={current["correct_choice_rate"]:.3%}; MAE={current["mean_mae_seconds"]:.3f}s; '
              f'best={best_epoch}; {time.monotonic()-tick:.1f}s', flush=True)
        if stale >= patience:
            break
    result = dict(family=family, recipe=recipe, seed=seed, best_epoch=best_epoch, validation=best,
                  parent_validation=baseline_score, seconds=round(time.monotonic()-started, 2),
                  epochs=len(history), state_sha256=hashlib.sha256((out/'best_state.pt').read_bytes()).hexdigest(),
                  parent_metadata_sha256=hashlib.sha256((BASELINES/family/'metadata.json').read_bytes()).hexdigest(),
                  test_used_for_selection=False, optimizer=optimizer_class.__name__, encoder_lr=encoder_lr,
                  head_lr=head_lr, weight_decay=1e-4 if conservative else 0., max_epochs=epochs, patience=patience,
                  trainable_parameters=sum(v.numel() for v in model.parameters() if v.requires_grad))
    p.atomic_json(out / 'result.json', result)
    del model, optimizer
    torch.cuda.empty_cache()
    return result


def search():
    verify_data()
    RESULTS.mkdir(parents=True, exist_ok=True)
    protocol = dict(dataset_sha256_lf=EXPECTED_DATA, seed=42, horizon_days=30, context=1536,
                    split='70/15/15', selection='validation accuracy, regret, MSE; parent eligible',
                    maximum_mae_and_regret_multiplier=1.10, temperature_minutes=.10,
                    initialization='warm start: current v5 family-specific published checkpoint; optimizer reset',
                    validation_fp32=True, recipes=RECIPES,
                    linear_budget=dict(max_epochs=15, patience=4), full_budget=dict(max_epochs=10, patience=3),
                    test_used_for_selection=False,
                    caveat='The old test has already been viewed; this is exploratory, not an untouched holdout.')
    if (HERE / 'protocol.json').exists():
        if json.loads((HERE/'protocol.json').read_text(encoding='utf-8')) != protocol:
            raise ValueError('Existing protocol differs; use another experiment directory.')
    else:
        p.atomic_json(HERE / 'protocol.json', protocol)
    for family in FAMILIES:
        if not (BASELINES/family/'metadata.json').exists():
            shutil.copytree(p.default_model_directory(family), BASELINES/family)
    train_data, *_ = dataset('train')
    validation_data, _, y_val, _ = dataset('validation')
    summary, selected = {}, {}
    cache_dir = p.ROOT / '.runtime' / 'ttm-tuning-cache'
    cache_dir.mkdir(parents=True, exist_ok=True)
    for family in FAMILIES:
        model = baseline_model(family).cuda()
        baseline = score(y_val, predictions(model, DataLoader(validation_data, batch_size=128)))
        candidates = []
        td, vd = train_data, validation_data
        if family.endswith('linear'):
            td = feature_cache(model, train_data, cache_dir/'train.npy')
            vd = feature_cache(model, validation_data, cache_dir/'validation.npy')
        del model
        for recipe in RECIPES:
            if family.endswith('linear') and recipe['conservative']:
                continue
            path = RESULTS/family/recipe['name']/'result.json'
            result = json.loads(path.read_text(encoding='utf-8')) if path.exists() else fit(family, recipe, td, vd, baseline)
            candidates.append(result)
        best = max(candidates, key=lambda x: selection_key(x['validation']))
        summary[family] = dict(parent_validation=baseline, candidates=candidates)
        selected[family] = best
        p.atomic_json(HERE / 'search_summary.json', summary)
        print('SELECTED', family, best['recipe']['name'], best['validation']['correct_choice_rate'], flush=True)
    verify_data()
    p.atomic_json(HERE / 'selection.json', dict(dataset_sha256_lf=EXPECTED_DATA, families=selected,
                                               selected_before_test=True, test_used_for_selection=False))


def restore_candidate(family, selection, *, device=None):
    # Full checkpoints include frozen layers; no parent weights or download needed.
    model = p.create_forecaster(family, pretrained=False,legacy=True)
    if selection['recipe']['interactions']:
        model = InteractionForecaster.from_standard(model)
    path = RESULTS/family/selection['recipe']['name']/'best_state.pt'
    if hashlib.sha256(path.read_bytes()).hexdigest() != selection['state_sha256']:
        raise ValueError('Candidate weights changed after selection.')
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
    return model.to(device or ('cuda' if torch.cuda.is_available() else 'cpu')).eval()


def assess():
    verify_data()
    selection = json.loads((HERE/'selection.json').read_text(encoding='utf-8'))
    if selection['dataset_sha256_lf'] != EXPECTED_DATA or not selection['selected_before_test']:
        raise ValueError('Selection was not frozen on this dataset.')
    result = dict(dataset_sha256_lf=EXPECTED_DATA,
                  selection_sha256=hashlib.sha256((HERE/'selection.json').read_bytes()).hexdigest(),
                  selection_unchanged_after_test=True, models={})
    test_data, x, y, origins = dataset('test')
    loader = DataLoader(test_data, batch_size=128)
    for family in FAMILIES:
        for label, model in (('parent', baseline_model(family).cuda()),
                             ('selected', restore_candidate(family, selection['families'][family]))):
            pred = predictions(model, loader)
            result['models'][f'{family}/{label}'] = score(y, pred)
            np.savez_compressed(RESULTS / f'{family}_{label}_test.npz', prediction=pred, actual=y,
                                origins=np.asarray([str(t) for t in origins]))
            del model
    p.atomic_json(HERE/'assessment.json', result)
    for family in FAMILIES:
        before, after = (result['models'][f'{family}/{s}'] for s in ('parent','selected'))
        print(f'{family}: test accuracy {before["correct_choice_rate"]:.3%} -> {after["correct_choice_rate"]:.3%}; '
              f'MAE {before["mean_mae_seconds"]:.3f}s -> {after["mean_mae_seconds"]:.3f}s; '
              f'regret {before["mean_extra_delay_minutes"]*60:.3f}s -> '
              f'{after["mean_extra_delay_minutes"]*60:.3f}s', flush=True)


if __name__ == '__main__':
    setup()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['search', 'assess'])
    args = parser.parse_args()
    (search if args.stage=='search' else assess)()
