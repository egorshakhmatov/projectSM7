"""Conditional least-squares fitting for the supported ARIMA(p,d,0) subset."""
import numpy as np
import torch
from model import MODEL_SPECS, TrafficARIMA


def fit_arima(x_train, x_validation, y_validation, report, cancel):
    train = np.asarray(x_train, dtype=np.float64)
    validation = torch.as_tensor(np.asarray(x_validation), dtype=torch.float64)
    targets = np.asarray(y_validation, dtype=np.float64)
    candidates = []
    best_model, best_loss = None, float('inf')
    for p, d, q in MODEL_SPECS['arima']['candidate_orders']:
        if cancel is not None and cancel.is_set():
            raise ValueError('Обучение отменено. Ранее опубликованная модель сохранена.')
        series = np.diff(train, axis=1) if d else train
        model = TrafficARIMA()
        model.order.copy_(torch.tensor([p, d]))
        for direction in range(3):
            # One unique one-step training endpoint per valid input window.
            # Both its response and lags are inside train history; no source boundary is crossed.
            lags = series[:, -p-1:-1, direction][:, ::-1]
            design = np.column_stack((np.ones(len(lags)), lags))
            coefficients = np.linalg.lstsq(design, series[:, -1, direction], rcond=None)[0]
            model.coefficients[direction, :p+1].copy_(torch.from_numpy(coefficients))
        with torch.inference_mode():
            predictions = model(validation).numpy()
        loss = float(np.mean((predictions - targets)**2))
        if not np.isfinite(loss):
            raise ValueError('ARIMA выдала неконечную ошибку на validation.')
        candidates.append({'order': [p, d, q], 'validation_mse': loss})
        report(f'ARIMA({p},{d},{q}): MSE validation={loss:.6f}')
        if loss < best_loss:
            best_model, best_loss = model, loss
    p, d = best_model.order.tolist()
    return best_model, {'selected_order': [p, d, 0], 'validation_candidates': candidates,
                        'validation_mse': best_loss}
