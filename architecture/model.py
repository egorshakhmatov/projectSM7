"""Models for three nonnegative delay forecasts, independent of CSV loading."""
import io
from ttm.full import FullTTM
import torch
from torch import nn
from forecast_contract import WINDOW, HORIZON

MODEL_NAMES = ('gru', 'arima', 'ttm_full', 'ttm_mix')
MODEL_LABELS = {name: name.upper() for name in MODEL_NAMES}
MODEL_LABELS.update(ttm_full='TTM Full', ttm_mix='TTM Full + Channel-Mixing')
MODEL_LABELS['baseline'] = 'Baseline'
MODEL_SPECS = {
    'gru': dict(type='GRU', input_size=3, hidden_size=32, num_layers=1,
                bidirectional=False, bias=True, dropout=0, batch_first=True,
                output_size=3, output_activation='softplus'),
    'arima': dict(type='ARIMA', candidate_orders=[[p, d, 0] for d in (0, 1) for p in (1, 2, 4)],
                  directions='independent', estimation='conditional_least_squares',
                  selection='minimum_validation_mse', horizon_steps=HORIZON,
                  output_activation='clip_nonnegative'),
}


for name in ('ttm_full', 'ttm_mix'):
    MODEL_SPECS[name] = dict(type='TinyTimeMixer', revision='52-16-ft-r2.1', frequency_token=5,
                             horizon_steps=HORIZON, output_size=3, output_activation='clip_nonnegative',
                             dropout=0.1, channel_mixing=name == 'ttm_mix', trainable='all',
                             head_init='zero_direct_30d',
                             initial_sha256='c003261c7a9d9cda5a21ec45f6267bd0f3c2e0357e46ef5bb9713159696df1aa')


def check_history(history):
    if history.ndim != 3 or history.shape[1:] != (WINDOW, 3):
        raise ValueError('Ожидается вход [размер пакета, 52, 3].')


class TrafficGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(3, 32, num_layers=1, batch_first=True)
        self.output = nn.Linear(32, 3)

    def forward(self, history):
        check_history(history)
        _, hidden = self.gru(history)
        return nn.functional.softplus(self.output(hidden[0]))


class TrafficARIMA(nn.Module):
    """Three independent ARIMA(p,d,0) models; buffers store fitted statistics."""
    def __init__(self):
        super().__init__()
        self.register_buffer('coefficients', torch.zeros(3, 5, dtype=torch.float64))
        self.register_buffer('order', torch.tensor([1, 0], dtype=torch.int64))

    def forward(self, history):
        check_history(history)
        p, d = self.order.tolist()
        if p not in (1, 2, 4) or d not in (0, 1):
            raise ValueError('Несовместимый порядок ARIMA.')
        values = history.to(torch.float64)
        series = values.diff(dim=1) if d else values
        last_level = values[:, -1, :]
        # Companion matrix advances the p most recent lags, a running
        # integrated level (d=1), and a constant intercept coordinate.
        # Matrix exponentiation gives the exact recursive ARIMA forecast
        # in O(log HORIZON) small matrices, without allocating future rows.
        width = p + d + 1
        transition = values.new_zeros((3, width, width))
        transition[:, 0, :p] = self.coefficients[:, 1:p+1]
        transition[:, 0, -1] = self.coefficients[:, 0]
        for lag in range(1, p):
            transition[:, lag, lag-1] = 1
        transition[:, -1, -1] = 1
        if d:
            transition[:, p, :p] = transition[:, 0, :p]
            transition[:, p, p] = 1
            transition[:, p, -1] = transition[:, 0, -1]
        lags = series[:, -p:, :].flip(1).transpose(1, 2)
        parts = [lags]
        if d:
            parts.append(last_level.unsqueeze(-1))
        parts.append(values.new_ones((len(values), 3, 1)))
        initial = torch.cat(parts, dim=-1)
        power = torch.linalg.matrix_power(transition, HORIZON)
        final = (power[None, :, :, :] * initial[:, :, None, :]).sum(-1)
        return final[:, :, p if d else 0].clamp_min(0)


def create_model(name='gru'):
    if name in ('ttm_full', 'ttm_mix'):
        return FullTTM(MODEL_SPECS[name])
    factories = dict(gru=TrafficGRU, arima=TrafficARIMA)
    if name not in factories:
        raise ValueError(f'Неизвестная модель: {name}')
    return factories[name]()


def verify_model():
    """Technical test on fixed tensors; no dataset or traffic forecast."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = TrafficGRU().cpu()
        parameters = sum(p.numel() for p in model.parameters())
        if parameters != 3651:
            raise RuntimeError(f"Неверное число параметров: {parameters}")
        history = torch.linspace(0, 4, 312, dtype=torch.float32).reshape(2, 52, 3)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        before = {key: value.clone() for key, value in model.state_dict().items()}
        loss = nn.MSELoss()(model(history), torch.tensor([[0.5, 1.0, 2.0], [1.5, 0.7, 1.0]]))
        loss.backward()
        optimizer.step()
        if not any(not torch.equal(value, before[key]) for key, value in model.state_dict().items()):
            raise RuntimeError("Веса не изменились после шага обучения.")
        model.eval()
        with torch.inference_mode():
            expected = model(history)
        if not torch.isfinite(expected).all() or (expected < 0).any():
            raise RuntimeError("Неверные прогнозируемые задержки.")
        buffer = io.BytesIO()
        torch.save(model.state_dict(), buffer)
        buffer.seek(0)
        restored = TrafficGRU().cpu()
        restored.load_state_dict(torch.load(buffer, map_location="cpu", weights_only=True))
        restored.eval()
        with torch.inference_mode():
            if not torch.equal(expected, restored(history)):
                raise RuntimeError("Результат изменился после загрузки весов.")
        return {"parameters": parameters, "device": "cpu", "output_shape": list(expected.shape), "training_step": True, "weights_roundtrip": True, "forecast": False}
