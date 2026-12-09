"""Models for three nonnegative delay forecasts, independent of CSV loading."""
import hashlib
import io
from pathlib import Path
import torch
from torch import nn

MODEL_NAMES = ('gru', 'ttm', 'arima')
MODEL_LABELS = {name: name.upper() for name in MODEL_NAMES}
MODEL_LABELS['baseline'] = 'Последние значения'
MODEL_SPECS = {
    'gru': dict(type='GRU', input_size=3, hidden_size=32, num_layers=1,
                bidirectional=False, bias=True, dropout=0, batch_first=True,
                output_size=3, output_activation='softplus'),
    'ttm': dict(type='TinyTimeMixer', revision='52-16-ft-r2.1', frequency_token=5,
                horizon_steps=4, output_size=3, output_activation='clip_nonnegative',
                features_sha256='5b48c32df50cbcf13c7a3925c120f49154a33ed0ba73bab6246fa7ac218de823',
                head_sha256='7d2dfc5ee5d2902b8fc17bc41ed9f29119189615747d121def4c6dc57cbee52e'),
    'arima': dict(type='ARIMA', candidate_orders=[[p, d, 0] for d in (0, 1) for p in (1, 2, 4)],
                  directions='independent', estimation='conditional_least_squares',
                  selection='minimum_validation_mse', horizon_steps=4,
                  output_activation='clip_nonnegative'),
}


def check_history(history):
    if history.ndim != 3 or history.shape[1:] != (52, 3):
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


class TrafficTTM(nn.Module):
    """Fixed IBM encoder/decoder and a shared, trainable fourth-step readout."""
    def __init__(self):
        super().__init__()
        def checked(name, key):
            content = (Path(__file__).parent / 'ttm' / name).read_bytes()
            if hashlib.sha256(content).hexdigest() != MODEL_SPECS['ttm'][key]:
                raise ValueError(f'Повреждён компонент IBM TTM: {name}')
            return io.BytesIO(content)
        self.features = torch.jit.load(checked('features.pt', 'features_sha256'), map_location='cpu')
        self.head = nn.Linear(224, 1)
        self.head.load_state_dict(torch.load(checked('initial_head.pt', 'head_sha256'),
                                             map_location='cpu', weights_only=True))

    def readout(self, features):
        standardized = self.head(features[..., :-2]).squeeze(-1)
        return (standardized * features[..., -1] + features[..., -2]).clamp_min(0)

    def forward(self, history):
        check_history(history)
        return self.readout(self.features(history))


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
        for _ in range(4):
            lags = series[:, -p:, :].flip(1).transpose(1, 2)
            following = self.coefficients[:, 0] + (lags * self.coefficients[:, 1:p+1]).sum(dim=2)
            series = torch.cat((series, following[:, None, :]), dim=1)
            last_level = last_level + following if d else following
        return last_level.clamp_min(0)


def create_model(name='gru'):
    factories = dict(gru=TrafficGRU, ttm=TrafficTTM, arima=TrafficARIMA)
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
