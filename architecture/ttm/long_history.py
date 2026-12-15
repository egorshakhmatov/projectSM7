"""IBM R2/R3 encoders and decoders with a direct t+30-day linear readout.

The upstream forecasting and quantile heads target 720 steps and are excluded.
Only real, complete contexts are accepted. No history padding or resampling.
"""
import hashlib
import json
from pathlib import Path
import urllib.request

import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
CHECKPOINTS = json.loads((ROOT / 'checkpoints.json').read_text(encoding='utf-8'))


def checkpoint_file(key):
    """Fetch pinned IBM weights on first training; saved SM7 models work offline."""
    from filelock import FileLock
    spec = CHECKPOINTS[key]
    directory = ROOT.parent / '.runtime' / 'ttm' / key
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'model.safetensors'
    expected = spec['sha256']['model.safetensors']
    def valid():
        return path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == expected
    with FileLock(str(directory / 'download.lock'), timeout=600):
        if not valid():
            url = f"https://huggingface.co/{spec['repository']}/resolve/{spec['commit']}/model.safetensors"
            temporary = directory / 'model.safetensors.part'
            try:
                with urllib.request.urlopen(url, timeout=120) as response, temporary.open('wb') as stream:
                    while content := response.read(1024 * 1024):
                        stream.write(content)
                if hashlib.sha256(temporary.read_bytes()).hexdigest() != expected:
                    raise ValueError('Контрольная сумма загруженных весов IBM TTM не совпала.')
                temporary.replace(path)
            except OSError as error:
                raise ValueError('Не удалось скачать начальные веса IBM. Проверьте подключение и повторите обучение.') from error
            finally:
                temporary.unlink(missing_ok=True)
    return path


class LongHistoryTTM(nn.Module):
    def __init__(self, spec, *, pretrained=True):
        super().__init__()
        # Vendored unmodified IBM modules avoid importing training/data toolkits.
        from .vendor.configuration_tinytimemixer import TinyTimeMixerConfig
        from .vendor.modeling_tinytimemixer import TinyTimeMixerModel, TinyTimeMixerDecoder
        self.window_size = spec['context_length']
        self.linear_only = spec['trainable'] == 'linear_head'
        key = spec['checkpoint_key']
        content = (ROOT / 'configs' / (key + '.json')).read_bytes()
        if hashlib.sha256(content).hexdigest() != CHECKPOINTS[key]['sha256']['config.json']:
            raise ValueError('Повреждена конфигурация IBM TTM.')
        config = TinyTimeMixerConfig(**{**json.loads(content), 'num_input_channels': 3})
        self.encoder = TinyTimeMixerModel(config)
        self.decoder = TinyTimeMixerDecoder(config)
        self.head = nn.Linear(config.num_patches * config.decoder_d_model, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        if pretrained:
            from safetensors.torch import load_file
            initial = load_file(str(checkpoint_file(key)))
            for name, module in (('backbone', self.encoder), ('decoder', self.decoder)):
                state = {k.removeprefix(name + '.'): v for k, v in initial.items() if k.startswith(name + '.')}
                module.load_state_dict(state, strict=True)
        if self.linear_only:
            self.encoder.requires_grad_(False)
            self.decoder.requires_grad_(False)
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        if self.linear_only:
            # Frozen features are deterministic, including during linear training.
            self.encoder.eval()
            self.decoder.eval()
        return self

    def encode(self, history):
        if history.ndim != 3 or history.shape[1:] != (self.window_size, 3):
            raise ValueError(f'Ожидается полная история [пакет, {self.window_size}, 3], без дополнения нулями.')
        if not torch.isfinite(history).all() or (history < 0).any():
            raise ValueError('История должна содержать конечные неотрицательные задержки.')
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.linear_only):
            encoded = self.encoder(history, return_dict=True)
            features, _ = self.decoder(hidden_state=encoded.last_hidden_state,
                                       patch_input=encoded.patch_input)
        return torch.cat((features.flatten(-2), encoded.loc.transpose(1, 2), encoded.scale.transpose(1, 2)), dim=-1)

    def forecast_encoded(self, encoded):
        normalized = self.head(encoded[..., :-2]).transpose(1, 2)
        loc, scale = encoded[..., -2:-1].transpose(1, 2), encoded[..., -1:].transpose(1, 2)
        return self.encoder.scaler.inverse(normalized, loc, scale).squeeze(1).clamp_min(0)

    def forward(self, history):
        return self.forecast_encoded(self.encode(history))
