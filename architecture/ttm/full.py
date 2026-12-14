"""Trainable PyTorch implementation of IBM TTM 52-16-ft-r2.1, adapted for a direct 30-day forecast.

Adapted from granite-tsfm 0.3.2 (Copyright contributors to TSFM, Apache-2.0).
Only the path used by this checkpoint is implemented. See LICENSE and README.md.
"""
import hashlib
import io
from pathlib import Path

import torch
from torch import nn


class Mixer(nn.Module):
    def __init__(self, width, size, axis, dropout):
        super().__init__()
        self.axis = axis
        self.norm = nn.LayerNorm(width)
        self.gate = nn.Linear(size, size)
        self.fc1 = nn.Linear(size, 3 * size)
        self.fc2 = nn.Linear(3 * size, size)
        self.drop = nn.Dropout(dropout)

    def gated(self, x):
        return x * self.gate(x).softmax(-1)

    def forward(self, x):
        h = self.norm(x).transpose(self.axis, -1)
        if self.axis == 1:
            h = self.gated(h)
        h = self.drop(self.fc2(self.drop(nn.functional.gelu(self.fc1(h)))))
        if self.axis != 1:
            h = self.gated(h)
        return x + h.transpose(self.axis, -1)


class Layer(nn.Module):
    def __init__(self, width, mixing, dropout):
        super().__init__()
        self.channel = Mixer(width, 3, 1, dropout) if mixing else nn.Identity()
        self.patch = Mixer(width, 14, 2, dropout)
        self.feature = Mixer(width, width, 3, dropout)

    def forward(self, x):
        return self.feature(self.patch(self.channel(x)))


class FullTTM(nn.Module):
    def __init__(self, spec):
        super().__init__()
        dropout = spec['dropout']
        self.patcher = nn.Linear(4, 20)
        # The only frequency used in SM7 is 15 minutes (IBM token 5).
        self.frequency = nn.Parameter(torch.empty(4))
        self.prefix = nn.Sequential(nn.Linear(4, 12), nn.GELU(), nn.Linear(12, 20))
        self.encoder = nn.Sequential(*(Layer(20, False, dropout) for _ in range(12)))
        self.adapter = nn.Linear(20, 16)
        self.decoder = nn.Sequential(*(Layer(16, spec['channel_mixing'], dropout) for _ in range(4)))
        self.head = nn.Linear(224, 1)
        content = Path(__file__).with_name('initial_full.pt').read_bytes()
        if hashlib.sha256(content).hexdigest() != spec['initial_sha256']:
            raise ValueError('Повреждены начальные веса IBM TTM.')
        initial = torch.load(io.BytesIO(content), map_location='cpu', weights_only=True)
        # IBM supplies no cross-channel parameters. Start those residuals at zero.
        for key, value in self.state_dict().items():
            if '.channel.' in key:
                initial[key] = torch.zeros_like(value) if '.fc2.' in key else value
        # The IBM head row was pretrained for +60 min. Discard it for +30 days,
        # starting the new regression head at a local-mean forecast.
        initial['head.weight'] = torch.zeros_like(self.head.weight)
        initial['head.bias'] = torch.zeros_like(self.head.bias)
        self.load_state_dict(initial, strict=True)

    def forward(self, history):
        if history.ndim != 3 or history.shape[1:] != (52, 3):
            raise ValueError('Ожидается вход [размер пакета, 52, 3].')
        x = history.transpose(1, 2).contiguous()
        center = x.mean(-1, keepdim=True)
        scale = ((x - center).square().mean(-1, keepdim=True) + 1e-5).sqrt()
        patches = self.patcher(((x - center) / scale).reshape(-1, 3, 13, 4))
        prefix = self.prefix(self.frequency).expand(x.shape[0], 3, 1, 20)
        hidden = self.encoder(torch.cat((prefix, patches), dim=2))
        features = self.decoder(self.adapter(hidden)).flatten(-2)
        return (self.head(features) * scale + center).squeeze(-1).clamp_min(0)
