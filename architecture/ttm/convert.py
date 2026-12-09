"""Developer-only conversion from IBM safetensors. No extra runtime dependencies."""
import hashlib
from pathlib import Path
import sys
import torch
from safetensors.torch import load


def convert(source):
    content = source.read_bytes()
    if hashlib.sha256(content).hexdigest() != '5a017bde4dd785b7d366ac200c46bceea356cbf68f7c2b719f73d5b7370d7168':
        raise ValueError('Unexpected revision, expected IBM 52-16-ft-r2.1')
    state = {}
    for name, tensor in load(content).items():
        name = name.removeprefix('backbone.encoder.')
        if name == 'freq_mod.0.weight':
            state['frequency'] = tensor[5].clone()
            continue
        if name.startswith('head.'):
            tensor = tensor[3:4].clone()
        for old, new in [('freq_mod.1.', 'prefix.0.'), ('freq_mod.3.', 'prefix.2.'),
                         ('mlp_mixer_encoder.mixers.', 'encoder.'), ('decoder.adapter.', 'adapter.'),
                         ('decoder.decoder_block.mixers.', 'decoder.'), ('head.base_forecast_block.', 'head.'),
                         ('patch_mixer.', 'patch.'), ('feature_mixer.', 'feature.'),
                         ('norm.norm.', 'norm.'), ('gating_block.attn_layer.', 'gate.'), ('.mlp.', '.')]:
            name = name.replace(old, new)
        state[name] = tensor
    path = Path(__file__).with_name('initial_full.pt')
    torch.save(dict(sorted(state.items())), path)
    print(hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == '__main__':
    convert(Path(sys.argv[1]))
