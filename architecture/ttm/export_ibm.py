"""Developer-only export. The desktop app needs only PyTorch and the exported files."""
from hashlib import sha256
from pathlib import Path
import sys
import torch

HERE = Path(__file__).resolve().parent
REVISION = '8c9c1d742ec5893d6419e3aa2ab21ed23e28df85'
FILES = {'config.json': '2276979b72771bf1c460356b9211fa24479a0546d5c03ddf52cccdb0f86c2b44',
         'model.safetensors': '5a017bde4dd785b7d366ac200c46bceea356cbf68f7c2b719f73d5b7370d7168'}


class Features(torch.nn.Module):
    def __init__(self, ibm):
        super().__init__()
        self.backbone = ibm.backbone
        self.decoder = ibm.decoder

    def forward(self, history):
        token = history.new_full((history.size(0),), 5, dtype=torch.long)
        out = self.backbone(history, freq_token=token, return_dict=True)
        hidden, _ = self.decoder(hidden_state=out.last_hidden_state, patch_input=out.patch_input)
        return torch.cat((hidden.flatten(-2), out.loc.transpose(1, 2), out.scale.transpose(1, 2)), -1)


@torch.no_grad()
def export(folder):
    # Load just IBM's model package, without importing the optional data toolkit.
    from importlib.metadata import distribution
    sys.path.insert(0, str(distribution('granite-tsfm').locate_file('tsfm_public/models')))
    from tinytimemixer import TinyTimeMixerForPrediction
    for name, digest in FILES.items():
        if sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Wrong IBM revision for {name}')
    torch.set_num_threads(2)
    torch.manual_seed(42)
    model = TinyTimeMixerForPrediction.from_pretrained(str(folder), local_files_only=True,
                                                      num_input_channels=3).eval()
    assert sum(p.numel() for p in model.parameters()) == 70972
    module = torch.jit.freeze(torch.jit.trace(Features(model).eval(), torch.rand(2, 52, 3)))
    head = model.head.base_forecast_block
    weights = {k: v[3:4].clone() for k, v in head.state_dict().items()}
    for n in (1, 7, 128):
        x = torch.rand(n, 52, 3)
        x[0, :, 0] = 1
        expected = model(x, freq_token=torch.full((n,), 5)).prediction_outputs[:, 3]
        f = module(x)
        actual = torch.nn.functional.linear(f[..., :-2], **weights).squeeze(-1) * f[..., -1] + f[..., -2]
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        print(n, (actual - expected).abs().max().item())
    (HERE / 'features.pt').write_bytes(module.save_to_buffer())
    torch.save(weights, HERE / 'initial_head.pt')
    for path in HERE.glob('*.pt'):
        print(path.name, sha256(path.read_bytes()).hexdigest())


if __name__ == '__main__':
    export(Path(sys.argv[1]).resolve())
