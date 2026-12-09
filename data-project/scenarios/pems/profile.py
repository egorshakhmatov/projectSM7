"""Reduce the original PEMS-BAY speed archive to three typical weekly profiles."""
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
SHA = 'f59f810b3ed12e40514dbe30aeb916996415c442818992e0071baf7b51f84845'
URL = 'https://huggingface.co/datasets/TorchSpatiotemporal/ProcessedDatasets/resolve/main/traffic/pems_bay.zip'


def extract(path):
    import h5py
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError('Unexpected PEMS-BAY archive')
    with zipfile.ZipFile(path) as archive, h5py.File(io.BytesIO(archive.read('pems_bay.h5'))) as h:
        times = h['data/axis1'][:].astype('datetime64[ns]')
        speeds = h['data/block0_values'][:].astype(float)
        ids = h['data/block0_items'][:].astype(str)
    if speeds.shape != (52128, 325) or times[0] != np.datetime64('2017-01-01') or not np.all(np.diff(times) == np.timedelta64(5, 'm')):
        raise ValueError('Unexpected time grid')
    bad = ~np.isfinite(speeds) | (speeds <= 0)
    speeds[bad] = np.nan
    # Relative excess travel time over the same distance. Speed units cancel.
    free = np.nanpercentile(speeds, 85, axis=0)
    excess = np.clip(free / speeds - 1, 0, 2)
    samples = excess.reshape(181, 96, 3, 325)
    count = np.isfinite(samples).sum(axis=2)
    quarter = np.nansum(samples, axis=2) / np.where(count, count, np.nan)
    weekday = (np.arange(181) + 6) % 7
    work = quarter[weekday < 5]
    contrast = np.nanmean(work[:, 24:40], (0, 1)) - np.nanmean(work[:, 60:76], (0, 1))
    evening, mixed, morning = np.array_split(np.argsort(contrast, kind='stable'), 3)
    groups = [morning, evening, mixed]
    weekly = np.stack([np.nanmean(quarter[weekday == i], axis=0) for i in range(7)])
    profiles = np.stack([np.nanmean(weekly[..., group], axis=-1) for group in groups], axis=-1)
    if not np.isfinite(profiles).all():
        raise ValueError('Incomplete PEMS profiles')
    return dict(url=URL, archive_sha256=SHA, invalid_measurements=int(bad.sum()),
                sensors={d: ids[g].tolist() for d, g in zip('ABC', groups)},
                excess_by_weekday_slot_direction=profiles.round(8).tolist())


if __name__ == '__main__':
    data = extract(Path(sys.argv[1]))
    (HERE / 'weekly.json').write_text(json.dumps(data, separators=(',', ':')) + '\n', encoding='utf-8')
    print(data['invalid_measurements'], np.percentile(data['excess_by_weekday_slot_direction'], [0, 50, 95, 100]))
