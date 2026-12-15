"""Memory-efficient real history windows for different model context lengths."""
import numpy as np
import torch
from torch.utils.data import Dataset


class HistoryWindows:
    def __init__(self, values, origins, window):
        self.values = np.asarray(values, dtype=np.float32)
        self.origins = np.asarray(origins, dtype=np.int64)
        self.window = window
        self.shape = (len(self.origins), window, 3)
        if len(self.origins) and self.origins.min() < window - 1:
            raise ValueError('Недостаточно реальной истории для окна.')

    def __len__(self):
        return len(self.origins)

    def __getitem__(self, index):
        if isinstance(index, (int, np.integer)):
            origin = int(self.origins[index])
            return self.values[origin-self.window+1:origin+1]
        origins = self.origins[index]
        return np.stack([self.values[i-self.window+1:i+1] for i in origins])


class WindowDataset(Dataset):
    def __init__(self, history, target, calendar=None):
        self.history = history
        self.target = torch.as_tensor(np.asarray(target, dtype=np.float32))
        self.calendar = calendar

    def __len__(self):
        return len(self.target)

    def __getitem__(self, index):
        sample = (torch.as_tensor(np.asarray(self.history[index], dtype=np.float32)), self.target[index])
        return sample + (self.calendar[index],) if self.calendar is not None else sample


def cache_linear_features(model, dataset, path, batch_size, report, cancel=None):
    """Encode frozen IBM layers once per run, in bounded memory, without targets."""
    from torch.utils.data import DataLoader
    device = next(model.parameters()).device
    path.parent.mkdir(parents=True, exist_ok=True)
    width = model.backbone.head.in_features + 2
    cache = np.lib.format.open_memmap(path, mode='w+', dtype=np.float32,
                                    shape=(len(dataset), 3, width))
    report(f'Linear: вычисляю фиксированные признаки для {len(dataset)} окон. Это выполняется один раз перед эпохами.')
    start = 0
    with torch.inference_mode():
        for history, *_ in DataLoader(dataset, batch_size=batch_size, shuffle=False):
            if cancel is not None and cancel.is_set():
                raise ValueError('Обучение отменено. Предыдущие веса сохранены.')
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
                encoded = model.backbone.encode(history.to(device)).float().cpu().numpy()
            cache[start:start+len(history)] = encoded
            start += len(history)
            if start % (batch_size * 100) == 0:
                report(f'Linear: признаки {start}/{len(dataset)} окон.')
    cache.flush()
    result = WindowDataset(cache, dataset.target.numpy(), dataset.calendar)
    result.encoded = True
    return result
