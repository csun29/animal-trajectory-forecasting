"""Geographic input utilities for trajectory models."""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


ROOT = Path(__file__).resolve().parent.parent


def endpoints(ds, indices):
    """Absolute lat/lon at last *observed* time, never at target times."""
    ix = np.asarray(indices, dtype=np.int64)
    if ix.ndim != 1 or (len(ix) and (ix.min() < 0 or ix.max() >= len(ds))):
        raise ValueError('Invalid dataset indices')
    bounds = np.r_[0, ds.cumulative_counts]
    segids = np.searchsorted(bounds[1:], ix, side='right')
    out = np.empty((len(ix), 2), dtype=np.float32)
    for sid in np.unique(segids):
        mask = segids == sid
        starts = ix[mask] - bounds[sid]
        frame = ds.segments[int(sid)]
        out[mask] = frame[['lat', 'lon']].iloc[starts + 23].to_numpy(dtype=np.float32)
    return out


class WithGeo(Dataset):
    def __init__(self, base, indices, geo):
        self.base = base
        self.indices = np.asarray(indices, dtype=np.int64)
        self.geo = np.asarray(geo, dtype=np.float32)
        assert len(self.indices) == len(self.geo)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, j):
        x, t, y = self.base[int(self.indices[j])]
        return x, t, y, torch.from_numpy(self.geo[j])
