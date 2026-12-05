"""Evaluate last-observation constant-velocity and stationary baselines.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
from torch_dataset import GPSWindowDataset


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--split-file', type=Path, default=Path('reference/split_support_32.npz'))
    p.add_argument('--out-dir', type=Path, default=Path('results/baselines'))
    p.add_argument('--batch-size', type=int, default=256)
    args = p.parse_args()
    if args.batch_size < 1:
        p.error('--batch-size must be positive')
    with np.load(args.split_file, allow_pickle=True) as z:
        indices = np.asarray(z['query_indices'], dtype=np.int64)
        ids = np.asarray(z['query_animal_ids']).astype(str)
    ds = GPSWindowDataset('val')
    if len(indices) != len(ids) or len(indices) != 18728 or len(set(ids)) != 19:
        raise ValueError('Expected exactly 18,728 queries across 19 gulls')
    if len(np.unique(indices)) != len(indices) or indices.min() < 0 or indices.max() >= len(ds):
        raise ValueError('Invalid query indices')
    loader = DataLoader(Subset(ds, indices.tolist()), batch_size=args.batch_size, shuffle=False, num_workers=0)
    totals = {'stationary': {}, 'constant_velocity': {}}
    offset = 0
    for x, t, y in loader:
        x, t, y = x.numpy().astype(np.float64), t.numpy().astype(np.float64), y.numpy().astype(np.float64)
        n = len(x)
        dt = -x[:, -2, 2]
        if np.any(dt <= 0):
            raise ValueError('Nonpositive elapsed time between last two observations')
        velocity = -x[:, -2, :2] / dt[:, None]
        predictions = {
            'stationary': np.zeros_like(y),
            'constant_velocity': velocity[:, None, :] * t[:, :, None],
        }
        for name, pred in predictions.items():
            error = np.linalg.norm(pred - y, axis=-1)
            for animal, err in zip(ids[offset:offset+n], error):
                rec = totals[name].setdefault(animal, [0., 0., 0])
                rec[0] += float(err.mean())
                rec[1] += float(err[-1])
                rec[2] += 1
        offset += n
    if offset != len(indices):
        raise ValueError('Query count mismatch')
    args.out_dir.mkdir(parents=True, exist_ok=True)
    results = {'n_queries': len(indices), 'n_gulls': len(set(ids)), 'split_file': str(args.split_file), 'methods': {}}
    rows = []
    for name, gulls in totals.items():
        per = {a: {'ade_m': v[0]/v[2], 'fde_m': v[1]/v[2], 'windows': v[2]} for a, v in gulls.items()}
        ade = float(np.mean([r['ade_m'] for r in per.values()]))
        fde = float(np.mean([r['fde_m'] for r in per.values()]))
        results['methods'][name] = {'macro_ade_m': ade, 'macro_fde_m': fde}
        rows.extend({'method': name, 'animal_id': a, **r} for a, r in sorted(per.items()))
        print(f'{name}: macro ADE={ade:.2f} m, FDE={fde:.2f} m', flush=True)
    pd.DataFrame(rows).to_csv(args.out_dir / 'per_gull.csv', index=False)
    (args.out_dir / 'summary.json').write_text(json.dumps(results, indent=2))
    print(f'Saved to: {args.out_dir}', flush=True)


if __name__ == '__main__':
    main()
