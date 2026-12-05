"""Evaluate individual fine-tuning on early support windows and later queries."""
import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from model_arch import PopulationGRU
from torch_dataset import GPSWindowDataset
from train_m0_losses import normalize, device, compute_loss

ROOT = Path(__file__).resolve().parent.parent


def metrics(model, loader, dev, s, ts):
    model.eval()
    ade_sum = fde_sum = 0.0
    count = 0
    with torch.no_grad():
        for x, t, y in loader:
            x, t, y = normalize(x, t, y, s, ts)
            pred = model(x.to(dev), t.to(dev))
            err = torch.linalg.vector_norm(pred - y.to(dev), dim=-1) * s
            ade_sum += err.mean(dim=1).sum().item()
            fde_sum += err[:, -1].sum().item()
            count += len(x)
    if count == 0:
        raise ValueError("Empty query set")
    return ade_sum / count, fde_sum / count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', type=Path,
                    default=Path('results/m0/best.pt'))
    ap.add_argument('--split-file', type=Path,
                    default=Path('reference/split_support_32.npz'))
    ap.add_argument('--out-dir', type=Path, default=Path('reproduced/m1'))
    ap.add_argument('--lrs', type=float, nargs='+', default=[1e-5, 1e-4, 1e-3])
    ap.add_argument('--steps', type=int, nargs='+', default=[1, 5, 20])
    ap.add_argument('--seed', type=int, default=123,
                    help='Controls adaptation mini-batch ordering, not the M0 checkpoint seed')
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--weight-decay', type=float, default=1e-5)
    ap.add_argument('--epsilon', type=float, default=0.01)
    ap.add_argument('--eval-batch-size', type=int, default=256)
    args = ap.parse_args()

    if any(v <= 0 for v in args.lrs) or any(v < 0 for v in args.steps):
        ap.error('Learning rates must be positive and steps nonnegative')
    if args.batch_size <= 0 or args.eval_batch_size <= 0 or args.epsilon <= 0:
        ap.error('Batch sizes and epsilon must be positive')
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise FileExistsError(f'Refusing to overwrite results in {args.out_dir}')
    args.out_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    with np.load(args.split_file, allow_pickle=True) as z:
        animal_ids = [str(a) for a in z['support_animal_ids']]
        support = {a: np.asarray(idx, dtype=np.int64)
                   for a, idx in zip(animal_ids, z['support_indices'])}
        query_idx = np.asarray(z['query_indices'], dtype=np.int64)
        query_ids = [str(a) for a in z['query_animal_ids']]
    query = {a: [] for a in animal_ids}
    for idx, a in zip(query_idx, query_ids):
        query.setdefault(a, []).append(int(idx))
    if len(query_idx) != len(query_ids) or len(set(query) - set(support)):
        raise ValueError('Invalid query mapping in split file')

    ds = GPSWindowDataset('val')
    scales = json.loads((ROOT / 'data/processed/scaling.json').read_text())
    s, ts = float(scales['spatial_scale']), float(scales['temporal_scale'])
    dev = device()
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    base = PopulationGRU(hidden_size=int(ckpt.get('hidden_size', 128)),
                         num_layers=int(ckpt.get('num_layers', 2))).to(dev)
    base.load_state_dict(ckpt['model_state_dict'])
    base.eval()
    print(f'M0: {args.checkpoint}, epoch={ckpt.get("epoch")}; device={dev}', flush=True)

    # Build fixed query loaders and cache the 32 support windows per gull.
    gulls = sorted(a for a in query if query[a])
    loaders = {}
    support_batches = {}
    for a in gulls:
        if len(support.get(a, [])) != 32:
            raise ValueError(f'{a}: expected 32 support windows; got {len(support.get(a, []))}')
        if len(set(support[a]).intersection(query[a])):
            raise ValueError(f'{a}: support/query overlap')
        loaders[a] = DataLoader(Subset(ds, query[a]), batch_size=args.eval_batch_size,
                                shuffle=False, num_workers=0)
        samples = [ds[int(i)] for i in support[a]]
        x, t, y = [torch.stack([item[j] for item in samples]) for j in range(3)]
        x, t, y = normalize(x, t, y, s, ts)
        support_batches[a] = (x.to(dev), t.to(dev), y.to(dev))

    baseline = {}
    for a in gulls:
        baseline[a] = metrics(base, loaders[a], dev, s, ts)
    base_ade = float(np.mean([baseline[a][0] for a in gulls]))
    base_fde = float(np.mean([baseline[a][1] for a in gulls]))
    print(f'Baseline: {len(gulls)} gulls, {sum(map(len, query.values()))} windows; '
          f'macro ADE={base_ade:.2f} m, FDE={base_fde:.2f} m', flush=True)

    rows, summary = [], []
    for lr in args.lrs:
        for steps in args.steps:
            vals = []
            for i, a in enumerate(gulls):
                # Reset all weights for each gull and each hyperparameter setting.
                model = copy.deepcopy(base)
                model.train()
                opt = torch.optim.Adam(model.parameters(), lr=lr,
                                       weight_decay=args.weight_decay)
                x, t, y = support_batches[a]
                # Deterministic same mini-batch sequence across learning rates.
                rng = np.random.default_rng(args.seed + 10000 + i)
                for _ in range(steps):
                    take = rng.choice(len(x), size=args.batch_size, replace=True)
                    opt.zero_grad(set_to_none=True)
                    idx = torch.as_tensor(take, dtype=torch.long, device=dev)
                    pred = model(x[idx], t[idx])
                    loss = compute_loss(pred, y[idx], 'charbonnier',
                                        0.05, args.epsilon, 0.25, 0.5, s)
                    loss.backward()
                    opt.step()
                ade, fde = metrics(model, loaders[a], dev, s, ts)
                vals.append((ade, fde))
                rows.append(dict(animal_id=a, lr=lr, steps=steps,
                                 support_windows=len(support[a]),
                                 query_windows=len(query[a]),
                                 m0_ade_m=baseline[a][0], m0_fde_m=baseline[a][1],
                                 m1_ade_m=ade, m1_fde_m=fde,
                                 ade_gain_m=baseline[a][0]-ade,
                                 fde_gain_m=baseline[a][1]-fde))
                del model, opt
            m1_ade = float(np.mean([v[0] for v in vals]))
            m1_fde = float(np.mean([v[1] for v in vals]))
            summary.append(dict(lr=lr, steps=steps, m0_macro_ade_m=base_ade,
                                m0_macro_fde_m=base_fde, m1_macro_ade_m=m1_ade,
                                m1_macro_fde_m=m1_fde, ade_gain_m=base_ade-m1_ade,
                                fde_gain_m=base_fde-m1_fde, n_gulls=len(gulls)))
            print(f'lr={lr:.0e}, steps={steps:2d}: M1 ADE={m1_ade:.2f} m, '
                  f'FDE={m1_fde:.2f} m, ADE gain={base_ade-m1_ade:+.2f} m', flush=True)
            pd.DataFrame(rows).to_csv(args.out_dir / 'per_gull.csv', index=False)
            pd.DataFrame(summary).to_csv(args.out_dir / 'summary.csv', index=False)

    best = min(summary, key=lambda r: r['m1_macro_ade_m'])
    (args.out_dir / 'config.json').write_text(json.dumps({
        'checkpoint': str(args.checkpoint), 'checkpoint_epoch': ckpt.get('epoch'),
        'split_file': str(args.split_file), 'seed': args.seed,
        'batch_size': args.batch_size, 'weight_decay': args.weight_decay,
        'epsilon': args.epsilon, 'lrs': args.lrs, 'steps': args.steps,
        'best_by_macro_ade': best
    }, indent=2))
    print('\nBest setting:', json.dumps(best, indent=2), flush=True)
    print('Saved to:', args.out_dir, flush=True)


if __name__ == '__main__':
    main()
