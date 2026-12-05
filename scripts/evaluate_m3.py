"""Evaluate four-parameter individual affine adaptation of a frozen population model."""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from model_arch import PopulationGRU
from torch_dataset import GPSWindowDataset
from train_m0_losses import normalize, device, compute_loss


def score(model, loader, dev, spatial, temporal, scale=None, offset=None):
    model.eval()
    total_ade = total_fde = 0.0
    count = 0
    with torch.no_grad():
        for x, t, y in loader:
            x, t, y = normalize(x, t, y, spatial, temporal)
            pred = model(x.to(dev), t.to(dev))
            if scale is not None:
                pred = pred * scale.view(1, 1, 2) + offset.view(1, 1, 2)
            errors = torch.linalg.vector_norm(pred - y.to(dev), dim=-1) * spatial
            total_ade += errors.mean(dim=1).sum().item()
            total_fde += errors[:, -1].sum().item()
            count += len(x)
    if not count:
        raise ValueError('Empty query set')
    return total_ade / count, total_fde / count


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--checkpoint', type=Path, required=True)
    ap.add_argument('--split-file', type=Path, default=Path('reference/split_support_32.npz'))
    ap.add_argument('--seed', type=int, default=123)
    ap.add_argument('--out-dir', type=Path, default=Path('reproduced/m3'))
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--steps', type=int, default=100)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--epsilon', type=float, default=0.01)
    ap.add_argument('--eval-batch-size', type=int, default=256)
    args = ap.parse_args()
    if args.lr <= 0 or args.steps < 0 or args.batch_size <= 0 or args.epsilon <= 0:
        ap.error('Invalid hyperparameters')
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise FileExistsError(f'Output directory is nonempty: {args.out_dir}')
    if not args.checkpoint.exists() or not args.split_file.exists():
        raise FileNotFoundError('Missing checkpoint or split NPZ')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    with np.load(args.split_file, allow_pickle=True) as z:
        animals = [str(a) for a in z['support_animal_ids']]
        support = {a: np.asarray(ix, dtype=np.int64) for a, ix in zip(animals, z['support_indices'])}
        query_indices = np.asarray(z['query_indices'], dtype=np.int64)
        query_animals = [str(a) for a in z['query_animal_ids']]
    if len(animals) != 19 or len(query_indices) != 18728 or sum(map(len, support.values())) != 608:
        raise ValueError('Not the expected fixed support/query split')
    if set(query_animals) != set(animals):
        raise ValueError('Support/query animal IDs differ')
    query = {a: [] for a in animals}
    for ix, a in zip(query_indices, query_animals):
        query[a].append(int(ix))
    ds = GPSWindowDataset('val')
    if len(ds) != 1092702:
        raise ValueError(f'Validation indexing changed: {len(ds)}')
    scales = json.loads((ROOT / 'data/processed/scaling.json').read_text())
    s, ts = float(scales['spatial_scale']), float(scales['temporal_scale'])
    if abs(s - 14528.2958984375) > 0.01 or abs(ts - 6.355278015136719) > 1e-5:
        raise ValueError('Fixed scaling differs from verified values')
    dev = device()
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    base = PopulationGRU(hidden_size=int(ckpt.get('hidden_size', 128)),
                         num_layers=int(ckpt.get('num_layers', 2))).to(dev)
    base.load_state_dict(ckpt['model_state_dict'])
    base.eval()
    for p in base.parameters():
        p.requires_grad_(False)
    print(f'M0: {args.checkpoint}, epoch={ckpt.get("epoch")}; device={dev}', flush=True)

    records = []
    for i, animal in enumerate(sorted(animals)):
        if len(support[animal]) != 32 or len(set(support[animal])) != 32:
            raise ValueError(f'{animal}: expected 32 unique support windows')
        if set(support[animal]) & set(query[animal]):
            raise ValueError(f'{animal}: support/query index overlap')
        loader = DataLoader(Subset(ds, query[animal]), batch_size=args.eval_batch_size,
                            shuffle=False, num_workers=0)
        baseline_ade, baseline_fde = score(base, loader, dev, s, ts)
        samples = [ds[int(j)] for j in support[animal]]
        x, t, y = [torch.stack([item[k] for item in samples]) for k in range(3)]
        x, t, y = normalize(x, t, y, s, ts)
        x, t, y = x.to(dev), t.to(dev), y.to(dev)
        with torch.no_grad():
            frozen_predictions = base(x, t).detach()
        # Identity calibration: per-axis scale=1, offset=0, four trainable scalars.
        scale = torch.nn.Parameter(torch.ones(2, device=dev))
        offset = torch.nn.Parameter(torch.zeros(2, device=dev))
        opt = torch.optim.Adam([scale, offset], lr=args.lr, weight_decay=0.0)
        rng = np.random.default_rng(args.seed + 10000 + i)
        for _ in range(args.steps):
            take = torch.as_tensor(rng.choice(32, size=args.batch_size, replace=True),
                                   device=dev, dtype=torch.long)
            pred = frozen_predictions[take] * scale.view(1, 1, 2) + offset.view(1, 1, 2)
            loss = compute_loss(pred, y[take], 'charbonnier', 0.05, args.epsilon,
                                0.25, 0.5, s)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        ade, fde = score(base, loader, dev, s, ts, scale.detach(), offset.detach())
        row = dict(animal_id=animal, support_windows=32, query_windows=len(query[animal]),
                   m0_ade_m=baseline_ade, m0_fde_m=baseline_fde,
                   m3_ade_m=ade, m3_fde_m=fde,
                   ade_gain_m=baseline_ade - ade, fde_gain_m=baseline_fde - fde,
                   scale_east=float(scale[0].item()), scale_north=float(scale[1].item()),
                   offset_east=float(offset[0].item()), offset_north=float(offset[1].item()))
        records.append(row)
        print(f'{animal}: M0 {baseline_ade:.2f} -> M3 {ade:.2f} m; gain {baseline_ade-ade:+.2f} m', flush=True)

    frame = pd.DataFrame(records)
    m0_ade = float(frame.m0_ade_m.mean())
    m0_fde = float(frame.m0_fde_m.mean())
    if not (abs(m0_ade - 1680.54997315303) < 0.1 and abs(m0_fde - 2805.39) < 0.1):
        raise ValueError(f'M0 baseline mismatch: ADE {m0_ade:.4f}, FDE {m0_fde:.4f}; refusing to report M3')
    summary = dict(seed=args.seed, checkpoint=str(args.checkpoint), checkpoint_epoch=ckpt.get('epoch'),
                   n_gulls=19, n_queries=18728, n_support=608,
                   lr=args.lr, steps=args.steps, batch_size=args.batch_size,
                   loss='charbonnier', epsilon=args.epsilon,
                   m0_macro_ade_m=m0_ade, m0_macro_fde_m=m0_fde,
                   m3_macro_ade_m=float(frame.m3_ade_m.mean()),
                   m3_macro_fde_m=float(frame.m3_fde_m.mean()))
    summary['ade_gain_m'] = summary['m0_macro_ade_m'] - summary['m3_macro_ade_m']
    summary['fde_gain_m'] = summary['m0_macro_fde_m'] - summary['m3_macro_fde_m']
    args.out_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out_dir / 'per_gull.csv', index=False)
    (args.out_dir / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('Summary:', json.dumps(summary, indent=2), flush=True)
    print('Saved to:', args.out_dir, flush=True)


if __name__ == '__main__':
    main()
