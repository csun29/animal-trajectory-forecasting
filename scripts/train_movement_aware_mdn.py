"""Train the movement-aware mixture density model."""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
from torch_dataset import GPSWindowDataset
from train_m0_losses import normalize, device as select_device
from geographic_inputs import endpoints, WithGeo
from movement_aware_mdn import (MovementAwareMDN, marginal_position_nll,
                             movement_labels, state_codes, supervised_joint_nll)


def evaluate(model, loader, ids, spatial, temporal, geo_mean, geo_std, dev, threshold):
    model.eval()
    gulls = {}
    nll_sum = brier_near = brier_moving = 0.0
    predicted_near = predicted_moving = observed_near = observed_moving = 0.0
    offset = 0
    with torch.no_grad():
        for x, t, y, geo in loader:
            batch_ids = ids[offset:offset + len(x)]
            offset += len(x)
            x, t, y = normalize(x, t, y, spatial, temporal)
            x, t, y = x.to(dev), t.to(dev), y.to(dev)
            geo = (geo.to(dev) - geo_mean) / geo_std
            out = model(x, t, geo)
            b = len(x)
            nll_sum += float(marginal_position_nll(out, y)) * b
            state_probs = out['state_logits'].softmax(-1)
            moving_probability = state_probs @ state_codes(dev).to(state_probs.dtype)
            moving_mean = (out['moving_logits'].softmax(-1)[..., None] * out['moving_means']).sum(dim=2)
            pred = (moving_probability[..., None] * moving_mean).cumsum(dim=1)
            errors = torch.linalg.vector_norm((pred - y) * spatial, dim=-1)
            labels = movement_labels(y, spatial, threshold)
            near = (labels.sum(-1) == 0).float()
            moving = (labels.sum(-1) == 6).float()
            pn, pm = state_probs[:, 0], state_probs[:, 63]
            brier_near += float(((pn - near)**2).sum())
            brier_moving += float(((pm - moving)**2).sum())
            predicted_near += float(pn.sum()); predicted_moving += float(pm.sum())
            observed_near += float(near.sum()); observed_moving += float(moving.sum())
            for aid, ade, fde in zip(batch_ids, errors.mean(-1).cpu().tolist(), errors[:, -1].cpu().tolist()):
                rec = gulls.setdefault(aid, [0.0, 0.0, 0])
                rec[0] += ade; rec[1] += fde; rec[2] += 1
    if offset != len(ids):
        raise RuntimeError('Validation IDs are not aligned with batches')
    per = {aid: {'ade_m': v[0] / v[2], 'fde_m': v[1] / v[2], 'windows': v[2]}
           for aid, v in gulls.items()}
    total = offset
    return {
        'macro_ade_m': float(np.mean([v['ade_m'] for v in per.values()])),
        'macro_fde_m': float(np.mean([v['fde_m'] for v in per.values()])),
        'micro_marginal_nll': nll_sum / total,
        'all_near_brier': brier_near / total,
        'all_moving_brier': brier_moving / total,
        'predicted_all_near_probability': predicted_near / total,
        'predicted_all_moving_probability': predicted_moving / total,
        'observed_all_near_frequency': observed_near / total,
        'observed_all_moving_frequency': observed_moving / total,
        'gulls': len(per), 'windows': total,
    }, per


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--indices', type=Path, default=Path('data/selected/random_500000.npy'))
    p.add_argument('--split-file', type=Path, default=Path('reference/split_support_32.npz'))
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--epochs', type=int, default=25)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--eval-batch-size', type=int, default=256)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--weight-decay', type=float, default=0.0)
    p.add_argument('--state-weight', type=float, default=1.0)
    p.add_argument('--threshold-m', type=float, default=100.0)
    p.add_argument('--seed', type=int, default=123)
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    if a.epochs < 1 or a.batch_size < 1 or a.eval_batch_size < 1 or a.lr <= 0 or a.threshold_m <= 0 or a.state_weight < 0:
        p.error('Invalid hyperparameters')
    if a.out_dir.exists() and any(a.out_dir.iterdir()) and not a.dry_run:
        p.error('Output directory is not empty; use a new directory')
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(a.seed)
    train = GPSWindowDataset('train')
    val = GPSWindowDataset('val')
    train_idx = np.load(a.indices).astype(np.int64)
    with np.load(a.split_file, allow_pickle=True) as z:
        val_idx = np.asarray(z['query_indices'], dtype=np.int64)
        val_ids = np.asarray(z['query_animal_ids']).astype(str).tolist()
    if len(train_idx) != 500000 or len(np.unique(train_idx)) != 500000 or train_idx.min() < 0 or train_idx.max() >= len(train):
        raise ValueError('Expected 500,000 unique fixed training indices')
    if len(val_idx) != 18728 or len(np.unique(val_idx)) != 18728 or len(val_ids) != 18728 or len(set(val_ids)) != 19 or val_idx.min() < 0 or val_idx.max() >= len(val):
        raise ValueError('Expected 18,728 unique validation queries across 19 gulls')
    raw_geo = endpoints(train, train_idx)
    geo_mean_np = raw_geo.mean(axis=0, dtype=np.float64).astype(np.float32)
    geo_std_np = np.maximum(raw_geo.std(axis=0, dtype=np.float64).astype(np.float32), 1e-5)
    train_geo = (raw_geo - geo_mean_np) / geo_std_np
    val_geo = (endpoints(val, val_idx) - geo_mean_np) / geo_std_np
    scales = json.loads((ROOT / 'data/processed/scaling.json').read_text())
    spatial = float(scales['spatial_scale']); temporal = float(scales['temporal_scale'])
    dev = select_device()
    geo_mean = torch.tensor(geo_mean_np, device=dev)
    geo_std = torch.tensor(geo_std_np, device=dev)
    train_loader = DataLoader(WithGeo(train, train_idx, train_geo), batch_size=a.batch_size, shuffle=True,
                              generator=torch.Generator().manual_seed(a.seed), num_workers=0)
    val_loader = DataLoader(WithGeo(val, val_idx, val_geo), batch_size=a.eval_batch_size,
                            shuffle=False, num_workers=0)
    # WithGeo provides *already normalized* geography, so don't normalize it twice.
    geo_mean = torch.zeros_like(geo_mean)
    geo_std = torch.ones_like(geo_std)
    model = MovementAwareMDN().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    config.update(train_windows=len(train_idx), validation_windows=len(val_idx),
                  spatial_scale=spatial, temporal_scale=temporal,
                  geo_mean=geo_mean_np.tolist(), geo_std=geo_std_np.tolist(), device=str(dev))
    print(json.dumps(config, indent=2), flush=True)
    x, t, y, geo = next(iter(train_loader))
    x, t, y = normalize(x, t, y, spatial, temporal)
    out = model(x.to(dev), t.to(dev), geo.to(dev))
    loss = supervised_joint_nll(out, y.to(dev), spatial, a.threshold_m, a.state_weight)
    marginal = marginal_position_nll(out, y.to(dev))
    if not torch.isfinite(loss) or not torch.isfinite(marginal):
        raise RuntimeError('Nonfinite initial loss')
    loss.backward()
    if not all(v.grad is None or torch.isfinite(v.grad).all() for v in model.parameters()):
        raise RuntimeError('Nonfinite initial gradients')
    print(f'Dry-run PASS: supervised NLL={loss.item():.4f}, marginal NLL={marginal.item():.4f}', flush=True)
    if a.dry_run:
        return
    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / 'config.json').write_text(json.dumps(config, indent=2))
    history = []
    best = float('inf')
    for epoch in range(1, a.epochs + 1):
        model.train(); running = 0.0; count = 0
        for x, t, y, geo in train_loader:
            x, t, y = normalize(x, t, y, spatial, temporal)
            x, t, y, geo = x.to(dev), t.to(dev), y.to(dev), geo.to(dev)
            opt.zero_grad(set_to_none=True)
            out = model(x, t, geo)
            loss = supervised_joint_nll(out, y, spatial, a.threshold_m, a.state_weight)
            if not torch.isfinite(loss):
                raise RuntimeError(f'Nonfinite loss at epoch {epoch}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            running += float(loss.detach()) * len(x)
            count += len(x)
        metrics, per = evaluate(model, val_loader, val_ids, spatial, temporal, geo_mean, geo_std, dev, a.threshold_m)
        rec = {'epoch': epoch, 'train_joint_nll': running / count, **metrics}
        history.append(rec)
        print(f"Epoch {epoch}/{a.epochs}: train joint NLL={rec['train_joint_nll']:.4f}, "
              f"val marginal NLL={metrics['micro_marginal_nll']:.4f}, "
              f"ADE={metrics['macro_ade_m']:.3f} m, FDE={metrics['macro_fde_m']:.3f} m", flush=True)
        pd.DataFrame(history).to_csv(a.out_dir / 'history.csv', index=False)
        state = {'model': model.state_dict(), 'epoch': epoch, 'seed': a.seed,
                 'spatial_scale_m': spatial, 'temporal_scale_hours': temporal,
                 'geo_mean_deg': geo_mean_np.tolist(), 'geo_std_deg': geo_std_np.tolist(),
                 'config': config, 'validation': metrics, 'per_animal': per}
        if metrics['micro_marginal_nll'] < best:
            best = metrics['micro_marginal_nll']
            torch.save(state, a.out_dir / 'best.pt')
            pd.DataFrame([{'animal_id': k, **v} for k, v in per.items()]).to_csv(a.out_dir / 'best_per_gull.csv', index=False)
        torch.save(state, a.out_dir / 'latest.pt')
    print(f'Best validation marginal NLL={best:.4f}; output={a.out_dir}', flush=True)


if __name__ == '__main__':
    main()
