"""Train a profile-conditioned residual adapter with a frozen population model."""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from model_arch import PopulationGRU
from torch_dataset import GPSWindowDataset
from train_m0_losses import device, normalize, compute_loss

ROOT = Path(__file__).resolve().parent.parent
FEATURE_NAMES = ['mean_log_speed', 'std_log_speed', 'median_log_speed',
                 'p90_log_speed', 'stationary_fraction', 'mean_turn_cos',
                 'std_turn_cos', 'mean_abs_turn', 'net_over_path',
                 'mean_log_step', 'std_log_step', 'mean_log_dt']


def window_features(x):
    """Features use ONLY the 24 observed positions/times, never future targets."""
    x = np.asarray(x, dtype=np.float64)
    dp = np.diff(x[:, :2], axis=0)
    dt = np.abs(np.diff(x[:, 2]))
    good = dt > 1e-7
    dist = np.linalg.norm(dp, axis=1)
    speed = dist[good] / dt[good] if good.any() else np.array([0.])
    ls = np.log1p(np.maximum(speed, 0))
    valid = dist > 1e-6
    cosines, turns = [], []
    for j in range(len(dp)-1):
        if valid[j] and valid[j+1]:
            c = float(np.clip(np.dot(dp[j], dp[j+1]) / (dist[j]*dist[j+1]), -1, 1))
            cosines.append(c)
            turns.append(np.arccos(c))
    cosines = np.asarray(cosines or [1.])
    turns = np.asarray(turns or [0.])
    path = dist.sum()
    net = np.linalg.norm(x[-1, :2] - x[0, :2])
    return np.asarray([ls.mean(), ls.std(), np.median(ls), np.quantile(ls, .9),
                       np.mean(speed < 50), cosines.mean(), cosines.std(),
                       turns.mean(), net / max(path, 1e-6),
                       np.log1p(dist).mean(), np.log1p(dist).std(),
                       np.log1p(dt[good]).mean() if good.any() else 0.], dtype=np.float32)


def profile_from_indices(ds, indices):
    if len(indices) == 0:
        raise ValueError('Empty profile support')
    return np.stack([window_features(ds[int(i)][0].numpy()) for i in indices]).mean(axis=0)


def chronological_index(ds):
    """Return window start animal IDs and chronological eligibility masks.

    The split cutoff is the timestamp of the 20%-quantile observation,
    matching audit_personalization_split.py.
    Support targets end by cutoff; query window starts strictly after cutoff.
    """
    info = []
    for seg in ds.segments:
        aid = str(seg['animal_id'].iloc[0])
        times = pd.to_datetime(seg['timestamp']).to_numpy(dtype='datetime64[ns]')
        info.append((aid, times))
    times_by_animal = {}
    for aid, times in info:
        times_by_animal.setdefault(aid, []).append(times)
    cutoffs = {}
    for aid, chunks in times_by_animal.items():
        all_times = np.sort(np.concatenate(chunks))
        cutoffs[aid] = all_times[int(len(all_times)*.20)]
    n = len(ds)
    animal = np.empty(n, dtype=object)
    early = np.zeros(n, dtype=bool)
    later = np.zeros(n, dtype=bool)
    offset = 0
    for (aid, times), count in zip(info, ds.window_counts):
        count = int(count)
        cutoff = cutoffs[aid]
        animal[offset:offset+count] = aid
        # A support window includes 24 inputs + 6 targets, all before cutoff.
        early[offset:offset+count] = times[29:29+count] < cutoff
        # A query window begins after cutoff, so its entire 30-point window is later.
        later[offset:offset+count] = times[:count] >= cutoff
        offset += count
    if offset != n:
        raise RuntimeError('Index mapping mismatch')
    return animal, early, later


class M2(nn.Module):
    def __init__(self, backbone, feature_dim=len(FEATURE_NAMES), bottleneck=32):
        super().__init__()
        self.encoder = backbone.encoder
        self.head = backbone.head
        hidden = self.encoder.hidden_size
        self.profile = nn.Sequential(nn.Linear(feature_dim, 32), nn.ReLU(),
                                     nn.Linear(32, 16))
        self.adapter = nn.Sequential(nn.Linear(hidden+16, bottleneck), nn.ReLU(),
                                     nn.Linear(bottleneck, hidden))
        nn.init.zeros_(self.adapter[-1].weight)
        nn.init.zeros_(self.adapter[-1].bias)
        for p in self.encoder.parameters():
            p.requires_grad_(False)
        for p in self.head.parameters():
            p.requires_grad_(False)

    def forward(self, x, t, features):
        with torch.no_grad():
            _, hidden = self.encoder(x)
            h = hidden[-1]
        p = self.profile(features)
        h = h + self.adapter(torch.cat([h, p], dim=-1))
        h = h.unsqueeze(1).expand(-1, t.shape[1], -1)
        return self.head(torch.cat([h, t.unsqueeze(-1)], dim=-1))


def evaluate(model, ds, indices, ids, profiles, batch_size, dev, s, ts):
    model.eval()
    loader = DataLoader(Subset(ds, indices.tolist()), batch_size=batch_size,
                        shuffle=False, num_workers=0)
    sums, counts = {}, {}
    offset = 0
    with torch.no_grad():
        for x, t, y in loader:
            b_ids = ids[offset:offset+len(x)]
            offset += len(x)
            x, t, y = normalize(x, t, y, s, ts)
            p = torch.as_tensor(np.stack([profiles[a] for a in b_ids]), device=dev)
            pred = model(x.to(dev), t.to(dev), p)
            err = (torch.linalg.vector_norm(pred-y.to(dev), dim=-1)*s).cpu().numpy()
            for a, e in zip(b_ids, err):
                if a not in sums:
                    sums[a] = [0., 0.]
                    counts[a] = 0
                sums[a][0] += float(e.mean())
                sums[a][1] += float(e[-1])
                counts[a] += 1
    if offset != len(ids):
        raise ValueError('Validation query ID mismatch')
    per = {a: {'ade': v[0]/counts[a], 'fde': v[1]/counts[a], 'windows': counts[a]}
           for a, v in sums.items()}
    return (float(np.mean([v['ade'] for v in per.values()])),
            float(np.mean([v['fde'] for v in per.values()])), per)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--checkpoint', type=Path, required=True, help='M0 backbone checkpoint')
    ap.add_argument('--indices', type=Path, default=Path('data/selected/random_500000.npy'))
    ap.add_argument('--split-file', type=Path, default=Path('reference/split_support_32.npz'))
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--support-budget', type=int, default=32)
    ap.add_argument('--epochs', type=int, default=25)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--eval-batch-size', type=int, default=256)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--weight-decay', type=float, default=1e-5)
    ap.add_argument('--bottleneck', type=int, default=32)
    ap.add_argument('--epsilon', type=float, default=.01)
    ap.add_argument('--seed', type=int, default=123)
    args = ap.parse_args()
    if min(args.support_budget, args.epochs, args.batch_size, args.eval_batch_size, args.bottleneck) < 1 or args.lr <= 0:
        ap.error('Invalid arguments')
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise FileExistsError(f'Nonempty output directory: {args.out_dir}')
    args.out_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = device()
    scales = json.loads((ROOT/'data/processed/scaling.json').read_text())
    s, ts = float(scales['spatial_scale']), float(scales['temporal_scale'])
    train_ds, val_ds = GPSWindowDataset('train'), GPSWindowDataset('val')
    with np.load(args.split_file, allow_pickle=True) as z:
        val_idx = np.asarray(z['query_indices'], dtype=np.int64)
        val_ids = [str(a) for a in z['query_animal_ids']]
        support = {str(a): np.asarray(i, dtype=np.int64)
                   for a, i in zip(z['support_animal_ids'], z['support_indices'])}
    if len(val_idx) != len(val_ids) or len(set(val_idx)) != len(val_idx):
        raise ValueError('Invalid validation queries')
    if set(val_ids) != set(support):
        raise ValueError('Validation gulls do not match support gulls')
    if any(len(i) != args.support_budget for i in support.values()):
        raise ValueError('Validation support budget mismatch')
    if len(val_idx) == 0 or val_idx.min() < 0 or val_idx.max() >= len(val_ds):
        raise ValueError('Validation indices out of range')
    train_idx = np.asarray(np.load(args.indices), dtype=np.int64)
    if train_idx.ndim != 1 or len(train_idx) == 0 or train_idx.min() < 0 or train_idx.max() >= len(train_ds):
        raise ValueError('Invalid training indices')
    train_animal, early, later = chronological_index(train_ds)
    val_animal, val_early, val_later = chronological_index(val_ds)
    if any(not np.all(val_early[idx]) for idx in support.values()):
        raise ValueError('Validation support is not fully before chronological cutoff')
    if not np.all(val_later[val_idx]):
        raise ValueError('Validation queries are not fully after chronological cutoff')
    if any(val_animal[i] != a for a, idx in support.items() for i in idx):
        raise ValueError('Validation support gull ID mismatch')
    if any(val_animal[i] != a for a, i in zip(val_ids, val_idx)):
        raise ValueError('Validation query gull ID mismatch')
    if len(train_idx) != 500000 or len(np.unique(train_idx)) != 500000:
        raise ValueError("Expected fixed 500000 unique windows")
    if len(val_idx) != 18728 or len(support) != 19 or args.support_budget != 32:
        raise ValueError("Fixed validation protocol mismatch")
    train_idx = train_idx[later[train_idx]]
    rng = np.random.default_rng(42 + 300)
    support_train = {}
    gulls = sorted(set(train_animal.tolist()))
    raw_train = {}
    for a in gulls:
        eligible = np.flatnonzero((train_animal == a) & early)
        if len(eligible) < args.support_budget:
            raise ValueError(f'Training gull {a} has only {len(eligible)} eligible early support windows')
        chosen = np.sort(rng.choice(eligible, size=args.support_budget, replace=False))
        support_train[a] = chosen.tolist()
        raw_train[a] = profile_from_indices(train_ds, chosen)
    if not len(train_idx):
        raise ValueError('No later training query windows remain')
    if set(train_animal[train_idx]) != set(gulls):
        raise ValueError('Some training gulls have no later sampled queries')
    raw_val = {a: profile_from_indices(val_ds, idx) for a, idx in support.items()}
    matrix = np.stack([raw_train[a] for a in gulls])
    mean = matrix.mean(axis=0)
    std = matrix.std(axis=0)
    std = np.maximum(std, 1e-4)
    train_profiles = {a: ((p-mean)/std).astype(np.float32) for a, p in raw_train.items()}
    val_profiles = {a: ((p-mean)/std).astype(np.float32) for a, p in raw_val.items()}
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    backbone = PopulationGRU(hidden_size=int(ckpt.get('hidden_size', 128)),
                             num_layers=int(ckpt.get('num_layers', 2)))
    backbone.load_state_dict(ckpt['model_state_dict'])
    model = M2(backbone, bottleneck=args.bottleneck).to(dev)
    opt = torch.optim.Adam(list(model.profile.parameters()) + list(model.adapter.parameters()),
                           lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[5, 10], gamma=.3)
    train_loader = DataLoader(IndexedDataset(train_ds, train_idx, train_animal), batch_size=args.batch_size,
                              shuffle=True, generator=torch.Generator().manual_seed(args.seed), num_workers=0)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update({'device': str(dev), 'training_later_queries': len(train_idx),
                   'validation_queries': len(val_idx), 'train_gulls': len(gulls),
                   'validation_gulls': len(support), 'feature_names': FEATURE_NAMES,
                   'feature_mean': mean.tolist(), 'feature_std': std.tolist()})
    (args.out_dir/'training_support.json').write_text(json.dumps(support_train, indent=2))
    np.save(args.out_dir/'training_query_indices.npy', train_idx)
    (args.out_dir/'config.json').write_text(json.dumps(config, indent=2))
    base_ade, base_fde, _ = evaluate(model, val_ds, val_idx, val_ids, val_profiles,
                                     args.eval_batch_size, dev, s, ts)
    print(f'Initial identity M2 (M0): ADE={base_ade:.3f} m, FDE={base_fde:.3f} m', flush=True)
    print(f'Train gulls={len(gulls)}, later query windows={len(train_idx)}, validation queries={len(val_idx)}', flush=True)
    best = float('inf')
    history = []
    for epoch in range(1, args.epochs+1):
        model.train()
        model.encoder.eval()
        model.head.eval()
        total = seen = 0
        current_lr = opt.param_groups[0]['lr']
        # The index-aware dataset supplies animal IDs with each shuffled example.
        for x, t, y, batch_ids in train_loader:
            x, t, y = normalize(x, t, y, s, ts)
            profiles = torch.as_tensor(np.stack([train_profiles[str(a)] for a in batch_ids]), device=dev)
            opt.zero_grad(set_to_none=True)
            pred = model(x.to(dev), t.to(dev), profiles)
            loss = compute_loss(pred, y.to(dev), 'charbonnier', .05, args.epsilon, .25, .5, s)
            loss.backward()
            opt.step()
            total += loss.item()*len(x)
            seen += len(x)
        ade, fde, per = evaluate(model, val_ds, val_idx, val_ids, val_profiles,
                                 args.eval_batch_size, dev, s, ts)
        rec = {'epoch': epoch, 'lr': current_lr, 'train_loss': total/seen,
               'val_macro_ade_m': ade, 'val_macro_fde_m': fde,
               'gain_vs_m0_ade_m': base_ade-ade}
        history.append(rec)
        print(f'Epoch {epoch}/{args.epochs}: train loss={total/seen:.6f}, val ADE={ade:.3f} m, '
              f'FDE={fde:.3f} m, gain vs M0={base_ade-ade:+.3f} m', flush=True)
        state = {'profile_state_dict': model.profile.state_dict(),
                 'adapter_state_dict': model.adapter.state_dict(),
                 'backbone_checkpoint': str(args.checkpoint), 'epoch': epoch,
                 'bottleneck': args.bottleneck, 'feature_names': FEATURE_NAMES,
                 'feature_mean': mean, 'feature_std': std,
                 'metrics': rec, 'per_animal': per}
        torch.save(state, args.out_dir/'latest.pt')
        if ade < best:
            best = ade
            torch.save(state, args.out_dir/'best.pt')
            pd.DataFrame([{'animal_id': a, **v} for a, v in per.items()]).to_csv(args.out_dir/'best_per_gull.csv', index=False)
        pd.DataFrame(history).to_csv(args.out_dir/'history.csv', index=False)
        scheduler.step()
    print(f'Best M2 validation ADE: {best:.3f} m; M0: {base_ade:.3f} m', flush=True)


class IndexedDataset(torch.utils.data.Dataset):
    def __init__(self, base, indices, animal):
        self.base = base
        self.indices = indices
        self.animal = animal
    def __len__(self):
        return len(self.indices)
    def __getitem__(self, j):
        idx = int(self.indices[j])
        x, t, y = self.base[idx]
        return x, t, y, str(self.animal[idx])


if __name__ == '__main__':
    main()
