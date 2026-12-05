"""Train a mixture density GRU over six-step trajectories."""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from torch_dataset import GPSWindowDataset
from train_m0_losses import device, normalize
from geographic_inputs import ROOT, endpoints, WithGeo


class BaseMDN(nn.Module):
    def __init__(self, hidden=128, geo_hidden=32, components=5, min_sigma=0.005):
        super().__init__()
        self.components = components
        self.min_sigma = min_sigma
        self.encoder = nn.GRU(3, hidden, num_layers=2, batch_first=True)
        self.geo = nn.Sequential(nn.Linear(2, geo_hidden), nn.ReLU(), nn.Linear(geo_hidden, hidden))
        nn.init.zeros_(self.geo[-1].weight)
        nn.init.zeros_(self.geo[-1].bias)
        # A single forward pass produces complete six-step paths, not recursive predictions.
        self.mixture = nn.Sequential(nn.Linear(hidden + 6, 128), nn.ReLU(),
                                     nn.Linear(128, components * 24 + components))

    def forward(self, x, t, geo):
        _, h = self.encoder(x)
        z = h[-1] + self.geo(geo)
        raw = self.mixture(torch.cat([z, t], dim=-1))
        k = self.components
        logits = raw[:, :k]
        means = raw[:, k:k + 12*k].reshape(-1, k, 6, 2)
        log_sigmas = raw[:, k + 12*k:].reshape(-1, k, 6, 2).clamp(-6., 2.)
        sigmas = log_sigmas.exp().clamp_min(self.min_sigma)
        return logits, means, sigmas


def nll(logits, means, sigmas, target):
    # One mixture assignment for all 6 positions: coherent trajectory components.
    z = (target[:, None] - means) / sigmas
    log_prob = (-0.5 * z.square() - sigmas.log() - 0.5 * np.log(2 * np.pi)).sum(dim=(-1, -2))
    return -torch.logsumexp(F.log_softmax(logits, dim=-1) + log_prob, dim=-1).mean()


def evaluate(model, loader, ids, dev, s, ts):
    model.eval()
    sums = {}
    counts = {}
    offset = 0
    with torch.no_grad():
        for x, t, y, geo in loader:
            batch_ids = ids[offset:offset+len(x)]
            offset += len(x)
            x, t, y = normalize(x, t, y, s, ts)
            logits, means, sigmas = model(x.to(dev), t.to(dev), geo.to(dev))
            target = y.to(dev)
            probs = logits.softmax(-1)
            # Deployable single forecast: probability-weighted mean, no ground-truth selection.
            point = (probs[:, :, None, None] * means).sum(dim=1)
            err = torch.linalg.vector_norm(point - target, dim=-1) * s
            component_err = torch.linalg.vector_norm(means - target[:, None], dim=-1) * s
            oracle_ade = component_err.mean(dim=-1).min(dim=1).values
            oracle_fde = component_err[:, :, -1].min(dim=1).values
            # Mean pairwise distance between component trajectories (meters).
            spread = torch.linalg.vector_norm(means[:, :, None] - means[:, None, :], dim=-1).mean(dim=(-1, -2, -3)) * s
            batch_nll = (-torch.logsumexp(F.log_softmax(logits, -1) +
                (-0.5 * ((target[:, None]-means)/sigmas).square() - sigmas.log() -
                 0.5 * np.log(2*np.pi)).sum(dim=(-1,-2)), dim=-1))
            for aid, ae, oa, of, sp, ll in zip(batch_ids, err.cpu().numpy(), oracle_ade.cpu().numpy(),
                                                 oracle_fde.cpu().numpy(), spread.cpu().numpy(), batch_nll.cpu().numpy()):
                if aid not in sums:
                    sums[aid] = np.zeros(6, dtype=np.float64)
                    counts[aid] = 0
                sums[aid] += [ae.mean(), ae[-1], oa, of, sp, ll]
                counts[aid] += 1
    if offset != len(ids):
        raise ValueError('Validation ID count mismatch')
    cols = ['ade', 'fde', 'oracle_minade', 'oracle_minfde', 'component_spread_m', 'nll']
    per = {aid: dict(zip(cols, (v/counts[aid]).tolist()), windows=counts[aid]) for aid,v in sums.items()}
    macro = {k: float(np.mean([v[k] for v in per.values()])) for k in cols}
    return macro, per


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--indices', type=Path, default=Path('data/selected/random_500000.npy'))
    p.add_argument('--split-file', type=Path, default=Path('reference/split_support_32.npz'))
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--epochs', type=int, default=25)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--eval-batch-size', type=int, default=256)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--seed', type=int, default=123)
    p.add_argument('--components', type=int, default=5)
    p.add_argument('--hidden-size', type=int, default=128)
    p.add_argument('--geo-hidden', type=int, default=32)
    p.add_argument('--resume', action='store_true')
    a = p.parse_args()
    if a.epochs < 1 or a.batch_size < 1 or a.eval_batch_size < 1 or a.components < 2 or a.lr <= 0:
        p.error('Invalid hyperparameters')
    if a.resume:
        if not (a.out_dir / 'latest.pt').is_file():
            p.error('No latest.pt found for resume')
    elif a.out_dir.exists() and any(a.out_dir.iterdir()):
        p.error('Output directory is not empty; use --resume or another directory')
    a.out_dir.mkdir(parents=True, exist_ok=True)
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    train = GPSWindowDataset('train')
    val = GPSWindowDataset('val')
    train_idx = np.load(a.indices).astype(np.int64)
    if train_idx.ndim != 1 or not len(train_idx) or train_idx.min() < 0 or train_idx.max() >= len(train) or len(np.unique(train_idx)) != len(train_idx):
        raise ValueError('Invalid training indices')
    with np.load(a.split_file, allow_pickle=True) as split:
        val_idx = np.asarray(split['query_indices'], dtype=np.int64)
        val_ids = [str(v) for v in split['query_animal_ids']]
    if not len(val_idx) or len(val_idx) != len(val_ids) or val_idx.min() < 0 or val_idx.max() >= len(val) or len(np.unique(val_idx)) != len(val_idx):
        raise ValueError('Invalid validation indices')
    raw_geo = endpoints(train, train_idx)
    geo_mean = raw_geo.mean(axis=0, dtype=np.float64).astype(np.float32)
    geo_std = np.maximum(raw_geo.std(axis=0, dtype=np.float64).astype(np.float32), 1e-5)
    train_geo = (raw_geo - geo_mean) / geo_std
    val_geo = (endpoints(val, val_idx) - geo_mean) / geo_std
    scales = json.loads((ROOT / 'data/processed/scaling.json').read_text())
    s, ts = float(scales['spatial_scale']), float(scales['temporal_scale'])
    dev = device()
    model = BaseMDN(a.hidden_size, a.geo_hidden, a.components).to(dev)
    shuffle_generator = torch.Generator().manual_seed(a.seed)
    train_loader = DataLoader(WithGeo(train, train_idx, train_geo), batch_size=a.batch_size,
                              shuffle=True, generator=shuffle_generator, num_workers=0)
    val_loader = DataLoader(WithGeo(val, val_idx, val_geo), batch_size=a.eval_batch_size,
                            shuffle=False, num_workers=0)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[5, 10], gamma=0.3)
    config = {k: str(v) if isinstance(v, Path) else v for k,v in vars(a).items()}
    config.update(train_windows=len(train_idx), validation_windows=len(val_idx),
                  geo_mean=geo_mean.tolist(), geo_std=geo_std.tolist(), device=str(dev))
    start, best, history = 1, float('inf'), []
    if a.resume:
        old_config = json.loads((a.out_dir / 'config.json').read_text())
        for k in ['indices', 'split_file', 'seed', 'components', 'hidden_size', 'geo_hidden', 'batch_size', 'lr']:
            if str(old_config[k]) != str(config[k]):
                raise ValueError(f'Resume configuration mismatch: {k}')
        ckpt = torch.load(a.out_dir / 'latest.pt', map_location=dev, weights_only=False)
        model.load_state_dict(ckpt['model_state_dict'])
        opt.load_state_dict(ckpt['optimizer_state_dict'])
        scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        if 'torch_rng_state' in ckpt:
            torch.set_rng_state(ckpt['torch_rng_state'])
        if 'numpy_rng_state' in ckpt:
            np.random.set_state(ckpt['numpy_rng_state'])
        if 'python_rng_state' in ckpt:
            random.setstate(ckpt['python_rng_state'])
        if 'shuffle_rng_state' in ckpt:
            shuffle_generator.set_state(ckpt['shuffle_rng_state'])
        start = int(ckpt['epoch']) + 1
        history = pd.read_csv(a.out_dir / 'history.csv').to_dict('records')
        if len(history) != start-1:
            raise ValueError('Checkpoint and history.csv are inconsistent')
        best = float(torch.load(a.out_dir / 'best.pt', map_location='cpu', weights_only=False)['metrics']['ade'])
        print(f'Resuming epoch {start}/{a.epochs}, previous best ADE {best:.3f} m', flush=True)
    else:
        (a.out_dir / 'config.json').write_text(json.dumps(config, indent=2))
    for epoch in range(start, a.epochs+1):
        model.train()
        total, seen = 0., 0
        lr = opt.param_groups[0]['lr']
        for x,t,y,geo in train_loader:
            x,t,y = normalize(x,t,y,s,ts)
            opt.zero_grad(set_to_none=True)
            logits,means,sigmas = model(x.to(dev),t.to(dev),geo.to(dev))
            loss = nll(logits,means,sigmas,y.to(dev))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            opt.step()
            total += loss.item()*len(x)
            seen += len(x)
        metrics, per = evaluate(model,val_loader,val_ids,dev,s,ts)
        rec = {'epoch':epoch,'lr':lr,'train_nll':total/seen, **metrics}
        history.append(rec)
        print(f'MDN epoch {epoch}/{a.epochs}: train NLL={total/seen:.3f}, '
              f'ADE={metrics["ade"]:.3f} m, FDE={metrics["fde"]:.3f} m, '
              f'oracle minADE={metrics["oracle_minade"]:.3f} m, '
              f'val NLL={metrics["nll"]:.3f}, spread={metrics["component_spread_m"]:.1f} m', flush=True)
        scheduler.step()
        state = {'model_state_dict':model.state_dict(), 'optimizer_state_dict':opt.state_dict(),
                 'scheduler_state_dict':scheduler.state_dict(), 'epoch':epoch, 'metrics':metrics,
                 'geo_mean':geo_mean, 'geo_std':geo_std, 'components':a.components,
                 'hidden_size':a.hidden_size, 'geo_hidden':a.geo_hidden,
                 'torch_rng_state':torch.get_rng_state(), 'numpy_rng_state':np.random.get_state(),
                 'python_rng_state':random.getstate(), 'shuffle_rng_state':shuffle_generator.get_state(),
                 'per_animal':per}
        # Save history before latest checkpoint; latest is the resume commit marker.
        pd.DataFrame(history).to_csv(a.out_dir/'history.csv', index=False)
        if metrics['ade'] < best:
            best = metrics['ade']
            torch.save(state, a.out_dir/'best.pt')
            pd.DataFrame([{'animal_id':k, **v} for k,v in per.items()]).to_csv(a.out_dir/'best_per_gull.csv',index=False)
        torch.save(state, a.out_dir/'latest.pt')
    print(f'Best MDN single-forecast ADE={best:.3f} m; output={a.out_dir}', flush=True)


if __name__ == '__main__':
    main()
