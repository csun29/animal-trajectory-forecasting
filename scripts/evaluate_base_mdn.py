"""Evaluate the base mixture density model on validation windows."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
from torch_dataset import GPSWindowDataset
from train_m0_losses import normalize
from geographic_inputs import endpoints, WithGeo
from train_base_mdn import BaseMDN


def geometric_median(samples, iterations):
    # samples: [B, draws, 6, 2]; independent 2D median at each horizon.
    estimate = samples.mean(dim=1)
    for _ in range(iterations):
        distances = torch.linalg.vector_norm(samples - estimate[:, None], dim=-1)
        weights = distances.clamp_min(1e-6).reciprocal()
        estimate = (samples * weights[..., None]).sum(dim=1) / weights.sum(dim=1)[..., None]
    return estimate


def evaluate(checkpoint, args, val, indices, ids, s, ts, dev):
    ckpt = torch.load(checkpoint, map_location='cpu', weights_only=False)
    model = BaseMDN(
        hidden=int(ckpt['hidden_size']), geo_hidden=int(ckpt['geo_hidden']),
        components=int(ckpt['components'])
    ).to(dev)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    geo_mean = np.asarray(ckpt['geo_mean'], dtype=np.float32)
    geo_std = np.asarray(ckpt['geo_std'], dtype=np.float32)
    if np.any(geo_std <= 0):
        raise ValueError('Invalid checkpoint geography normalization')
    geo = (endpoints(val, indices) - geo_mean) / geo_std
    loader = DataLoader(WithGeo(val, indices, geo), batch_size=args.batch_size,
                        shuffle=False, num_workers=0)
    # CPU generator gives repeatable samples regardless of model compute device.
    generator = torch.Generator(device='cpu').manual_seed(args.seed)
    rows = []
    offset = 0
    with torch.no_grad():
        for x, t, y, g in loader:
            n = len(x)
            x, t, y = normalize(x, t, y, s, ts)
            logits, means, sigmas = model(x.to(dev), t.to(dev), g.to(dev))
            probs = logits.softmax(dim=-1).cpu()
            means = means.cpu()
            sigmas = sigmas.cpu()
            target = y.cpu()
            weighted = (probs[:, :, None, None] * means).sum(dim=1)
            choices = torch.multinomial(probs, args.samples, replacement=True, generator=generator)
            batch = torch.arange(n)[:, None]
            sample_means = means[batch, choices]
            sample_sigmas = sigmas[batch, choices]
            noise = torch.randn((n, args.samples, 6, 2), generator=generator)
            samples = sample_means + sample_sigmas * noise
            median = geometric_median(samples, args.median_iterations)
            err_mean = torch.linalg.vector_norm(weighted - target, dim=-1) * s
            err_median = torch.linalg.vector_norm(median - target, dim=-1) * s
            z = (target[:, None] - means) / sigmas
            logprob = (-0.5 * z.square() - sigmas.log() - 0.5 * np.log(2 * np.pi)).sum(dim=(-1, -2))
            each_nll = -torch.logsumexp(probs.clamp_min(1e-30).log() + logprob, dim=-1)
            for j in range(n):
                rows.append({
                    'animal_id': ids[offset + j],
                    'ade_mean_m': float(err_mean[j].mean()),
                    'fde_mean_m': float(err_mean[j, -1]),
                    'ade_median_m': float(err_median[j].mean()),
                    'fde_median_m': float(err_median[j, -1]),
                    'nll': float(each_nll[j]),
                })
            offset += n
    if offset != len(indices):
        raise RuntimeError('Validation query count mismatch')
    frame = pd.DataFrame(rows)
    per = frame.groupby('animal_id', sort=True).agg(
        windows=('ade_mean_m', 'size'),
        mean_ade_m=('ade_mean_m', 'mean'), mean_fde_m=('fde_mean_m', 'mean'),
        median_ade_m=('ade_median_m', 'mean'), median_fde_m=('fde_median_m', 'mean'),
        nll=('nll', 'mean'),
    ).reset_index()
    summary = {
        'checkpoint': str(checkpoint), 'checkpoint_epoch': int(ckpt['epoch']),
        'n_queries': len(frame), 'n_gulls': len(per), 'samples': args.samples,
        'median_iterations': args.median_iterations, 'sampling_seed': args.seed,
        'weighted_mean_macro_ade_m': float(per.mean_ade_m.mean()),
        'weighted_mean_macro_fde_m': float(per.mean_fde_m.mean()),
        'sampled_median_macro_ade_m': float(per.median_ade_m.mean()),
        'sampled_median_macro_fde_m': float(per.median_fde_m.mean()),
        'macro_nll': float(per.nll.mean()),
        'micro_nll': float(frame.nll.mean()),
        'median_better_gulls': int((per.median_ade_m < per.mean_ade_m).sum()),
    }
    expected = float(ckpt['metrics']['ade'])
    if abs(summary['weighted_mean_macro_ade_m'] - expected) > 0.2:
        raise RuntimeError(f'Weighted mean ADE mismatch: {summary["weighted_mean_macro_ade_m"]:.3f} '
                           f'vs checkpoint {expected:.3f}; verify split and normalization')
    output = args.out_dir / f'epoch_{ckpt["epoch"]}'
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / 'per_window.csv', index=False)
    per.to_csv(output / 'per_gull.csv', index=False)
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, action='append', required=True)
    parser.add_argument('--split-file', type=Path, default=Path('reference/split_support_32.npz'))
    parser.add_argument('--out-dir', type=Path, default=Path('results/base_mdn_validation'))
    parser.add_argument('--samples', type=int, default=128)
    parser.add_argument('--median-iterations', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--device', choices=['auto', 'cpu', 'mps', 'cuda'], default='auto')
    args = parser.parse_args()
    if min(args.samples, args.median_iterations, args.batch_size) < 1:
        parser.error('samples, median-iterations, and batch-size must be positive')
    dev = torch.device(('mps' if torch.backends.mps.is_available() else 'cpu')
                       if args.device == 'auto' else args.device)
    with np.load(args.split_file, allow_pickle=True) as z:
        indices = np.asarray(z['query_indices'], dtype=np.int64)
        ids = np.asarray(z['query_animal_ids']).astype(str)
    val = GPSWindowDataset('val')
    if (len(indices) != 18728 or len(ids) != len(indices) or len(set(ids)) != 19
            or len(np.unique(indices)) != len(indices) or indices.min() < 0
            or indices.max() >= len(val)):
        raise ValueError('Fixed validation manifest mismatch')
    scales = json.loads((ROOT / 'data/processed/scaling.json').read_text())
    s, ts = float(scales['spatial_scale']), float(scales['temporal_scale'])
    for checkpoint in args.checkpoint:
        evaluate(checkpoint, args, val, indices, ids, s, ts, dev)


if __name__ == '__main__':
    main()
