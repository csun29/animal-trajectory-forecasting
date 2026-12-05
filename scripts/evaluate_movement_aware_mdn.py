"""Evaluate the movement-aware mixture density model on validation windows."""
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
from movement_aware_mdn import MovementAwareMDN, state_codes


def geometric_median(samples, iterations):
    estimate = samples.mean(dim=1)
    for _ in range(iterations):
        distances = torch.linalg.vector_norm(samples - estimate[:, None], dim=-1)
        weights = distances.clamp_min(1e-6).reciprocal()
        estimate = (samples * weights[..., None]).sum(dim=1) / weights.sum(dim=1)[..., None]
    return estimate


def sample_positions_cpu(out, n_samples, generator):
    """Sample complete state sequences and their conditional increments on CPU."""
    state_p = out['state_logits'].softmax(-1).cpu()
    move_p = out['moving_logits'].softmax(-1).cpu()
    means = out['moving_means'].cpu()
    sigmas = out['moving_sigmas'].cpu()
    stationary_sigma = out['stationary_sigma'].detach().cpu()
    b, horizon, k = move_p.shape
    chosen_states = torch.multinomial(state_p, n_samples, replacement=True, generator=generator)
    states = state_codes(torch.device('cpu'))[chosen_states].bool()  # [B,S,6]
    chosen_components = torch.multinomial(move_p.reshape(b * horizon, k), n_samples,
                                          replacement=True, generator=generator)
    chosen_components = chosen_components.reshape(b, horizon, n_samples).transpose(1, 2)
    mu = means[:, None].expand(-1, n_samples, -1, -1, -1).gather(
        3, chosen_components[..., None, None].expand(-1, -1, -1, 1, 2)).squeeze(3)
    sd = sigmas[:, None].expand(-1, n_samples, -1, -1, -1).gather(
        3, chosen_components[..., None, None].expand(-1, -1, -1, 1, 2)).squeeze(3)
    noise = torch.randn((b, n_samples, horizon, 2), generator=generator)
    increments = torch.where(states[..., None], mu + sd * noise, stationary_sigma * noise)
    return increments.cumsum(dim=2)


def evaluate(checkpoint, args, val, indices, ids, spatial, temporal, dev):
    ckpt = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if int(ckpt['seed']) != 123:
        raise ValueError('Checkpoint seed is not experiment seed 123')
    if not np.isclose(float(ckpt['spatial_scale_m']), spatial) or not np.isclose(
            float(ckpt['temporal_scale_hours']), temporal):
        raise ValueError('Checkpoint normalization does not match fixed scaling')
    model = MovementAwareMDN().to(dev)
    model.load_state_dict(ckpt['model'])
    model.eval()
    geo_mean = np.asarray(ckpt['geo_mean_deg'], dtype=np.float32)
    geo_std = np.asarray(ckpt['geo_std_deg'], dtype=np.float32)
    if np.any(geo_std <= 0):
        raise ValueError('Invalid geographic normalization')
    geo = (endpoints(val, indices) - geo_mean) / geo_std
    loader = DataLoader(WithGeo(val, indices, geo), batch_size=args.batch_size,
                        shuffle=False, num_workers=0)
    generator = torch.Generator(device='cpu').manual_seed(args.seed)
    rows = []
    offset = 0
    with torch.no_grad():
        for x, t, y, g in loader:
            n = len(x)
            x, t, y = normalize(x, t, y, spatial, temporal)
            out = model(x.to(dev), t.to(dev), g.to(dev))
            state_probs = out['state_logits'].softmax(-1)
            moving_prob = state_probs @ state_codes(dev).to(state_probs.dtype)
            moving_mean = (out['moving_logits'].softmax(-1)[..., None] * out['moving_means']).sum(2)
            analytic_mean = (moving_prob[..., None] * moving_mean).cumsum(dim=1).cpu()
            samples = sample_positions_cpu(out, args.samples, generator)
            median = geometric_median(samples, args.median_iterations)
            target = y.cpu()
            mean_error = torch.linalg.vector_norm(analytic_mean - target, dim=-1) * spatial
            median_error = torch.linalg.vector_norm(median - target, dim=-1) * spatial
            for j in range(n):
                rows.append({'animal_id': ids[offset+j],
                             'ade_mean_m': float(mean_error[j].mean()),
                             'fde_mean_m': float(mean_error[j, -1]),
                             'ade_median_m': float(median_error[j].mean()),
                             'fde_median_m': float(median_error[j, -1])})
            offset += n
    if offset != len(indices):
        raise RuntimeError('Query count mismatch')
    frame = pd.DataFrame(rows)
    per = frame.groupby('animal_id', sort=True).agg(
        windows=('ade_mean_m', 'size'),
        mean_ade_m=('ade_mean_m', 'mean'), mean_fde_m=('fde_mean_m', 'mean'),
        median_ade_m=('ade_median_m', 'mean'), median_fde_m=('fde_median_m', 'mean')
    ).reset_index()
    summary = {'checkpoint': str(checkpoint), 'checkpoint_epoch': int(ckpt['epoch']),
               'n_queries': len(frame), 'n_gulls': len(per),
               'samples': args.samples, 'median_iterations': args.median_iterations,
               'sampling_seed': args.seed,
               'analytic_mean_macro_ade_m': float(per.mean_ade_m.mean()),
               'analytic_mean_macro_fde_m': float(per.mean_fde_m.mean()),
               'sampled_median_macro_ade_m': float(per.median_ade_m.mean()),
               'sampled_median_macro_fde_m': float(per.median_fde_m.mean()),
               'median_better_gulls': int((per.median_ade_m < per.mean_ade_m).sum()),
               'checkpoint_micro_marginal_nll': float(ckpt['validation']['micro_marginal_nll'])}
    expected = float(ckpt['validation']['macro_ade_m'])
    if abs(summary['analytic_mean_macro_ade_m'] - expected) > 0.2:
        raise RuntimeError(f'Analytic mean ADE mismatch: {summary["analytic_mean_macro_ade_m"]:.3f} '
                           f'vs checkpoint {expected:.3f}; verify split and normalization')
    out_dir = args.out_dir / f'epoch_{ckpt["epoch"]}'
    out_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_dir / 'per_window.csv', index=False)
    per.to_csv(out_dir / 'per_gull.csv', index=False)
    (out_dir / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, action='append', required=True)
    p.add_argument('--split-file', type=Path, default=Path('reference/split_support_32.npz'))
    p.add_argument('--out-dir', type=Path, default=Path('results/movement_aware_mdn_validation'))
    p.add_argument('--samples', type=int, default=128)
    p.add_argument('--median-iterations', type=int, default=20)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--seed', type=int, default=123)
    p.add_argument('--device', choices=['auto', 'cpu', 'mps', 'cuda'], default='auto')
    args = p.parse_args()
    if min(args.samples, args.median_iterations, args.batch_size) < 1:
        p.error('samples, median-iterations and batch-size must be positive')
    dev = torch.device(('mps' if torch.backends.mps.is_available() else 'cpu')
                       if args.device == 'auto' else args.device)
    with np.load(args.split_file, allow_pickle=True) as z:
        indices = np.asarray(z['query_indices'], dtype=np.int64)
        ids = np.asarray(z['query_animal_ids']).astype(str)
    val = GPSWindowDataset('val')
    if (len(indices) != 18728 or len(ids) != 18728 or len(set(ids)) != 19 or
            len(np.unique(indices)) != 18728 or indices.min() < 0 or indices.max() >= len(val)):
        raise ValueError('Validation query manifest mismatch')
    scales = json.loads((ROOT / 'data/processed/scaling.json').read_text())
    spatial, temporal = float(scales['spatial_scale']), float(scales['temporal_scale'])
    for checkpoint in args.checkpoint:
        evaluate(checkpoint, args, val, indices, ids, spatial, temporal, dev)


if __name__ == '__main__':
    main()
