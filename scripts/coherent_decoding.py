"""CPU sampling and geometric-median decoding for coherent trajectories."""

import torch
from coherent_movement_aware_mdn import state_codes

def geometric_median(samples, iterations):
    estimate = samples.mean(dim=1)
    for _ in range(iterations):
        distances = torch.linalg.vector_norm(samples - estimate[:, None], dim=-1)
        weights = distances.clamp_min(1e-6).reciprocal()
        estimate = (samples * weights[..., None]).sum(dim=1) / weights.sum(dim=1)[..., None]
    return estimate


def sample_positions_cpu(out, n_samples, generator):
    state_p = out['state_logits'].softmax(-1).cpu()
    move_p = out['moving_logits'].softmax(-1).cpu()
    means = out['moving_means'].cpu()
    sigmas = out['moving_sigmas'].cpu()
    stationary_sigma = out['stationary_sigma'].detach().cpu()
    b, _ = move_p.shape
    horizon = means.shape[1]
    chosen_states = torch.multinomial(state_p, n_samples, replacement=True, generator=generator)
    states = state_codes(torch.device('cpu'))[chosen_states].bool()
    chosen_components = torch.multinomial(move_p, n_samples, replacement=True, generator=generator)
    idx = chosen_components[:, :, None, None, None].expand(-1, -1, horizon, 1, 2)
    mu = means[:, None].expand(-1, n_samples, -1, -1, -1).gather(3, idx).squeeze(3)
    sd = sigmas[:, None].expand(-1, n_samples, -1, -1, -1).gather(3, idx).squeeze(3)
    noise = torch.randn((b, n_samples, horizon, 2), generator=generator)
    increments = torch.where(states[..., None], mu + sd * noise, stationary_sigma * noise)
    return increments.cumsum(dim=2)
