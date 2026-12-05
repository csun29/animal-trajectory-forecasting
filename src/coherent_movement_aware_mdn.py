"""Trajectory-coherent joint-state MDN: one shared moving component per six-step path.

p(s,k,d|x)=p(s|x)p(k|x) product_j p(d_j|s_j,k,x).
For stationary steps the emission is a shared narrow zero-mean Gaussian;
for moving steps component k is shared across ALL six steps.
The state labels are threshold-derived; emissions are not truncated.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


def state_codes(device):
    ids = torch.arange(64, device=device)
    return ((ids[:, None] >> torch.arange(6, device=device)) & 1).long()


def positions_to_increments(y):
    return torch.cat([y[:, :1], y[:, 1:] - y[:, :-1]], dim=1)


def movement_labels(y, spatial_scale_m, threshold_m=100.):
    return (positions_to_increments(y).norm(dim=-1) * spatial_scale_m > threshold_m).long()


class CoherentMovementAwareMDN(nn.Module):
    def __init__(self, hidden=128, geo_hidden=32, moving_components=3,
                 min_sigma=0.005, stationary_sigma_init=0.003):
        super().__init__()
        self.moving_components = moving_components
        self.min_sigma = min_sigma
        self.encoder = nn.GRU(3, hidden, num_layers=2, batch_first=True)
        self.geo = nn.Sequential(nn.Linear(2, geo_hidden), nn.ReLU(),
                                 nn.Linear(geo_hidden, hidden))
        nn.init.zeros_(self.geo[-1].weight)
        nn.init.zeros_(self.geo[-1].bias)
        self.trunk = nn.Sequential(nn.Linear(hidden + 6, 128), nn.ReLU())
        self.states = nn.Linear(128, 64)
        self.moving_logits_head = nn.Linear(128, moving_components)
        self.moving_emissions = nn.Linear(128, 6 * moving_components * 4)
        self.stationary_log_sigma = nn.Parameter(torch.tensor(math.log(stationary_sigma_init)))

    def forward(self, x, t, geo):
        _, h = self.encoder(x)
        z = self.trunk(torch.cat([h[-1] + self.geo(geo), t], -1))
        b = x.shape[0]
        raw = self.moving_emissions(z).reshape(b, 6, self.moving_components, 4)
        return {
            'state_logits': self.states(z),
            'moving_logits': self.moving_logits_head(z),  # [B,K], shared over time
            'moving_means': raw[..., :2],                 # [B,6,K,2]
            'moving_sigmas': raw[..., 2:].clamp(-6, 2).exp().clamp_min(self.min_sigma),
            'stationary_sigma': self.stationary_log_sigma.exp().clamp(0.0005, 0.02),
        }


def _step_log_densities(out, y):
    d = positions_to_increments(y)
    sigma = out['stationary_sigma']
    near = (-0.5 * (d / sigma).square() - sigma.log()
            - 0.5 * math.log(2 * math.pi)).sum(-1)  # [B,6]
    mu, sd = out['moving_means'], out['moving_sigmas']
    moving = (-0.5 * ((d[:, :, None] - mu) / sd).square() - sd.log()
              - 0.5 * math.log(2 * math.pi)).sum(-1)  # [B,6,K]
    return near, moving


def supervised_joint_nll(out, y, spatial_scale_m, threshold_m=100., state_weight=1.):
    """Negative log p(observed state sequence, continuous increments).

    Marginalizes shared moving component K, conditional on observed state labels.
    """
    labels = movement_labels(y, spatial_scale_m, threshold_m)
    ids = (labels * (2 ** torch.arange(6, device=y.device))).sum(-1)
    lp_state = F.log_softmax(out['state_logits'], -1).gather(1, ids[:, None]).squeeze(1)
    near, moving = _step_log_densities(out, y)
    moving_mask = labels.bool()
    emission = torch.where(moving_mask[..., None], moving, near[..., None]).sum(1)
    lp_emission = torch.logsumexp(F.log_softmax(out['moving_logits'], -1) + emission, -1)
    return -(lp_emission + state_weight * lp_state).mean()


def marginal_position_nll(out, y):
    """Exact continuous trajectory NLL, marginalizing all 64 states and shared K."""
    near, moving = _step_log_densities(out, y)
    codes = state_codes(y.device).bool()  # [64,6]
    emission = torch.where(codes[None, :, :, None],
                           moving[:, None], near[:, None, :, None]).sum(2)  # [B,64,K]
    lp_k = torch.logsumexp(F.log_softmax(out['moving_logits'], -1)[:, None] + emission, -1)
    lp = torch.logsumexp(F.log_softmax(out['state_logits'], -1) + lp_k, -1)
    return -lp.mean()


def analytic_mean_positions(out):
    state_probs = out['state_logits'].softmax(-1)
    moving_probability = state_probs @ state_codes(state_probs.device).to(state_probs.dtype)
    moving_mean = (out['moving_logits'].softmax(-1)[:, None, :, None]
                   * out['moving_means']).sum(2)
    return (moving_probability[..., None] * moving_mean).cumsum(1)


@torch.no_grad()
def sample_trajectories(out, n_samples, generator=None):
    """Returns [B,S,6,2] relative positions and [B,S,6] latent states."""
    b = out['state_logits'].shape[0]
    device = out['state_logits'].device
    state_idx = torch.multinomial(out['state_logits'].softmax(-1), n_samples,
                                  replacement=True, generator=generator)
    states = state_codes(device)[state_idx]
    component = torch.multinomial(out['moving_logits'].softmax(-1), n_samples,
                                  replacement=True, generator=generator)  # [B,S]
    idx = component[:, :, None, None, None].expand(-1, -1, 6, 1, 2)
    mu = out['moving_means'][:, None].expand(-1, n_samples, -1, -1, -1).gather(3, idx).squeeze(3)
    sd = out['moving_sigmas'][:, None].expand(-1, n_samples, -1, -1, -1).gather(3, idx).squeeze(3)
    noise = torch.randn(mu.shape, device=device, dtype=mu.dtype, generator=generator)
    increments = torch.where(states[..., None].bool(), mu + sd * noise,
                             out['stationary_sigma'] * noise)
    return increments.cumsum(2), states
