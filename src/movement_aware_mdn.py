"""Joint six-step movement-state and displacement model.

Inputs follow BaseMDN: x [B,24,3], t [B,6], geo [B,2].
Targets y [B,6,2] are normalized *positions* relative to forecast origin.
Movement labels use increments: y[:,0], then y[:,1:]-y[:,:-1].

p(states, increments | history) = p(states | history) * product_j p(delta_j | state_j, history).
The categorical distribution over all 64 binary state sequences preserves joint
state dependence. Stationary increments use a narrow zero-centered Gaussian;
moving increments use a learned K-component 2D Gaussian mixture.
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


def movement_labels(y, spatial_scale_m, threshold_m=100.0):
    return (positions_to_increments(y).norm(dim=-1) * spatial_scale_m > threshold_m).long()


class MovementAwareMDN(nn.Module):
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
        self.moving = nn.Linear(128, 6 * moving_components * 5)
        # One shared, learned stationary standard deviation (normalized units).
        self.stationary_log_sigma = nn.Parameter(torch.tensor(math.log(stationary_sigma_init)))

    def forward(self, x, t, geo):
        _, h = self.encoder(x)
        z = h[-1] + self.geo(geo)
        z = self.trunk(torch.cat([z, t], dim=-1))
        b = x.shape[0]
        raw = self.moving(z).reshape(b, 6, self.moving_components, 5)
        return {
            'state_logits': self.states(z),             # [B,64]
            'moving_logits': raw[..., 0],               # [B,6,K]
            'moving_means': raw[..., 1:3],              # [B,6,K,2]
            'moving_sigmas': raw[..., 3:5].clamp(-6, 2).exp().clamp_min(self.min_sigma),
            'stationary_sigma': self.stationary_log_sigma.exp().clamp(0.0005, 0.02),
        }


def state_log_probs(out):
    return F.log_softmax(out['state_logits'], dim=-1)


def component_log_probs(delta, means, sigmas):
    z = (delta[:, :, None, :] - means) / sigmas
    return (-0.5 * z.square() - sigmas.log() - 0.5 * math.log(2 * math.pi)).sum(-1)


def conditional_step_log_probs(out, y):
    """Returns [B,6,2] log density for near (0) and moving (1)."""
    delta = positions_to_increments(y)
    sigma = out['stationary_sigma']
    near = (-0.5 * (delta / sigma).square() - sigma.log()
            - 0.5 * math.log(2 * math.pi)).sum(-1)
    moving = torch.logsumexp(
        F.log_softmax(out['moving_logits'], -1)
        + component_log_probs(delta, out['moving_means'], out['moving_sigmas']), -1)
    return torch.stack([near, moving], dim=-1)


def supervised_joint_nll(out, y, spatial_scale_m, threshold_m=100.0,
                         state_weight=1.0):
    """Exact supervised joint NLL; labels determined by observed increments.

    This is a *joint density of continuous increments and a discrete label*.
    Its numeric value is not directly comparable to continuous trajectory NLL.
    """
    labels = movement_labels(y, spatial_scale_m, threshold_m)
    state_id = (labels * (2 ** torch.arange(6, device=y.device))).sum(-1)
    lp_state = state_log_probs(out).gather(1, state_id[:, None]).squeeze(1)
    lp_step = conditional_step_log_probs(out, y).gather(2, labels[..., None]).squeeze(-1).sum(-1)
    return -(lp_step + state_weight * lp_state).mean()


def marginal_position_nll(out, y):
    """Exact continuous trajectory density, marginalizing all 64 states.

    This quantity *is* comparable with BaseMDN NLL, provided target
    normalization and evaluation convention match.
    """
    step_lp = conditional_step_log_probs(out, y)
    codes = state_codes(y.device)
    gathered = step_lp[:, None, :, :].expand(-1, 64, -1, -1).gather(
        3, codes[None, :, :, None].expand(y.shape[0], -1, -1, -1)).squeeze(-1)
    return -torch.logsumexp(state_log_probs(out) + gathered.sum(-1), dim=-1).mean()


@torch.no_grad()
def sample_trajectories(out, n_samples, generator=None):
    """Return normalized absolute future positions [B,S,6,2] and states [B,S,6]."""
    b = out['state_logits'].shape[0]
    device = out['state_logits'].device
    chosen = torch.multinomial(out['state_logits'].softmax(-1), n_samples,
                               replacement=True, generator=generator)
    states = state_codes(device)[chosen]
    k = out['moving_logits'].shape[-1]
    mix = torch.multinomial(out['moving_logits'].softmax(-1).reshape(b * 6, k),
                            n_samples, replacement=True, generator=generator)
    mix = mix.reshape(b, 6, n_samples).transpose(1, 2)
    means = out['moving_means'][:, None].expand(-1, n_samples, -1, -1, -1)
    sigmas = out['moving_sigmas'][:, None].expand(-1, n_samples, -1, -1, -1)
    idx = mix[..., None, None].expand(-1, -1, -1, 1, 2)
    mu = means.gather(3, idx).squeeze(3)
    sd = sigmas.gather(3, idx).squeeze(3)
    noise = torch.randn(mu.shape, device=device, dtype=mu.dtype, generator=generator)
    increments = torch.where(states[..., None].bool(), mu + sd * noise,
                             out['stationary_sigma'] * noise)
    return increments.cumsum(dim=2), states
