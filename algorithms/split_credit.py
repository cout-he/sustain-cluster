"""COMA-inspired conditional counterfactual site credit for six-action Masked PPO.

COMA (Foerster et al., AAAI 2018, Eq. 4) motivates the per-decision conditional
baseline over feasible sites. The Q proxy is negative 16-step MPC marginal cost
at the current virtual-reservation prefix, updated in exact conditional
expectation with zero sampling variance and no manual mixing weights.
"""
import numpy as np
import torch


def pack_sites(probabilities, costs, actions):
    """Freeze behavior probabilities before any update. Column zero is Defer.

    Output rows contain [old gate probability of the sampled choice, old
    dispatch mass, conditional site probabilities, centered USD scores].
    """
    p = np.asarray(probabilities, dtype=np.float64)
    c = np.asarray(costs, dtype=np.float64)
    a = np.asarray(actions, dtype=int)
    if p.ndim != 2 or c.shape != p[:, 1:].shape or a.shape != (len(p),):
        raise ValueError("Expected one defer action and one cost per site")
    mass = p[:, 1:].sum(1)
    if (not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(1), 1)
            or (mass <= 0).any() or (a < 0).any() or (a >= p.shape[1]).any()
            or (p[np.arange(len(a)), a] <= 0).any()):
        raise ValueError("Invalid behavior probabilities or unavailable action")
    q = p[:, 1:] / mass[:, None]
    c = np.where(q > 0, c, 0.)
    if not np.isfinite(c).all():
        raise ValueError("Non-finite feasible site cost")
    baseline = (q * c).sum(1)
    advantage = np.where(q > 0, baseline[:, None] - c, 0.)
    gate = np.where(a == 0, p[:, 0], mass)
    return np.column_stack((gate, mass, q, advantage)).astype(np.float32)


def site_scale(rows):
    """RMS over the rollout's old dispatch distribution, in USD."""
    q, adv = np.split(rows[:, 2:].astype(np.float64), 2, axis=1)
    mass = rows[:, 1].astype(np.float64)
    second = np.sum(mass * (q * adv**2).sum(1))
    return float(np.sqrt(second / mass.sum())) if mass.sum() else 0.


def split_surrogate(masked_logits, actions, time_adv, rows, clip_eps, scale):
    """Sampled binary time PPO plus exact conditional expectation over feasible sites."""
    def clipped(ratio, advantage):
        return torch.minimum(ratio * advantage, ratio.clamp(1-clip_eps, 1+clip_eps) * advantage)

    old_gate, mass = rows[:, 0], rows[:, 1]
    old_q, site_adv = rows[:, 2:].chunk(2, dim=1)
    sites = masked_logits[:, 1:]
    gate_logits = torch.stack((masked_logits[:, 0], torch.logsumexp(sites, dim=1)), dim=1)
    gate = gate_logits.softmax(1).gather(1, (actions > 0).long()[:, None]).squeeze(1)
    time = clipped(gate / old_gate, time_adv)
    # Masked actions have zero weight. The gate is held fixed for the site term.
    ratio = sites.softmax(1) / torch.where(old_q > 0, old_q, torch.ones_like(old_q))
    route = clipped(ratio, site_adv / (scale if scale > 0 else 1.))
    return time + mass * (old_q * route).sum(1)
