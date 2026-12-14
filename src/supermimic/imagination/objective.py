"""Policy objective (Eq. 2) and critic GAE targets (Eq. 3)."""

from __future__ import annotations

import torch

from supermimic.imagination.rollout import ImagRollout


def policy_objective(
    ro: ImagRollout, terminal_values: torch.Tensor | None, gamma: float
) -> torch.Tensor:
    """Discounted survival-weighted rewards and one differentiable bootstrap per trajectory.

    terminal_values is (n,) evaluated at the selected terminal states, or a full (H+1, n) table.
    """
    H = ro.rewards.shape[0]
    disc = gamma ** torch.arange(H, device=ro.rewards.device, dtype=ro.rewards.dtype)
    rewards = ro.rewards if ro.valid_mask is None else torch.where(ro.valid_mask, ro.rewards, 0.0)
    J = (disc[:, None] * ro.survival[:-1] * rewards).sum(0)
    if terminal_values is not None:
        if ro.bootstrap_mask is None:
            J = J + (gamma**H) * ro.survival[-1] * terminal_values
        else:
            t = ro.bootstrap_mask.long().argmax(0)
            n = torch.arange(t.numel(), device=t.device)
            v = terminal_values[t, n] if terminal_values.ndim == 2 else terminal_values
            J = J + (gamma ** t.to(J.dtype)) * ro.survival[t, n] * v
    return J.mean()


@torch.no_grad()
def gae_targets(
    rewards: torch.Tensor,
    dhat_next: torch.Tensor,
    values: torch.Tensor,
    gamma: float,
    lam: float,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Stop the reverse recursion at each boundary with V_boundary, zero padded targets."""
    H = rewards.shape[0]
    R = values[H].clone()
    out = torch.empty_like(rewards)
    for t in range(H - 1, -1, -1):
        R = rewards[t] + gamma * (1.0 - dhat_next[t]) * ((1.0 - lam) * values[t + 1] + lam * R)
        if valid_mask is None:
            out[t] = R
        else:
            out[t] = torch.where(valid_mask[t], R, 0.0)
            R = torch.where(valid_mask[t], R, values[t])
    return out
