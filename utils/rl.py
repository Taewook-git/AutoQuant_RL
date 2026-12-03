from __future__ import annotations

import torch


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    gamma: float = 0.99,
    lam: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute GAE advantages and returns.

    Args:
        rewards: [T]
        values: [T]
        dones: [T] (1.0 if episode ended at t)
        gamma: discount
        lam: GAE lambda
    Returns:
        advantages: [T]
        returns: [T]
    """
    T = rewards.shape[0]
    adv = torch.zeros_like(rewards)
    next_adv = 0.0
    for t in reversed(range(T)):
        nonterminal = 1.0 - float(dones[t].item())
        next_value = values[t + 1] if (t + 1 < T) else torch.tensor(0.0, device=values.device, dtype=values.dtype)
        delta = rewards[t] + gamma * nonterminal * next_value - values[t]
        next_adv = delta + gamma * lam * nonterminal * next_adv
        adv[t] = next_adv
    returns = adv + values
    return adv, returns


def schedule_linear(start: float, end: float, warmup: int, decay: int, step: int) -> float:
    """Piecewise-linear schedule: hold for warmup, then linear interpolation over decay steps."""
    if step < warmup:
        return float(start)
    if decay <= 0:
        return float(end)
    progress = min(max(step - warmup, 0), decay) / float(decay)
    return float(start + (end - start) * progress)

