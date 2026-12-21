"""Dual-ascent multiplier updates for PPO-Lagrangian (M3 / M3b), kept free of Stable-Baselines3."""
import numpy as np

UPDATES = ("plain", "normalized")


def check_update(update: str) -> str:
    if update not in UPDATES:
        raise ValueError(f"unknown lagrange update {update!r}")
    return update


def dual_step(lam: float, cost: float, budget: float, lr: float, lam_max: float, update: str = "plain") -> float:
    """One dual-ascent step on a penalty weight: plain `cost - budget` or budget-normalised bounded `[-1, 1]`."""
    check_update(update)
    g = cost - budget if update == "plain" else float(np.clip(cost / budget - 1.0, -1.0, 1.0))
    return float(np.clip(lam + lr * g, 0.0, lam_max))
