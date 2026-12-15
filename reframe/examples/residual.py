"""Residual pair rotation on a mixed linear-plus-sign reward.

D = 8. The reward is r = a0 + sign(a2) a1. A Gaussian-preserving rotation of
the pair (a1, a3), by pi when a2 is negative, leaves a0 untouched and makes
r = z0 + z1. The identity has gradient e0 at the origin, so the same KL buys
one unit slope. The residual has gradient e0 + e1, so it buys two.
"""
from __future__ import annotations

import math
from typing import Callable

import torch

from reframe.examples.controlled import Phi, kl_from_start, kl_step, phi

D = 8


def reward_mixed(a: torch.Tensor) -> torch.Tensor:
    return a[..., 0] + torch.sign(a[..., 2]) * a[..., 1]


def residual_step(z: torch.Tensor) -> torch.Tensor:
    """Rotate (z1, z3) by pi when z2 < 0. Coordinate 0 is not touched."""
    sign = torch.where(z[..., 2] < 0, -torch.ones_like(z[..., 2]), torch.ones_like(z[..., 2]))
    out = z.clone()
    out[..., 1] = sign * z[..., 1]
    out[..., 3] = sign * z[..., 3]
    return out


def identity_apply(z: torch.Tensor) -> torch.Tensor:
    return z


def population(map_name: str, m: torch.Tensor):
    """Expected mixed reward and its gradient. Identity and residual only."""
    m = m.to(dtype=torch.float64)
    if map_name == "residual":
        J = m[0] + m[1]
        g = torch.zeros(D, dtype=torch.float64)
        g[0] = 1.0
        g[1] = 1.0
        return J, g
    if map_name == "identity":
        gap = 2.0 * Phi(m[2]) - 1.0
        J = m[0] + m[1] * gap
        g = torch.zeros(D, dtype=torch.float64)
        g[0] = 1.0
        g[1] = gap
        g[2] = m[1] * 2.0 * phi(m[2])
        return J, g
    raise KeyError(map_name)


def exact_path(map_name: str, n_updates: int, delta: float = 0.01):
    mu = torch.zeros(D, dtype=torch.float64)
    values = []
    j, _ = population(map_name, mu)
    values.append(float(j))
    for _ in range(n_updates):
        _, g = population(map_name, mu)
        mu, _ = kl_step(mu, g, delta)
        j, _ = population(map_name, mu)
        values.append(float(j))
    return values


def crossfit_gradient(reward: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
    n = reward.shape[0]
    half = n // 2
    centered = torch.empty_like(reward)
    centered[:half] = reward[:half] - reward[half:].mean()
    centered[half:] = reward[half:] - reward[:half].mean()
    return (eps * centered.unsqueeze(-1)).mean(0)


def run_adapt(apply: Callable, U: torch.Tensor, n_updates: int, delta: float,
              batch: int, seed: int, eval_batch: int, dim: int = D):
    """KL-target mean shift of z = U mu + eps. U has orthonormal columns."""
    mu = torch.zeros(U.shape[1], dtype=torch.float64)
    generator = torch.Generator().manual_seed(seed)
    values, spent = [], []

    def value_at(mu_):
        m = U @ mu_
        eps = torch.randn(eval_batch, dim, generator=generator, dtype=torch.float64)
        return float(reward_mixed(apply(eps + m)).mean())

    values.append(value_at(mu))
    for _ in range(n_updates):
        m = U @ mu
        eps = torch.randn(batch, dim, generator=generator, dtype=torch.float64)
        r = reward_mixed(apply(eps + m))
        g = U.T @ crossfit_gradient(r, eps)
        mu, step_kl = kl_step(mu, g, delta)
        values.append(value_at(mu))
        spent.append(step_kl)
    return {"J": values, "kl_from_start": [kl_from_start(U @ mu)], "step_kl": spent,
            "final_kl": kl_from_start(U @ mu)}


def eye():
    return torch.eye(D, dtype=torch.float64)


def axis0():
    u = torch.zeros(D, 1, dtype=torch.float64)
    u[0, 0] = 1.0
    return u


def step_gain(delta: float = 0.01) -> float:
    """Return added by one KL-target step along a constant gradient of norm sqrt(2)."""
    return math.sqrt(2.0) * math.sqrt(2.0 * delta)
