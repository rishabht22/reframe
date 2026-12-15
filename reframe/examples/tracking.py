"""Closed-loop tracker with a frozen Gaussian action law.

Each decision resamples z = m + eps, eps ~ N(0, I), and applies a Gaussian-preserving
map a = T(z). The state is a leaky integrator of a scalar thrust, then a quadratic
cost pulls it toward a target:

    s_0 = 0
    s_t = (1 - beta) s_{t-1} + v_t
    J = - mean_t (s_t - target)^2

Two thrusts use the same feedback and the same cost:

  feature: v = sign(a_2) * a_0     the coordinate the step map linearizes
  linear:  v = a_0                 the coordinate a mean shift already controls

At m = 0 every Gaussian-preserving T has the same action law, so both plants have
the same trajectory law. The feature plant gives the step map a nonzero gradient
and the identity a zero gradient. The linear plant reverses that ranking.
"""
from __future__ import annotations

import math
from typing import Callable

import torch

from reframe.examples.controlled import D, kl_from_start, kl_step, mean_from_mu, step_map

HORIZON = 16
BETA = 0.5
TARGET = 1.0
PLANTS = ("feature", "linear")


def thrust(plant: str, action: torch.Tensor) -> torch.Tensor:
    if plant == "feature":
        return torch.sign(action[..., 2]) * action[..., 0]
    if plant == "linear":
        return action[..., 0]
    if plant == "mixed":
        return action[..., 0] + torch.sign(action[..., 2]) * action[..., 1]
    raise KeyError(plant)


def rollout(apply: Callable, m: torch.Tensor, plant: str, n: int, generator: torch.Generator,
            horizon: int = HORIZON, beta: float = BETA, target: float = TARGET):
    """Returns per-episode J [n] and the likelihood-ratio factor sum_t eps_t."""
    dim = int(m.shape[-1])
    s = torch.zeros(n, dtype=torch.float64)
    total = torch.zeros(n, dtype=torch.float64)
    score = torch.zeros(n, dim, dtype=torch.float64)
    leak = 1.0 - beta
    for _ in range(horizon):
        eps = torch.randn(n, dim, generator=generator, dtype=torch.float64)
        action = apply(eps + m.unsqueeze(0))
        s = leak * s + thrust(plant, action)
        total = total - (s - target) ** 2
        score = score + eps
    return total / horizon, score


def crossfit_gradient(returns: torch.Tensor, score: torch.Tensor) -> torch.Tensor:
    n = returns.shape[0]
    half = n // 2
    centered = torch.empty_like(returns)
    centered[:half] = returns[:half] - returns[half:].mean()
    centered[half:] = returns[half:] - returns[:half].mean()
    return (score * centered.unsqueeze(-1)).mean(0)


def fixed_return(apply: Callable, m: torch.Tensor, plant: str, n: int, seed: int,
                 horizon: int = HORIZON, beta: float = BETA, target: float = TARGET) -> float:
    generator = torch.Generator().manual_seed(seed)
    returns, _ = rollout(apply, m.to(dtype=torch.float64), plant, n, generator, horizon, beta, target)
    return float(returns.mean())


def gradient_at(apply: Callable, m: torch.Tensor, plant: str, n: int, seed: int,
                horizon: int = HORIZON, beta: float = BETA, target: float = TARGET) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    returns, score = rollout(apply, m.to(dtype=torch.float64), plant, n, generator, horizon, beta, target)
    return crossfit_gradient(returns, score)


def step_feature_gradient0(horizon: int = HORIZON, beta: float = BETA) -> float:
    """Exact dJ/dm0 at m=0 for the step map on the feature plant.

    There v_t = m0 + e_t, so ds_t/dm0 = d_t with d_t = (1 - gamma^t) / (1 - gamma)
    and gamma = 1 - beta. At m=0 the state mean is 0, and
    dJ/dm0 = (2 / horizon) * sum_t d_t.
    """
    gamma = 1.0 - beta
    if not 0.0 < gamma < 1.0:
        raise ValueError(beta)
    total = 0.0
    for t in range(1, horizon + 1):
        total += (1.0 - gamma ** t) / (1.0 - gamma)
    return 2.0 * total / horizon


def run_tracker(apply: Callable, plant: str, U: torch.Tensor, mu0: torch.Tensor,
                n_updates: int, delta: float, batch: int, seed: int, eval_batch: int,
                horizon: int = HORIZON, beta: float = BETA, target: float = TARGET,
                atol: float = 1e-12):
    """KL-target mean shift. The score is the cross-fitted trajectory gradient."""
    mu = mu0.to(dtype=torch.float64).clone()
    generator = torch.Generator().manual_seed(seed)
    values, kl, spent = [], [], []

    def value_at(mu_):
        returns, _ = rollout(apply, mean_from_mu(mu_, U), plant, eval_batch, generator,
                             horizon, beta, target)
        return float(returns.mean())

    values.append(value_at(mu))
    kl.append(kl_from_start(mu))
    for _ in range(n_updates):
        returns, score = rollout(apply, mean_from_mu(mu, U), plant, batch, generator,
                                 horizon, beta, target)
        g_full = crossfit_gradient(returns, score)
        mu, step_kl = kl_step(mu, U.T @ g_full, delta, atol=atol)
        values.append(value_at(mu))
        kl.append(kl_from_start(mu))
        spent.append(step_kl)
    return {"J": values, "kl_from_start": kl, "step_kl": spent}


def identity_apply(z: torch.Tensor) -> torch.Tensor:
    return z


def feature_apply(name: str) -> Callable:
    if name == "identity":
        return identity_apply
    if name == "step":
        return step_map
    raise KeyError(name)


# Kept for the design note: one KL step of size sqrt(2 delta) along a unit gradient.
def kl_length(delta: float) -> float:
    return math.sqrt(2.0 * delta)
