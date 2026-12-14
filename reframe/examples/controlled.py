"""Behaviorally equivalent Gaussian interfaces with different mean-shift learnability.

D = 3. Steering noise is z = m + eps, eps ~ N(0, I). The action is a = T(z).
Every T below preserves N(0, I), so at m = 0 the action law does not depend on T.

Rewards, all functions of the action:
  sign:    r = sign(a_2) * a_0
  product: r = a_2 * a_0          (the strict-separation reward; population energy 2/pi)
  linear:  r = a_0                (null: a nonlinear step cannot help)

The step map rotates (a_0, a_1) by pi when z_2 < 0. It is an involution.
Under that map the sign reward collapses to r = z_0, so the mean-shift gradient
is the constant (1, 0, 0). Under the identity the same reward has gradient 0 at
m = 0, and every coordinate-axis controller has expected reward identically 0.
"""
from __future__ import annotations

import math
from typing import Callable, Optional

import torch

D = 3

_SQRT2 = math.sqrt(2.0)
_SQRT2PI = math.sqrt(2.0 * math.pi)
_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)


def phi(x: torch.Tensor) -> torch.Tensor:
    return torch.exp(-0.5 * x * x) / _SQRT2PI


def Phi(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * (1.0 + torch.erf(x / _SQRT2))


def folded_mean(m: torch.Tensor) -> torch.Tensor:
    """E[|m + e|] for e ~ N(0, 1). At 0 this equals sqrt(2/pi)."""
    return m * (2.0 * Phi(m) - 1.0) + 2.0 * phi(m)


def step_map(z: torch.Tensor) -> torch.Tensor:
    """Rotate the first two coordinates by pi when the third is negative."""
    sign = torch.where(z[..., 2] < 0, -torch.ones_like(z[..., 2]), torch.ones_like(z[..., 2]))
    out = z.clone()
    out[..., 0] = sign * z[..., 0]
    out[..., 1] = sign * z[..., 1]
    return out


def smooth_map(z: torch.Tensor, slope: float) -> torch.Tensor:
    """Pair rotation of (z0, z1) by pi * tanh(slope * relu(-z2)). Preserving."""
    alpha = math.pi * torch.tanh(slope * torch.relu(-z[..., 2]))
    c, s = torch.cos(alpha), torch.sin(alpha)
    out = z.clone()
    out[..., 0] = c * z[..., 0] - s * z[..., 1]
    out[..., 1] = s * z[..., 0] + c * z[..., 1]
    return out


def reward_sign(a: torch.Tensor) -> torch.Tensor:
    return torch.sign(a[..., 2]) * a[..., 0]


def reward_sign_orth(a: torch.Tensor) -> torch.Tensor:
    """Sibling of the sign reward. The same step map makes this equal to z1."""
    return torch.sign(a[..., 2]) * a[..., 1]


def reward_product(a: torch.Tensor) -> torch.Tensor:
    return a[..., 2] * a[..., 0]


def reward_linear(a: torch.Tensor) -> torch.Tensor:
    return a[..., 0]


def reward_tanh_sign(x: torch.Tensor) -> torch.Tensor:
    """Reward on a frozen odd readout a=(tanh(x0), x2): sign(a1)*a0.

    The step map makes this equal to tanh(z0). The identity has gradient 0 at the origin.
    """
    return torch.sign(x[..., 2]) * torch.tanh(x[..., 0])


REWARDS = {"sign": reward_sign, "sign_orth": reward_sign_orth,
           "product": reward_product, "linear": reward_linear,
           "tanh_sign": reward_tanh_sign}


def eye_basis() -> torch.Tensor:
    return torch.eye(D, dtype=torch.float64)


def axis_basis(i: int) -> torch.Tensor:
    u = torch.zeros(D, 1, dtype=torch.float64)
    u[i, 0] = 1.0
    return u


def saddle_basis() -> torch.Tensor:
    """Orthonormal span of e0 and e2, the second-order axis of the sign reward."""
    u = torch.zeros(D, 2, dtype=torch.float64)
    u[0, 0] = 1.0
    u[2, 1] = 1.0
    return u


def analytic_value_grad(map_name: str, reward_name: str, m: torch.Tensor):
    """Population expected reward and its gradient in the mean m of z.

    Defined for the identity and the step map. Returns (J scalar tensor, g [3]).
    """
    m = m.to(dtype=torch.float64)
    m0, m1, m2 = m[0], m[1], m[2]
    if map_name == "identity" and reward_name == "sign":
        gap = 2.0 * Phi(m2) - 1.0
        J = m0 * gap
        g = torch.stack([gap, torch.zeros((), dtype=torch.float64), m0 * 2.0 * phi(m2)])
    elif map_name == "identity" and reward_name == "product":
        J = m0 * m2
        g = torch.stack([m2, torch.zeros((), dtype=torch.float64), m0])
    elif map_name == "identity" and reward_name == "linear":
        J = m0
        g = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
    elif map_name == "identity" and reward_name == "sign_orth":
        gap = 2.0 * Phi(m2) - 1.0
        J = m1 * gap
        g = torch.stack([torch.zeros((), dtype=torch.float64), gap, m1 * 2.0 * phi(m2)])
    elif map_name == "step" and reward_name == "sign":
        J = m0
        g = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
    elif map_name == "step" and reward_name == "sign_orth":
        J = m1
        g = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64)
    elif map_name == "step" and reward_name == "product":
        J = m0 * folded_mean(m2)
        g = torch.stack([
            folded_mean(m2),
            torch.zeros((), dtype=torch.float64),
            m0 * (2.0 * Phi(m2) - 1.0),
        ])
    elif map_name == "step" and reward_name == "linear":
        gap = 2.0 * Phi(m2) - 1.0
        J = m0 * gap
        g = torch.stack([gap, torch.zeros((), dtype=torch.float64), m0 * 2.0 * phi(m2)])
    else:
        raise KeyError((map_name, reward_name))
    return J, g


def kl_step(mu: torch.Tensor, g: torch.Tensor, delta: float, atol: float = 1e-12):
    """Move mu by latent KL exactly ``delta`` along g. A zero gradient spends nothing.

    For z ~ N(U mu, I) with orthonormal U, KL to a shifted mean is ||dmu||^2 / 2.
    """
    g = g.to(dtype=mu.dtype)
    nrm = torch.linalg.vector_norm(g)
    if float(nrm) <= atol:
        return mu, 0.0
    step = g * (math.sqrt(2.0 * delta) / float(nrm))
    return mu + step, float(delta)


def crossfit_score(eps: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    """Unbiased score grad E[r * eps] with an independent-half baseline.

    eps [N, D], r [N]. The baseline for each half is the other half's mean reward,
    so it is independent of that half's noise and does not bias the score.
    """
    n = r.shape[0]
    h = n // 2
    rc = torch.empty_like(r)
    rc[:h] = r[:h] - r[h:].mean()
    rc[h:] = r[h:] - r[:h].mean()
    return (eps * rc.unsqueeze(-1)).mean(0)


def sample_score(m, apply: Callable, reward: Callable, n: int, generator: torch.Generator):
    eps = torch.randn(n, D, generator=generator, dtype=torch.float64)
    z = eps + m.unsqueeze(0)
    r = reward(apply(z))
    return r.mean(), crossfit_score(eps, r)


def mean_from_mu(mu: torch.Tensor, U: torch.Tensor) -> torch.Tensor:
    return U @ mu


def kl_from_start(mu: torch.Tensor) -> float:
    return float(torch.dot(mu, mu) / 2.0)


def run_analytic(map_name: str, reward_name: str, U: torch.Tensor, mu0: torch.Tensor,
                 n_updates: int, delta: float, atol: float = 1e-12):
    """Exact natural-gradient steps. The Gaussian Fisher is I, so NG = dJ/dmu."""
    mu = mu0.to(dtype=torch.float64).clone()
    J = []
    kl = []
    spent = []
    j, _ = analytic_value_grad(map_name, reward_name, mean_from_mu(mu, U))
    J.append(float(j))
    kl.append(kl_from_start(mu))
    for _ in range(n_updates):
        _, g_full = analytic_value_grad(map_name, reward_name, mean_from_mu(mu, U))
        g = U.T @ g_full
        mu, step_kl = kl_step(mu, g, delta, atol=atol)
        j, _ = analytic_value_grad(map_name, reward_name, mean_from_mu(mu, U))
        J.append(float(j))
        kl.append(kl_from_start(mu))
        spent.append(step_kl)
    return {"J": J, "kl_from_start": kl, "step_kl": spent}


def run_sampled(map_name: str, reward_name: str, U: torch.Tensor, mu0: torch.Tensor,
                apply: Callable, n_updates: int, delta: float, batch: int, seed: int,
                eval_batch: int, atol: float = 1e-12, protocol: str = "stochastic"):
    """KL-target steps along a score estimate. ``protocol`` is only a label."""
    mu = mu0.to(dtype=torch.float64).clone()
    reward = REWARDS[reward_name]
    gen = torch.Generator().manual_seed(seed)
    J, kl, spent = [], [], []

    def value_at(mu_):
        m = mean_from_mu(mu_, U)
        if map_name in ("identity", "step"):
            return float(analytic_value_grad(map_name, reward_name, m)[0])
        v, _ = sample_score(m, apply, reward, eval_batch, gen)
        return float(v)

    J.append(value_at(mu))
    kl.append(kl_from_start(mu))
    for _ in range(n_updates):
        m = mean_from_mu(mu, U)
        _, g_full = sample_score(m, apply, reward, batch, gen)
        mu, step_kl = kl_step(mu, U.T @ g_full, delta, atol=atol)
        J.append(value_at(mu))
        kl.append(kl_from_start(mu))
        spent.append(step_kl)
    return {"J": J, "kl_from_start": kl, "step_kl": spent, "protocol": protocol}


def action_moments(apply: Callable, n: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(n, D, generator=g, dtype=torch.float64)
    a = apply(z)
    mean = a.mean(0)
    cov = ((a - mean).T @ (a - mean)) / (n - 1)
    return mean, cov
