"""You can only steer what you can predict.

A judge gives every candidate noise x in state s a score A(s, x), centred so that E_x A(s, x) = 0 under the frozen noise.  The controller draws x with
density proportional to exp(lam * A(s, x)) relative to the frozen noise.  Over an episode of the *frozen* policy let Z = sum_t A(s_t, x_t) and let y
be the outcome.  Z is a martingale, and to first order in lam

    gain  = lam * Cov(y, Z),       cost = lam^2 * Var(Z) / 2       (nats per episode),
    gain  = sqrt(2 * cost * Var(y) * R2),       R2 = Corr(y, Z)^2.

The best possible controller satisfies kl(J || p) <= cost, and kl(p + gain || p) ~ gain^2 / (2 p (1 - p)).  So R2, the share of the outcome's variance
that the judge explains, is the *efficiency* of the controller: the share of its nats that buys success.  Both sides come from recorded episodes.
"""
from __future__ import annotations

import numpy as np

from .limits import coin_kl


def episode_scores(A, row, n):
    """Z of every episode from the centred scores of its decisions."""
    return np.bincount(row, np.asarray(A, float), minlength=n)


def efficiency(y, Z, cluster=None, boots=1000, seed=0):
    """R2 = Corr(y, Z)^2 with an interval that resamples clusters (starts)."""
    y, Z = np.asarray(y, float), np.asarray(Z, float)
    c = np.arange(len(y)) if cluster is None else np.unique(cluster, return_inverse=True)[1]
    n = c.max() + 1
    M = np.stack([np.bincount(c, q, minlength=n) for q in (np.ones_like(y), y, Z, y * Z, Z * Z, y * y)])

    def f(w):
        m, sy, sz, syz, szz, syy = M @ w
        cov, vz, vy = syz / m - sy * sz / m ** 2, szz / m - (sz / m) ** 2, syy / m - (sy / m) ** 2
        return np.sign(cov) * cov ** 2 / (vz * vy + 1e-300)
    r = np.random.default_rng(seed)
    b = [f(r.multinomial(n, np.full(n, 1 / n)).astype(float)) for _ in range(boots)]
    return float(f(np.ones(n))), [float(q) for q in np.quantile(b, [.025, .975])]


def predicted(p, r2, cost):
    """Success at this cost if every nat works as well as the first one: solves kl(J || p) = r2 * cost for J >= p."""
    lo, hi = p, 1 - 1e-12
    target = max(r2, 0.0) * cost
    if coin_kl(hi, p) <= target:
        return 1.0
    for _ in range(80):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if coin_kl(m, p) < target else (lo, m)
    return float((lo + hi) / 2)


def predicted_score(mean, var, r2, cost):
    """The same for a real-valued score: gain^2 / (2 var) = r2 * cost."""
    return float(mean + np.sqrt(2 * max(r2, 0.0) * cost * var))


def replayed(y, logw):
    """Success of a controller from the frozen policy's episodes alone, by importance weights: ``logw`` [E] is the log density ratio of the
    controller's noise to the frozen noise, summed over the episode.  Returns the self-normalised estimate, its standard error, the effective number of
    episodes, and the cost E_controller[logw] in nats."""
    y, logw = np.asarray(y, float), np.asarray(logw, float)
    w = np.exp(logw - logw.max())
    w /= w.sum()
    J = float(w @ y)
    return J, float(np.sqrt((w ** 2 @ (y - J) ** 2))), float(1 / (w ** 2).sum()), float(w @ logw)
