"""What a noise controller can reach, and what it must pay.

A start s0 has frozen success probability V.  A controller replaces the policy's noise N(0, I) by its own; its cost is the KL divergence of its noise
from the frozen noise, summed over the episode.  Success is a function of start and noise, so by the data processing inequality

    kl(J || V) <= cost                       for every start and every controller,   kl = KL between coins,

with equality for the frozen policy conditioned on the right mixture of success and failure.  In particular a start with V = 0 cannot be fixed at any
cost, and certain success costs at least -log V.  ``frontier`` is the best average success for an average cost per episode.
"""
from __future__ import annotations

import numpy as np


def coin_kl(j, v):
    j, v = np.asarray(j, float), np.asarray(v, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(j > 0, j * np.log(j / v), 0.0)
        b = np.where(j < 1, (1 - j) * np.log((1 - j) / (1 - v)), 0.0)
    return a + b


def tilt(v, lam):
    """Best response to a price 1/lam per nat: maximises J - kl(J || v) / lam, which gives odds(J) = odds(v) * exp(lam)."""
    v = np.asarray(v, float)
    return np.where(v <= 0, 0.0, v / (v + (1 - v) * np.exp(-lam)))


def frontier(v, costs):
    """Largest average success over starts with values ``v`` for each average cost (nats per episode)."""
    lam = np.concatenate([[0.0], np.geomspace(1e-3, 60, 4000)])
    J = np.array([tilt(v, l).mean() for l in lam])
    C = np.array([np.nan_to_num(coin_kl(tilt(v, l), v)).mean() for l in lam])
    return np.interp(costs, C, J)


def price_of_success(v):
    """Average cost of certain success over the starts that can be fixed, and the share of starts that can."""
    v = np.asarray(v, float)
    ok = v > 0
    return float(-np.log(v[ok]).mean()) if ok.any() else np.inf, float(ok.mean())
