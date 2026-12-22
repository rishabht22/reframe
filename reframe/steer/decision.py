"""Decision share: in which manipulation phase do the pretrained policy's own noise draws decide the outcome?

The simulator is deterministic after the reset and the decoder is deterministic too, so the policy's Gaussian noise is the only
source of randomness in an episode. Let V(s_t) be the chance of success from state s_t under the pretrained policy. Along an
episode, V changes only because of the noise that was drawn, and its changes add up to the outcome:

    Y - V(s_0) = sum over decisions of (V(s_{t+1}) - V(s_t)),   with V(s_end) = Y.

Grouping the changes by the phase in which the decision was made splits the outcome variance that is caused by noise into one
part per phase. The part of phase p is Cov(Y - V(s_0), changes made in p). The parts sum to Var(Y - V(s_0)) for any V, so an
imperfect value estimate moves credit between phases but cannot create or remove it. V is fitted on other episodes than the ones
it scores (cross-fitting).
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .phases import N_PHASES


def fit_value(x, y, seed=0, hidden=64, epochs=12, lr=1e-3, weight_decay=1e-3, batch=512):
    """Success classifier P(Y = 1 | features). Returns a function of features."""
    g = torch.Generator().manual_seed(seed)
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(x.shape[1], hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.LayerNorm(hidden),
                            nn.ReLU(), nn.Linear(hidden, 1))
    x, y = torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(y, dtype=torch.float32)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    for _ in range(epochs):
        for idx in torch.randperm(len(x), generator=g).split(batch):
            loss = nn.functional.binary_cross_entropy_with_logits(net(x[idx]).squeeze(-1), y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()

    @torch.no_grad()
    def f(q):
        return torch.sigmoid(net(torch.as_tensor(q, dtype=torch.float32)).squeeze(-1)).numpy()
    return f


def value_changes(episodes: list, folds=5, seeds=3) -> list:
    """Cross-fitted changes of V for every decision. ``episodes``: dicts with ``x`` [T, d] decision features and ``y`` outcome."""
    n = len(episodes)
    fold = np.random.default_rng(0).permutation(n) % folds
    out, v0 = [None] * n, np.empty(n)
    for k in range(folds):
        tr = [e for e, f in zip(episodes, fold) if f != k]
        x, y = np.concatenate([e["x"] for e in tr]), np.concatenate([np.full(len(e["x"]), e["y"]) for e in tr])
        nets = [fit_value(x, y, seed=100 * k + s) for s in range(seeds)]
        for i in np.flatnonzero(fold == k):
            v = np.mean([f(episodes[i]["x"]) for f in nets], 0)
            out[i], v0[i] = np.diff(np.append(v, episodes[i]["y"])), v[0]
    return out, v0


def decision_share(phases: list, changes: list, y, v0) -> np.ndarray:
    """Fraction of the noise-caused outcome variance decided in each phase. ``phases`` and ``changes`` hold one array per episode."""
    G = np.stack([np.bincount(p, weights=d, minlength=N_PHASES) for p, d in zip(phases, changes)])
    r = np.asarray(y, float) - v0
    c = ((r - r.mean())[:, None] * (G - G.mean(0))).mean(0)
    return c / c.sum()


def bootstrap(phases, changes, y, v0, n=1000, seed=0) -> np.ndarray:
    """Episode bootstrap of the decision share, given the fitted values. [n, P]"""
    G = np.stack([np.bincount(p, weights=d, minlength=N_PHASES) for p, d in zip(phases, changes)])
    r, rng = np.asarray(y, float) - v0, np.random.default_rng(seed)
    out = []
    for _ in range(n):
        i = rng.integers(len(r), size=len(r))
        c = ((r[i] - r[i].mean())[:, None] * (G[i] - G[i].mean(0))).mean(0)
        out.append(c / c.sum())
    return np.array(out)
