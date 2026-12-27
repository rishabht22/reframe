"""Iterative noise steering with a Gaussian controller that learns from the rollouts of all iterations.

The controller maps fresh noise eps ~ N(0, I) to x = M(s) + exp(L(s)) eps.  It is a composition of small changes: a change (g, h) replaces eps by lam g(s) + exp(lam h(s) / sqrt 2) eps.  After every change
the steered policy is again a frozen policy that draws standard Gaussian noise, so the efficiency law applies to the next change.

Critic of a change: A(s, eps) = g(s) . eps + h(s) . (eps^2 - 1) / sqrt 2, the derivative of the log-density at lam = 0.  Its 2 D features have mean 0 and variance 1 and are uncorrelated.

Reuse of old rollouts: robot and frozen policy never change, so "noise x in state s leads to state s'" stays true.  A decision recorded under an earlier controller enters with the weight
p_now(x | s) / p_then(x | s).  This is a weight per decision, not per episode; since every change is small, it stays close to one.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import torch
from torch import nn

from .critic import SuccessCritic


@dataclasses.dataclass
class Settings:
    scale: bool = True                 # learn the noise scale, not only its mean
    reuse: bool = True                 # learn from the rollouts of all iterations, not only from the last one
    value_window: int = 2048           # the value function is fitted to the last iterations with at least so many rollouts
    ahead: int = 16                    # simulator steps between the two values whose difference is the advantage estimate
    clip: float = 10.0                 # largest weight of an old decision
    hidden: int = 128
    epochs: int = 4
    lr: float = 3e-4
    batch: int = 1024
    c: float = 10.0
    value_epochs: int = 6


class Steering:
    """Noise rule for ``run_episodes``."""
    timed = True

    def __init__(self, horizon):
        self.parts, self.horizon, self.gen, self.spent = [], horizon, None, 0.0

    def state(self, obs, t):
        o = self.gen.normalize_obs(torch.as_tensor(np.asarray(obs), dtype=torch.float32)).numpy()
        return np.c_[o, np.minimum(np.asarray(t) / self.horizon, 1.0) * 2 - 1].astype(np.float32)

    def add(self, M, L, part, S):
        """(M, L) after one more change."""
        net, lam = part
        g, h = change(net, S, M.shape[1])
        return M + np.exp(L) * lam * g, L + lam * h / np.sqrt(2)

    def moments(self, S, D):
        M, L = np.zeros((len(S), D), np.float32), np.zeros((len(S), D), np.float32)
        for p in self.parts:
            M, L = self.add(M, L, p, S)
        return M, L

    def __call__(self, obs, eps, first, t):
        M, L = self.moments(self.state(obs, t), eps.shape[1])
        self.spent += 0.5 * float((M ** 2 + np.exp(2 * L) - 1 - 2 * L).sum())
        return M + np.exp(L) * eps

    def __getstate__(self):
        return self.__dict__ | dict(gen=None)


@torch.no_grad()
def change(net, S, D, batch=65536):
    """(g, h) of a network; h is zero if the network only has a mean."""
    o = np.concatenate([net(torch.as_tensor(S[i:i + batch])).numpy() for i in range(0, len(S), batch)])
    return o[:, :D], (o[:, D:] if o.shape[1] > D else np.zeros((len(S), D), np.float32))


class Rollouts:
    """All recorded decisions.  ``tables``: one per iteration, as written by scripts/path.py, in the order of recording; "noise" is the noise that entered the policy, "fresh" the Gaussian noise before the controller."""

    def __init__(self, tables, state, horizon, he):
        T = tables
        n = np.cumsum([0] + [len(t["score"]) for t in T])
        self.iteration = np.concatenate([np.full(len(t["row"]), k) for k, t in enumerate(T)])
        self.row = np.concatenate([t["row"] + a for t, a in zip(T, n)])
        self.episodes, self.new, self.sizes = int(n[-1]), len(T) - 1, np.diff(n)
        self.score = np.concatenate([t["score"] for t in T]).astype(float)
        cat = lambda k: np.concatenate([t[k] for t in T])  # noqa: E731
        self.obs, self.x, self.eps, self.t, self.horizon = cat("obs"), cat("noise").astype(np.float32), cat("fresh").astype(np.float32), cat("step") * he, horizon
        self.S = state(self.obs, self.t)
        last = np.r_[np.flatnonzero(np.diff(self.row)), len(self.row) - 1]
        self.end = last[np.searchsorted(last, np.arange(len(self.row)))]
        self.unit = 1.0 if np.isin(self.score, (0, 1)).all() else float(self.score[: self.sizes[0]].std())
        r = (cat("reward") / self.unit).astype(np.float64)
        c = np.cumsum(r)
        self.y, self.before = (c[self.end] - c + r).astype(np.float32), c - r

    def current(self, steering, c: Settings):
        """Noise of every decision in the units of the current controller, and its weight."""
        D = self.x.shape[1]
        M, L = steering.moments(self.S, D)
        e = (self.x - M) / np.exp(L)
        new = self.iteration == self.new
        assert np.abs(e[new] - self.eps[new]).max() < 1e-2, "the last rollouts are not from the current controller"
        logw = 0.5 * (self.eps ** 2 - e ** 2).sum(1) + self.logs - L.sum(1)
        w = np.where(new, 1.0, np.exp(np.clip(logw, -20, np.log(c.clip)))).astype(np.float32)
        return e.astype(np.float32), w

    def behaviour(self, steerings):
        """Log-scale of the controller that recorded every decision, summed over the noise dimensions."""
        self.logs = np.zeros(len(self.row), np.float32)
        for k, st in enumerate(steerings):
            i = self.iteration == k
            self.logs[i] = st.moments(self.S[i], self.x.shape[1])[1].sum(1)


def features(e, scale):
    return np.concatenate([e, (e ** 2 - 1) / np.sqrt(2)], 1).astype(np.float32) if scale else e


def advantage(d: Rollouts, rows, c: Settings, he, seed):
    """Estimated value ``ahead`` steps later minus value now, for the decisions ``rows``; the value of a rollout is estimated by networks that did not see it."""
    k, need = d.new, c.value_window
    while need > 0 and k >= 0:
        need -= d.sizes[k]; k -= 1
    fit = rows[d.iteration[rows] > k]
    V = SuccessCritic(seed=seed).fit(d.obs[fit], d.t[fit], d.row[fit], d.y[fit], horizon=d.horizon, epochs=c.value_epochs)
    v = np.full(len(d.row), np.nan)
    v[rows] = V(d.obs[rows], d.t[rows], d.row[rows])               # rollouts outside the window were seen by no network
    j, r = rows + max(1, round(c.ahead / he)), d.y[rows].astype(float)
    alive = j <= d.end[rows]
    r[alive] = d.before[j[alive]] - d.before[rows[alive]] + v[j[alive]]
    return (r - v[rows]).astype(np.float32)


def fit(d: Rollouts, steering, c: Settings, he, seed, out=None):
    """Network of the next change.  ``out``: rollouts that must not be used, by index."""
    keep = np.ones(len(d.row), bool) if out is None else ~np.isin(d.row, out)
    if not c.reuse:
        keep &= d.iteration == d.new
    rows = np.flatnonzero(keep)
    e, w = d.current(steering, c)
    r = advantage(d, rows, c, he, seed)
    F, S, R = torch.as_tensor(features(e[rows], c.scale)), torch.as_tensor(d.S[rows]), torch.as_tensor(r * w[rows])
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(S.shape[1], c.hidden), nn.Tanh(), nn.Linear(c.hidden, c.hidden), nn.Tanh(), nn.Linear(c.hidden, F.shape[1]))
    nn.init.zeros_(net[-1].weight); nn.init.zeros_(net[-1].bias)
    opt, g = torch.optim.AdamW(net.parameters(), lr=c.lr, weight_decay=1e-2), np.random.default_rng(seed)
    for _ in range(c.epochs):
        p = torch.as_tensor(g.permutation(len(rows)))
        for i in range(0, len(p) - c.batch + 1, c.batch):
            b = p[i:i + c.batch]
            a = net(S[b])
            loss = (0.5 * (a ** 2).sum(1) - c.c * R[b] * (F[b] * a).sum(1)).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()


def scores(d: Rollouts, net, c: Settings, episodes):
    """Summed critic score of these rollouts of the current controller, and the variance of a score (both before scaling)."""
    i = np.flatnonzero(np.isin(d.row, episodes))
    g, h = change(net, d.S[i], d.x.shape[1])
    f = features(d.eps[i], True)
    a = (np.concatenate([g, h], 1) * f).sum(1)
    k = np.searchsorted(episodes, d.row[i])
    return np.bincount(k, a, minlength=len(episodes)), float(((g ** 2).sum(1) + (h ** 2).sum(1)).sum() / len(episodes))
