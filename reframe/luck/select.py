"""Iterative noise steering by selection: the frozen policy proposes n action chunks, a critic decides which one the robot executes.

In every decision n noise vectors are drawn and decoded into n action chunks a_1, ..., a_n of the frozen policy.  Candidate i is executed with probability proportional to exp(Phi(s, a_i)).  Phi = 0 is the
frozen policy; every iteration adds lam_k Q_k(s, a) to Phi.  The robot therefore only executes actions that the pretrained policy itself proposes.

For the efficiency law the "noise" of a decision is the candidate set and the choice.  The critic of a change is A = Q - sum_i p_i Q(s, a_i) with the current probabilities p, which has mean zero exactly, and the
KL divergence of a change is known exactly for every candidate set.

Reuse of old rollouts: Q(s, a) is the expected change of the value after action a in state s.  Neither the robot nor the frozen policy changes, and Q does not depend on how a was chosen, so all recorded decisions are
valid training data without any weights.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import torch
from torch import nn

from .critic import SuccessCritic


@dataclasses.dataclass
class Settings:
    candidates: int = 32
    ahead: int = 16                    # simulator steps between the two values whose difference is the target of the critic
    value_window: int = 2048           # the value function is fitted to the last iterations with at least so many rollouts
    value_epochs: int = 6
    members: int = 3                   # networks per critic, averaged
    hidden: int = 128
    epochs: int = 5
    most_steps: int = 2000             # limit on the gradient steps per network
    batch: int = 512
    lr: float = 1e-3
    decay: float = 1e-2


class Networks(nn.Module):
    """Many small networks [B, d] -> [n, B] evaluated together."""

    def __init__(self, n, d, h):
        super().__init__()
        s = [d, h, h, 1]
        self.w = nn.ParameterList([nn.Parameter(torch.empty(n, a, b).uniform_(-1, 1) / a ** 0.5) for a, b in zip(s[:-1], s[1:])])
        self.b = nn.ParameterList([nn.Parameter(torch.empty(n, 1, b).uniform_(-1, 1) / a ** 0.5) for a, b in zip(s[:-1], s[1:])])

    def forward(self, x):                                        # [B, d] for all, or [n, B, d] for each network its own
        x = x.expand(len(self.w[0]), *x.shape) if x.dim() == 2 else x
        for i, (w, b) in enumerate(zip(self.w, self.b)):
            x = torch.baddbmm(b, x, w)
            x = nn.functional.silu(x) if i < 2 else x
        return x[..., 0]


class Selector:
    """Noise rule for ``run_episodes``."""
    timed = True

    def __init__(self, horizon, n, a_mean=None, a_std=None):
        self.horizon, self.n, self.a_mean, self.a_std = horizon, n, a_mean, a_std
        self.nets, self.weights, self.gen, self.spent, self.kept = None, np.zeros(0, np.float32), None, 0.0, None

    def state(self, obs, t):
        o = self.gen.normalize_obs(torch.as_tensor(np.asarray(obs), dtype=torch.float32)).numpy()
        return np.c_[o, np.minimum(np.asarray(t) / self.horizon, 1.0) * 2 - 1].astype(np.float32)

    def actions(self, obs, x, batch=4096):
        he = self.gen.spec.execute
        return np.concatenate([self.gen.decode(obs[i:i + batch], x[i:i + batch]).numpy()[:, :he].reshape(len(x[i:i + batch]), -1) for i in range(0, len(x), batch)]).astype(np.float32)

    def inputs(self, S, a):
        return np.c_[S, (a - self.a_mean) / self.a_std].astype(np.float32)

    @torch.no_grad()
    def logit(self, S, a, batch=32768):
        """Phi [B] for states [B, .] and actions [B, .]."""
        if self.nets is None:
            return np.zeros(len(S), np.float32)
        X, w = torch.as_tensor(self.inputs(S, a)), torch.as_tensor(self.weights)
        return torch.cat([w @ self.nets(X[i:i + batch]) for i in range(0, len(X), batch)]).numpy()

    def add(self, nets, lam):
        """One more change: lam times the average of these networks."""
        k = len(nets.w[0])
        if self.nets is None:
            self.nets = nets
        else:
            for name in ("w", "b"):
                old, new = getattr(self.nets, name), getattr(nets, name)
                setattr(self.nets, name, nn.ParameterList([nn.Parameter(torch.cat([a.data, b.data])) for a, b in zip(old, new)]))
        self.weights = np.r_[self.weights, np.full(k, lam / k, np.float32)].astype(np.float32)

    def candidates(self, obs, eps):
        """The episode's own noise and n - 1 more vectors, and the uniform number for the choice; all follow from ``eps``, so a rollout can be repeated."""
        m, D = eps.shape
        w, u = np.empty((m, self.n, D), np.float32), np.empty(m)
        for j in range(m):
            g = np.random.default_rng(np.frombuffer(eps[j].astype(np.float32).tobytes(), np.uint32))
            w[j, 0], w[j, 1:], u[j] = eps[j], g.standard_normal((self.n - 1, D)), g.random()
        return w, u

    def __call__(self, obs, eps, first, t):
        m, n = len(eps), self.n
        w, u = self.candidates(obs, eps)
        a = self.actions(np.repeat(obs, n, 0), w.reshape(m * n, -1))
        phi = self.logit(np.repeat(self.state(obs, t), n, 0), a).reshape(m, n)
        p = np.exp(phi - phi.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        i = np.minimum((np.cumsum(p, 1) < u[:, None]).sum(1), n - 1)
        self.spent += float((p * np.log(np.maximum(p, 1e-30) * n)).sum())
        if self.kept is not None:
            a = a.reshape(m, n, -1).astype(np.float16)
            for j in range(m):
                self.kept[eps[j].astype(np.float32).tobytes()] = (a[j], p[j].astype(np.float32), int(i[j]))
        return w[np.arange(m), i]

    def __getstate__(self):
        return self.__dict__ | dict(gen=None, kept=None)


class Rollouts:
    """All recorded decisions, one table per iteration: obs, action, reward, row, step, score."""

    def __init__(self, tables, selector, he):
        T, n = tables, np.cumsum([0] + [len(t["score"]) for t in tables])
        self.iteration = np.concatenate([np.full(len(t["row"]), k) for k, t in enumerate(T)])
        self.row = np.concatenate([t["row"] + a for t, a in zip(T, n)])
        self.episodes, self.new, self.sizes = int(n[-1]), len(T) - 1, np.diff(n)
        self.score = np.concatenate([t["score"] for t in T]).astype(float)
        cat = lambda k: np.concatenate([t[k] for t in T])  # noqa: E731
        self.obs, self.a, self.t, self.horizon = cat("obs"), cat("action").astype(np.float32), cat("step") * he, selector.horizon
        self.S = selector.state(self.obs, self.t)
        last = np.r_[np.flatnonzero(np.diff(self.row)), len(self.row) - 1]
        self.end = last[np.searchsorted(last, np.arange(len(self.row)))]
        self.unit = 1.0 if np.isin(self.score, (0, 1)).all() else float(self.score[: self.sizes[0]].std())
        r = (cat("reward") / self.unit).astype(np.float64)
        c = np.cumsum(r)
        self.y, self.before = (c[self.end] - c + r).astype(np.float32), c - r


def advantage(d: Rollouts, rows, c: Settings, he, seed):
    """Estimated value ``ahead`` steps later minus value now, for the decisions ``rows``; the value of a rollout is estimated by networks that did not see it."""
    k, need = d.new, c.value_window
    while need > 0 and k >= 0:
        need -= d.sizes[k]; k -= 1
    fit = rows[d.iteration[rows] > k]
    V = SuccessCritic(seed=seed).fit(d.obs[fit], d.t[fit], d.row[fit], d.y[fit], horizon=d.horizon, epochs=c.value_epochs)
    v = np.full(len(d.row), np.nan)
    v[rows] = V(d.obs[rows], d.t[rows], d.row[rows])
    j, r = rows + max(1, round(c.ahead / he)), d.y[rows].astype(float)
    alive = j <= d.end[rows]
    r[alive] = d.before[j[alive]] - d.before[rows[alive]] + v[j[alive]]
    return (r - v[rows]).astype(np.float32)


def fit(d: Rollouts, selector: Selector, c: Settings, he, seed, out=None) -> Networks:
    """The critic of the next change, from all rollouts except those in ``out``."""
    rows = np.arange(len(d.row)) if out is None else np.flatnonzero(~np.isin(d.row, out))
    r = advantage(d, rows, c, he, seed)
    X, T = torch.as_tensor(selector.inputs(d.S[rows], d.a[rows])), torch.as_tensor(r / r.std())
    torch.manual_seed(seed)
    net, g = Networks(c.members, X.shape[1], c.hidden), np.random.default_rng(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=c.lr, weight_decay=c.decay)
    steps = min(c.most_steps, c.epochs * (len(rows) // c.batch))
    for k in range(steps):
        if k % (len(rows) // c.batch) == 0:                      # every network sees the data in its own order
            order = torch.as_tensor(np.stack([g.permutation(len(rows)) for _ in range(c.members)]))
            i = 0
        b = order[:, i:i + c.batch]; i += c.batch
        loss = ((net(X[b]) - T[b]) ** 2).mean(1).sum()
        opt.zero_grad(); loss.backward(); opt.step()
    return net.eval().requires_grad_(False)


@torch.no_grad()
def judged(net, selector, S, a, p, batch=512):
    """Q of every candidate, centred with the current probabilities.  S [m, .], a [m, n, .], p [m, n] -> A [m, n]"""
    m, n = p.shape
    q = np.concatenate([net(torch.as_tensor(selector.inputs(np.repeat(S[i:i + batch], n, 0), a[i:i + batch].reshape(-1, a.shape[2]).astype(np.float32)))).mean(0).view(-1, n).numpy() for i in range(0, m, batch)])
    return q - (p * q).sum(1, keepdims=True)


def cost(A, p, lam):
    """KL divergence of p_i exp(lam A_i) / Z from p, for every decision."""
    f = lam * A
    f = f - f.max(1, keepdims=True)
    q = p * np.exp(f)
    z = q.sum(1, keepdims=True)
    q = q / z
    return (q * (f - np.log(z))).sum(1)


def step_size(A, p, episodes, nats):
    """lam at which a rollout costs ``nats`` on average."""
    lo, hi = 0.0, 1.0
    while cost(A, p, hi).sum() / episodes < nats and hi < 1e6:
        lo, hi = hi, 2 * hi
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if cost(A, p, mid).sum() / episodes < nats else (lo, mid)
    return (lo + hi) / 2
