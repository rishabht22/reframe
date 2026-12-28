"""Iterative noise steering by selection: the frozen policy proposes n action chunks, a critic decides which one the robot executes.

In every decision n noise vectors are drawn and decoded into n action chunks a_1, ..., a_n of the frozen policy.  Candidate i is executed with probability proportional to exp(Phi(s, a_i)).  Phi = 0 is the
frozen policy; every iteration adds lam_k Q_k(s, a) to Phi.  The robot therefore only executes actions that the pretrained policy itself proposes.

For the efficiency law the "noise" of a decision is the candidate set and the choice.  The critic of a change is A = Q - sum_i p_i Q(s, a_i) with the current probabilities p, which has mean zero exactly, and the
KL divergence of a change is known exactly for every candidate set.

Critic: Q(s, a, x) = q(s, a) + g(s) . x, a network on the action chunk plus a term that is linear in the noise x behind it.  Both start at zero.

Shifted proposals (``shift``): choosing among n candidates cannot change a decision by more than log n nats.  The term g(s) . x does not need candidates: a standard normal density times exp(G . x) is the normal
density with mean G.  So the proposals are drawn from N(G(s), I) with G = sum_k lam_k g_k, and Phi keeps only the sum of lam_k q_k.  For n -> infinity this is the same controller as without the shift.

Which advantage estimate is best (the factor of generalised advantage estimation) depends on the robot.  Several are tried, and the one with the highest cross-validated efficiency is used (scripts/iterate.py).

Reuse of old rollouts: Q is the expected change of the value after action a in state s.  Neither the robot nor the frozen policy changes, and Q does not depend on how a was chosen, so all recorded decisions are
valid training data without any weights.
"""
from __future__ import annotations

import copy
import dataclasses

import numpy as np
import torch
from torch import nn

from ..generators.fast import fast
from .iterate import window
from .value import Networks, gae, value


@dataclasses.dataclass
class Settings:
    candidates: int = 32
    shift: bool = False                # apply the linear part of the critic by moving the mean of the proposals
    linear: bool = False               # ablation: only the linear part g(s) . x is learned, so that with ``shift`` the controller only moves the mean of the noise
    reuse: bool = True                 # learn from the rollouts of all iterations, not only from the last one
    value_window: int = 2048           # the value function is fitted to the last iterations with at least so many rollouts
    value_steps: int = 1500
    value_knows: bool = False          # the value function learns from all rollouts and is told which controller made them (``controllers``); value_window is then not used
    gae: tuple = (0.5, 0.8, 0.95)      # factors to choose from
    mix: bool = False                  # no choice: every network of the ensemble learns from its own factor (as many networks as factors)
    choose: int = 4                    # the choice is made anew in the first iterations, from the efficiencies averaged over the iterations so far, and then kept
    members: int = 3                   # networks per critic, averaged
    hidden: int = 128
    epochs: int = 20
    most_steps: int = 2000             # limit on the gradient steps per network and iteration
    keep_critic: bool = True           # training goes on from the critic of the previous iteration
    batch: int = 512
    lr: float = 1e-3
    decay: float = 1e-2


class Critic(nn.Module):
    """An ensemble of critics Q(s, a, x) = q(s, a) + g(s) . x.  [B, .] or [n, B, .] -> [n, B]"""

    def __init__(self, n, ds, da, dx, hidden):
        super().__init__()
        self.q, self.g = Networks(n, ds + da, hidden, 1, zero=True), Networks(n, ds, hidden, dx, zero=True)

    def forward(self, S, a, x):
        return self.q(torch.cat([S, a], -1))[..., 0] + (self.g(S) * x).sum(-1)

    def candidates(self, w, S, a, x, linear=True):
        """Weighted sum over the ensemble for n candidates per state: S [m, ds], a [m, n, da], x [m, n, dx] -> [m, n]"""
        m, n, _ = a.shape
        q = w @ self.q(torch.cat([S.repeat_interleave(n, 0), a.reshape(m * n, -1)], -1))[..., 0]
        return q.view(m, n) + (torch.einsum("k,kmd,mnd->mn", w, self.g(S), x) if linear else 0.0)

    def extend(self, other):
        for a, b in ((self.q, other.q), (self.g, other.g)):
            for name in ("w", "b"):
                setattr(a, name, nn.ParameterList([nn.Parameter(torch.cat([u.data, v.data]), requires_grad=False) for u, v in zip(getattr(a, name), getattr(b, name))]))


class Selector:
    """Noise rule for ``run_episodes``."""
    timed = True
    shift, limit = False, 3.0          # limit: largest shift of one noise coordinate, in standard deviations
    spread = 1.0                       # standard deviation of the proposals; below one only when a finished controller is used

    def __init__(self, horizon, n, a_mean=None, a_std=None, shift=False):
        self.shift = shift
        self.horizon, self.n, self.a_mean, self.a_std, self.s_mean, self.s_std = horizon, n, a_mean, a_std, 0.0, 1.0
        self.nets, self.weights, self.gen, self.quick, self.spent, self.kept = None, np.zeros(0, np.float32), None, None, 0.0, None

    def state(self, obs, t):
        o = self.gen.normalize_obs(torch.as_tensor(np.asarray(obs), dtype=torch.float32)).numpy()
        S = np.c_[o, np.minimum(np.asarray(t) / self.horizon, 1.0) * 2 - 1]
        return np.clip((S - self.s_mean) / self.s_std, -10, 10).astype(np.float32)

    def standardise(self, obs, t, actions):
        """Means and standard deviations of the first rollouts, for the inputs of all networks."""
        S = self.state(obs, t)
        self.s_mean, self.s_std, self.a_mean, self.a_std = S.mean(0), S.std(0).clip(1e-2), actions.mean(0), actions.std(0).clip(1e-3)

    def actions(self, obs, x, batch=4096):
        if self.quick is None:
            self.quick = fast(self.gen)
        he = self.gen.spec.execute
        return np.concatenate([self.quick.decode(obs[i:i + batch], x[i:i + batch]).numpy()[:, :he].reshape(len(x[i:i + batch]), -1) for i in range(0, len(x), batch)]).astype(np.float32)

    @torch.no_grad()
    def phi(self, nets, weights, S, a, x, batch=1024, linear=True):
        """Weighted sum of the critics for every candidate, with or without their linear part.  S [m, .], a [m, n, .], x [m, n, .] -> [m, n]"""
        w, A = torch.as_tensor(weights), torch.as_tensor(((a - self.a_mean) / self.a_std).astype(np.float32))
        return torch.cat([nets.candidates(w, torch.as_tensor(S[i:i + batch]), A[i:i + batch], torch.as_tensor(x[i:i + batch]), linear) for i in range(0, len(S), batch)]).numpy()

    @torch.no_grad()
    def mean(self, S):
        """The mean G(s) of the proposals.  [m, .] -> [m, D], or 0."""
        if not self.shift or self.nets is None:
            return 0.0
        return torch.einsum("k,kmd->md", torch.as_tensor(self.weights), self.nets.g(torch.as_tensor(S))).numpy().clip(-self.limit, self.limit)

    def add(self, nets, lam, keep=1.0):
        """One more change: lam times the average of these critics.  ``keep``: factor for the weights of all earlier critics."""
        self.weights = self.weights * np.float32(keep)
        k = len(nets.q.w[0])
        if self.nets is None:
            self.nets = nets
        else:
            self.nets.extend(nets)
        self.weights = np.r_[self.weights, np.full(k, lam / k, np.float32)].astype(np.float32)

    def newest(self, n):
        """The critic of the last change (n members), or None."""
        if self.nets is None:
            return None
        c = copy.deepcopy(self.nets)
        for part in (c.q, c.g):
            for name in ("w", "b"):
                setattr(part, name, nn.ParameterList([nn.Parameter(u.data[-n:].clone()) for u in getattr(part, name)]))
        return c

    def candidates(self, eps, S):
        """The episode's own noise and n - 1 more vectors, all moved by G(s), and the uniform number for the choice; all follow from ``eps``, so a rollout can be repeated."""
        m, D = eps.shape
        w, u = np.empty((m, self.n, D), np.float32), np.empty(m)
        for j in range(m):
            g = np.random.default_rng(np.frombuffer(eps[j].astype(np.float32).tobytes(), np.uint32))
            w[j, 0], w[j, 1:], u[j] = eps[j], g.standard_normal((self.n - 1, D)), g.random()
        w *= self.spread
        G = self.mean(S)
        return (w + G[:, None] if np.ndim(G) else w), u

    def __call__(self, obs, eps, first, t):
        m, n = len(eps), self.n
        S = self.state(obs, t)
        w, u = self.candidates(eps, S)
        a = self.actions(np.repeat(obs, n, 0), w.reshape(m * n, -1)).reshape(m, n, -1)
        phi = np.zeros((m, n)) if self.nets is None else self.phi(self.nets, self.weights, S, a, w, linear=not self.shift)
        p = np.exp(phi - phi.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        i = np.minimum((np.cumsum(p, 1) < u[:, None]).sum(1), n - 1)
        self.spent += float((p * np.log(np.maximum(p, 1e-30) * n)).sum())
        G = self.mean(S)
        if np.ndim(G):
            self.spent += float((p * np.einsum("md,mnd->mn", G, w)).sum() - (G ** 2).sum() / 2)
        if self.kept is not None:
            a = a.astype(np.float16)
            for j in range(m):
                self.kept[eps[j].astype(np.float32).tobytes()] = (a[j], p[j].astype(np.float32), int(i[j]))
        return w[np.arange(m), i]

    def __getstate__(self):
        return self.__dict__ | dict(gen=None, quick=None, kept=None)


class Rollouts:
    """All recorded decisions, one table per iteration: obs, action, noise, reward, row, step, score."""

    def __init__(self, tables, selector, he):
        T, n = tables, np.cumsum([0] + [len(t["score"]) for t in tables])
        self.iteration = np.concatenate([np.full(len(t["row"]), k) for k, t in enumerate(T)])
        self.row = np.concatenate([t["row"] + a for t, a in zip(T, n)])
        self.episodes, self.new, self.sizes = int(n[-1]), len(T) - 1, np.diff(n)
        self.score = np.concatenate([t["score"] for t in T]).astype(float)
        cat = lambda k: np.concatenate([t[k] for t in T])  # noqa: E731
        self.obs, self.a, self.x, self.t = cat("obs"), cat("action").astype(np.float32), cat("noise").astype(np.float32), cat("step") * he
        self.S = selector.state(self.obs, self.t)
        last = np.r_[np.flatnonzero(np.diff(self.row)), len(self.row) - 1]
        self.end = last[np.searchsorted(last, np.arange(len(self.row)))]
        self.unit = 1.0 if np.isin(self.score, (0, 1)).all() else float(self.score[: self.sizes[0]].std())
        self.reward = (cat("reward") / self.unit).astype(np.float64)
        c = np.cumsum(self.reward)
        self.y = (c[self.end] - c + self.reward).astype(np.float32)


def values(d: Rollouts, c: Settings, seed, keep=None):
    """The value of every decision in ``keep`` under the newest controller; a rollout is valued by networks that were trained without it.

    Old rollouts were made by weaker controllers, so the same state had a lower value then.  With ``value_knows`` the networks get one more input, the mean score of the rollouts of the same iteration.  They learn from all rollouts
    how the value of a state depends on it, and are then asked for the value under the newest controller."""
    i = np.arange(len(d.row)) if keep is None else np.flatnonzero(keep)
    row = np.unique(d.row[i], return_inverse=True)[1]
    if not c.value_knows:
        return value(d.S[i], row, d.y[i], window(d, c.value_window)[i], steps=c.value_steps, seed=seed)
    m = np.array([d.score[a:a + n].mean() for a, n in zip(np.cumsum(np.r_[0, d.sizes[:-1]]), d.sizes)]) / d.unit
    made = lambda q: np.c_[d.S[i], q].astype(np.float32)  # noqa: E731
    return value(made(m[d.iteration[i]]), row, d.y[i], np.ones(len(i), bool), steps=c.value_steps, seed=seed, ask=made(np.full(len(i), m[-1])))


def fit(d: Rollouts, selector: Selector, c: Settings, seed, factors, out=None, init=None) -> list:
    """The critic of the next change, one for every factor of the advantage estimate, from all rollouts except those in ``out``.  ``init``: a critic to start from.  With ``c.mix``, one critic whose networks use different factors."""
    keep = np.ones(len(d.row), bool) if out is None else ~np.isin(d.row, out)
    if not c.reuse:
        keep &= d.iteration == d.new
    i = np.flatnonzero(keep)
    V = values(d, c, seed, keep)
    S, a, x, nets = torch.as_tensor(d.S[i]), torch.as_tensor(((d.a[i] - selector.a_mean) / selector.a_std).astype(np.float32)), torch.as_tensor(d.x[i]), []
    for f in [c.gae] if c.mix else [(f,) * c.members for f in factors]:
        assert len(f) == c.members
        r = np.stack([gae(V, d.reward[i], d.end[i] == i, v) for v in f])               # one row for every network
        T, g = torch.as_tensor(r / r.std()), np.random.default_rng(seed)
        torch.manual_seed(seed)
        net = Critic(c.members, S.shape[1], a.shape[1], x.shape[1], c.hidden) if init is None else copy.deepcopy(init).requires_grad_(True)
        opt = torch.optim.AdamW((net.g if c.linear else net).parameters(), lr=c.lr, weight_decay=c.decay)
        for _ in range(min(c.most_steps, c.epochs * len(i) // c.batch)):
            b = torch.as_tensor(g.integers(len(i), size=(c.members, c.batch)))
            loss = ((net(S[b], a[b], x[b]) - T.gather(1, b)) ** 2).mean(1).sum()
            opt.zero_grad(); loss.backward(); opt.step()
        net.scale = float(r.std())                                  # Q is learned in this unit
        nets.append(net.requires_grad_(False))
    return nets


def judged(net, selector, S, a, x, p):
    """The critic's value of every candidate, centred with the current probabilities.  S [m, .], a, x [m, n, .], p [m, n] -> [m, n]"""
    k = len(net.q.w[0])
    q = selector.phi(net, np.full(k, 1 / k, np.float32), S, a.astype(np.float32), x)
    return q - (p * q).sum(1, keepdims=True)


def cost(A, p, lam):
    """KL divergence of p_i exp(lam A_i) / Z from p, for every decision."""
    f = lam * A
    q = np.log(np.maximum(p.astype(np.float64), 1e-300)) + f
    top = q.max(1, keepdims=True)
    q = np.exp(q - top)
    z = q.sum(1, keepdims=True)
    return (q / z * (f - top - np.log(z))).sum(1)


@torch.no_grad()
def parts(net, selector, S, a, x, p):
    """The two parts of a new critic for the calculation of its cost: q(s, a) for every candidate, centred, and |g(s)|^2 / 2, the cost of the shift by g(s).

    The cost of the shift cannot be read from the candidates: once the selection prefers one candidate strongly, the others no longer show how far a shift moves the noise."""
    k = len(net.q.w[0])
    q = selector.phi(net, np.full(k, 1 / k, np.float32), S, a.astype(np.float32), x, linear=False)
    return q - (p * q).sum(1, keepdims=True), (net.g(torch.as_tensor(S)).mean(0) ** 2).sum(1).numpy() / 2


@torch.no_grad()
def pulled(net, selector, S, a, x, p, b):
    """The direction A - b Phi in the two parts of ``parts``: the critic in units of the score, minus b times the log-ratio of the current controller and the frozen policy.

    Every iteration maximises: expected gain by the critic - b' KL(new, current) - b KL(new, frozen).  The solution is log-ratio_new = (b' log-ratio + A) / (b' + b) = (1 - lam b) log-ratio + lam A with lam = 1 / (b' + b).
    So each nat of distance from the frozen policy has to bring at least b, and the critics of old iterations fade instead of adding up.  Instead of b', the size of the step is given, which determines lam."""
    k = len(net.q.w[0])
    q = net.scale * selector.phi(net, np.full(k, 1 / k, np.float32), S, a.astype(np.float32), x, linear=False)
    g = net.scale * net.g(torch.as_tensor(S)).mean(0).numpy()
    if selector.nets is not None:
        q = q - b * selector.phi(selector.nets, selector.weights, S, a.astype(np.float32), x, linear=False)
        g = g - b * selector.mean(S)
    return q - (p * q).sum(1, keepdims=True), (g ** 2).sum(1) / 2


@torch.no_grad()
def direction(net, selector, S, a, x, p, b):
    """A - b Phi for every candidate, both parts together and centred: the score whose efficiency tells what a step in this direction gains."""
    A = net.scale * judged(net, selector, S, a, x, p)
    if selector.nets is not None:
        G = selector.mean(S)
        A = A - b * (selector.phi(selector.nets, selector.weights, S, a.astype(np.float32), x, linear=False) + (0.0 if np.isscalar(G) else np.einsum("md,mnd->mn", G, x)))
    return A - (p * A).sum(1, keepdims=True)


def step_size(A, p, episodes, nats, shift=0.0):
    """lam at which a rollout costs ``nats`` on average.  ``shift``: |g|^2 / 2 of every decision, if the linear part is applied by moving the proposals; A is then the rest of the critic."""
    total = lambda lam: (cost(A, p, lam) + lam ** 2 * shift).sum() / episodes  # noqa: E731
    lo, hi = 0.0, 1.0
    while total(hi) < nats and hi < 1e6:
        lo, hi = hi, 2 * hi
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if total(mid) < nats else (lo, mid)
    return (lo + hi) / 2
