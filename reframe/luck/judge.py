"""One-shot controllers: everything is learned from recorded episodes of the frozen policy, nothing from new ones.

``Judge``: A(s, z) = how much better than average the outcome is after candidate z in state s, where z is the action chunk or the noise that
produced it.  Fitted to the residual of ``Logs`` by least squares.  A controller draws n noise vectors and keeps one of them.
``Shift``: a noise controller mu(s), fitted to the same data by maximising the first-order gain E[residual x . mu(s)] - |mu(s)|^2 / (2 c).
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


def _net(i, o, h=256):
    return nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, o))


class _Constant(nn.Module):
    def __init__(self, g):
        super().__init__()
        self.g = nn.Parameter(torch.as_tensor(g), requires_grad=False)

    def forward(self, S):
        return self.g.expand(len(S), -1)


class Logs:
    """Recorded decisions of the frozen policy.  ``residual(rows)`` is what the controllers are fitted to."""

    def __init__(self, gen, d, seed=0):
        self.gen, he = gen, gen.spec.execute
        self.t, self.row, self.obs, self.seed = d["step"] * he, d["row"], d["obs"], seed
        self.horizon = int(self.t.max() + he)
        self.start = d["start"][d["row"]]
        last = np.r_[np.flatnonzero(np.diff(self.row)), len(self.row) - 1]
        self.end = last[np.searchsorted(last, np.arange(len(self.row)))]             # index of the last decision of the same episode
        # score of every decision, in units of the standard deviation of the episode score; for yes/no tasks the whole score comes at the end
        if "reward" in d:
            score = np.asarray(d["score"], float)
            self.unit = 1.0 if np.isin(score, (0, 1)).all() else float(score.std())
            self.reward = (d["reward"] / self.unit).astype(np.float64)
        else:
            self.unit, self.reward = 1.0, np.zeros(len(self.row))
            self.reward[last] = d["success"][d["row"][last]]
        c = np.cumsum(self.reward)
        self.y = (c[self.end] - c + self.reward).astype(np.float32)                   # score still to come, this decision included
        self.before = c - self.reward                                                 # score so far, up to a constant per episode
        self.x = d["noise"].reshape(len(self.y), -1).astype(np.float32)
        self.S = self.state(d["obs"], self.t)
        self.a = self.actions(d["obs"], self.x)
        self.a_mean, self.a_std = self.a.mean(0), self.a.std(0).clip(1e-3)

    def residual(self, rows=None, later: int | None = 4, epochs: int = 6):
        """How much better the episode looks ``later`` decisions after this one than before it: score collected in between + V(s_later) - V(s).  The
        actual score replaces V(s_later) if the episode has ended, or always with ``later`` None.  V is learned from the starts in ``rows`` only, and a start is judged
        by critics that did not see it, so nothing about other starts leaks in.  Returns an array over all decisions, NaN outside ``rows``."""
        from .critic import SuccessCritic
        rows = np.arange(len(self.y)) if rows is None else rows
        g = np.unique(self.start[rows], return_inverse=True)[1]
        V, out = np.full(len(self.y), np.nan), np.full(len(self.y), np.nan, np.float32)
        V[rows] = SuccessCritic(seed=self.seed).fit(self.obs[rows], self.t[rows], g, self.y[rows], horizon=self.horizon, epochs=epochs)(self.obs[rows], self.t[rows], g)
        nxt = self.y[rows].astype(float)
        if later is not None:
            j = rows + later
            alive = j <= self.end[rows]
            nxt[alive] = self.before[j[alive]] - self.before[rows[alive]] + V[j[alive]]
        out[rows] = nxt - V[rows]
        return out

    def state(self, obs, t):
        o = self.gen.normalize_obs(torch.as_tensor(np.asarray(obs), dtype=torch.float32)).numpy()
        return np.c_[o, np.minimum(np.asarray(t) / self.horizon, 1.0) * 2 - 1].astype(np.float32)

    def actions(self, obs, w, batch=4096):
        return np.concatenate([self.gen.decode(obs[i:i + batch], w[i:i + batch]).numpy()[:, :self.gen.spec.execute].reshape(len(obs[i:i + batch]), -1)
                               for i in range(0, len(obs), batch)]).astype(np.float32)


class Judge:
    def __init__(self, logs: Logs, on: str, r, rows=None, members=3, epochs=5, lr=1e-3, decay=1e-2, batch=512, seed=0):
        assert on in ("action", "noise")
        self.logs, self.on, self.nets = logs, on, []
        rows = np.arange(len(logs.y)) if rows is None else rows
        X = torch.as_tensor(np.c_[logs.S, self._z(logs.a if on == "action" else logs.x)])
        r = torch.as_tensor(r)
        for m in range(members):
            torch.manual_seed(1000 * seed + m)
            g = np.random.default_rng(1000 * seed + m)
            net = _net(X.shape[1], 1)
            opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=decay)
            for _ in range(epochs):
                p = g.permutation(rows)
                for i in range(0, len(p) - batch + 1, batch):
                    b = p[i:i + batch]
                    loss = ((net(X[b]).squeeze(1) - r[b]) ** 2).mean()
                    opt.zero_grad(); loss.backward(); opt.step()
            self.nets.append(net.eval())

    def _z(self, z):
        return ((z - self.logs.a_mean) / self.logs.a_std if self.on == "action" else z).astype(np.float32)

    @torch.no_grad()
    def __call__(self, S, z):
        """S [m, ds + 1], z [m, n, .] -> scores [m, n]."""
        m, n = z.shape[:2]
        X = torch.as_tensor(np.concatenate([np.repeat(S, n, 0), self._z(z.reshape(m * n, -1))], 1))
        return torch.stack([net(X).squeeze(1) for net in self.nets]).mean(0).view(m, n).numpy()

    def chooser(self, n: int, rng, tilt: float = np.inf):
        """Noise rule for ``run_episodes``: among n candidates (the first is the episode's own noise) keep the best, or draw one with probability
        proportional to exp(tilt * score).  ``spent`` adds up log n - entropy of the choice, an estimate of the KL cost that log n bounds."""
        L = self.logs

        def rule(obs, eps, first, t):
            m, D = eps.shape
            w = np.concatenate([eps[:, None], rng.standard_normal((m, n - 1, D)).astype(np.float32)], 1)
            z = w if self.on == "noise" else L.actions(np.repeat(obs, n, 0), w.reshape(m * n, D)).reshape(m, n, -1)
            q = self(L.state(obs, t), z)
            if np.isinf(tilt):
                i = q.argmax(1); rule.spent += m * (np.log(n) - (n - 1) / n)
            else:
                p = np.exp(tilt * (q - q.max(1, keepdims=True))); p /= p.sum(1, keepdims=True)
                i = np.array([rng.choice(n, p=pi) for pi in p]); rule.spent += float((p * np.log(np.maximum(p, 1e-30) * n)).sum())
            return w[np.arange(m), i]
        rule.spent, rule.timed = 0.0, True
        return rule


class Shift:
    def __init__(self, logs: Logs, r, rows=None, epochs=4, lr=3e-4, c=10.0, batch=1024, seed=0, U=None):
        """``U`` [D, k] restricts the shift to these directions."""
        torch.manual_seed(seed)
        self.U = np.eye(logs.x.shape[1], dtype=np.float32) if U is None else np.asarray(U, dtype=np.float32)
        g, D = np.random.default_rng(seed), self.U.shape[1]
        rows = np.arange(len(logs.y)) if rows is None else rows
        self.logs, self.net = logs, nn.Sequential(nn.Linear(logs.S.shape[1], 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, D))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
        opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=1e-2)
        S, x, r = torch.as_tensor(logs.S), torch.as_tensor(logs.x @ self.U), torch.as_tensor(r)
        for _ in range(epochs):
            p = g.permutation(rows)
            for i in range(0, len(p) - batch + 1, batch):
                b = p[i:i + batch]
                mu = self.net(S[b])
                loss = (0.5 * (mu ** 2).sum(1) - c * r[b] * (x[b] * mu).sum(1)).mean()
                opt.zero_grad(); loss.backward(); opt.step()
        self.size = float((self(logs.S) ** 2).sum(1).mean() ** 0.5)

    @classmethod
    def constant(cls, logs, r, rows):
        """The same shift in every state."""
        m = cls.__new__(cls)
        g = (np.asarray(r)[rows, None] * logs.x[rows]).mean(0).astype(np.float32)
        m.logs, m.net, m.U, m.size = logs, _Constant(g), np.eye(len(g), dtype=np.float32), float(np.linalg.norm(g))
        return m

    @torch.no_grad()
    def __call__(self, S):
        return self.net(torch.as_tensor(S)).numpy() @ self.U.T

    def rule(self, size: float):
        """The fitted shift, rescaled to root-mean-square length ``size`` on the frozen policy's states; costs |mu|^2 / 2 per decision."""
        def rule(obs, eps, first, t):
            mu = self(self.logs.state(obs, t)) * size / self.size
            rule.spent += float(0.5 * (mu ** 2).sum())
            return eps + mu
        rule.spent, rule.timed = 0.0, True
        return rule
