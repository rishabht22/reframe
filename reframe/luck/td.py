"""Iterative noise steering with a bootstrapped critic.

The controller is the frozen policy, reweighted by the critics of all steps so far:

    density of the noise x in state s  =  N(x; 0, I) exp(L(s, pi(s, x))) / Z(s),        L = sum_k w_k Q_k .

It acts by importance resampling: 32 proposals x_i ~ N(G(s), I), executed with probability ~ exp(L(s, a_i) - G(s) . x_i).  G(s) only says where to propose.  It is a network that has learned the average noise which the controller chooses, so
that a controller far away from the frozen policy still finds good candidates.  An error of G makes the proposals less useful but does not change the density above.

The critic Q(s, a) is trained by temporal differences on the rollouts of all iterations.  The next action is drawn from the newest controller among the recorded candidates of the next state, with weights that make up for the controller
that proposed them.  So old rollouts teach the value of acting as the newest controller does.
"""
import copy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .select import Selector
from .value import Networks


@dataclass
class Settings:
    candidates: int = 32
    members: int = 3                   # networks of the critic, averaged
    hidden: int = 256
    steps: int = 20000                 # gradient steps per iteration, half of them before the efficiency is measured
    batch: int = 256
    lr: float = 3e-4
    rate: float = 0.005                # of the slowly following copy
    discount: float = 0.99             # per four simulator steps
    trace: float = 0.95                # factor of the advantage estimate that measures the efficiency, per four simulator steps
    norm: bool = False                 # layer normalisation in the critic
    lowest: bool = False               # target from the lowest of all networks instead of from the same network
    reach: tuple = (1,)                # decisions until the target uses the critic itself, one number for all networks or one for each
    returns: int = 0                   # gradient steps at the very beginning in which the target is the score still to come, without bootstrapping
    mean_hidden: int = 128
    mean_steps: int = 2000
    value_steps: int = 1500            # value function for the measurement (select.values)
    value_knows: bool = True


def probabilities(logs):
    """[m, n] log-weights -> probabilities"""
    p = np.exp(logs - logs.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


class Controller(Selector):
    """Noise rule for ``run_episodes``."""

    def __init__(self, horizon, n):
        super().__init__(horizon, n, shift=True)
        self.center = None

    @torch.no_grad()
    def level(self, S, a, batch=1024):
        """L(s, a) for every candidate.  S [m, .], a [m, n, .] -> [m, n]"""
        if self.nets is None:
            return np.zeros(a.shape[:2], np.float32)
        return evaluate(self.nets, torch.as_tensor(self.weights), S, ((a - self.a_mean) / self.a_std).astype(np.float32), batch)

    @torch.no_grad()
    def mean(self, S):
        return 0.0 if self.center is None else self.center(torch.as_tensor(S))[0].numpy().clip(-self.limit, self.limit)

    def phi(self, nets, weights, S, a, x, batch=1024, linear=True):
        """Log-weights of the proposals ``x``, which were drawn around the mean."""
        G = self.mean(S)
        return self.level(S, a, batch) - (0.0 if np.isscalar(G) else np.einsum("md,mnd->mn", G, x))

    def step(self, nets, lam, keep, center):
        """L <- keep L + lam Q, Q the average of ``nets``."""
        k = len(nets.w[0])
        self.weights = np.r_[self.weights * np.float32(keep), np.full(k, lam / k, np.float32)].astype(np.float32)
        nets = copy.deepcopy(nets).requires_grad_(False)
        if self.nets is not None:
            for name in ("w", "b"):
                setattr(nets, name, nn.ParameterList([nn.Parameter(torch.cat([u.data, v.data]), requires_grad=False) for u, v in zip(getattr(self.nets, name), getattr(nets, name))]))
        self.nets, self.center = nets, None if center is None else copy.deepcopy(center).requires_grad_(False)


@torch.no_grad()
def evaluate(nets, w, S, a, batch=1024):
    """Weighted sum of the networks ``nets`` for every candidate; ``a`` [m, n, .] is standardised."""
    n, out = a.shape[1], []
    for i in range(0, len(S), batch):
        s, c = torch.as_tensor(S[i:i + batch]), torch.as_tensor(a[i:i + batch], dtype=torch.float32)
        out.append((w @ nets(torch.cat([s.repeat_interleave(n, 0), c.reshape(len(s) * n, -1)], -1))[..., 0]).view(len(s), n))
    return torch.cat(out).numpy()


class Critics(Networks):
    """``Networks`` with layer normalisation before the activation."""

    def forward(self, x):
        x = x.expand(len(self.w[0]), *x.shape) if x.dim() == 2 else x
        for i, (w, b) in enumerate(zip(self.w, self.b)):
            x = torch.baddbmm(b, x, w)
            x = self.act(nn.functional.layer_norm(x, x.shape[-1:])) if i < 2 else x
        return x


class TD:
    """The critic.  It is trained further in every iteration."""

    def __init__(self, inputs, c: Settings, execute, seed=0):
        torch.manual_seed(seed)
        self.net = (Critics if c.norm else Networks)(c.members, inputs, c.hidden)
        self.slow = copy.deepcopy(self.net).requires_grad_(False)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=c.lr)
        self.discount, self.rate, self.batch, self.g = c.discount ** (execute / 4), c.rate, c.batch, np.random.default_rng(seed)
        self.lowest = c.lowest
        self.reach, self.returns = np.broadcast_to(np.array(c.reach), c.members)[:, None], c.returns

    def train(self, steps, S, a, reward, last, cand, weights):
        """S [N, .], a [N, .] the executed actions, cand [N, n, .] the candidates and ``weights`` [N, n], their cumulative probabilities under the controller whose value is learned.  The next decision of row i is row i + 1 unless ``last`` [N]."""
        m, N, still = len(self.net.w[0]), len(S), np.zeros(len(S) + 1)
        for i in range(N - 1, -1, -1):                              # discounted score still to come
            still[i] = reward[i] + (0.0 if last[i] else self.discount * still[i + 1])
        ends = np.flatnonzero(last)
        end = ends[np.minimum(np.searchsorted(ends, np.arange(N)), len(ends) - 1)]
        S, a, cand = (torch.as_tensor(v) for v in (S, a, cand))
        for _ in range(steps):
            i = self.g.integers(N, size=(m, self.batch))
            if self.returns > 0:
                self.returns -= 1
                y = torch.as_tensor(still[i].astype(np.float32))
            else:
                j = i + self.reach                                  # the decision after the ``reach`` next ones, if the rollout is still going on
                go = j <= end[i]
                j = np.minimum(j, N - 1)
                f = self.discount ** self.reach * go
                k = np.minimum((weights[j] < self.g.random((m, self.batch, 1))).sum(-1), cand.shape[1] - 1)
                with torch.no_grad():
                    ask = torch.cat([S[j], cand[j, k].float()], -1)
                    later = self.slow(ask.view(1, m * self.batch, -1).expand(m, -1, -1))[..., 0].amin(0).view(m, -1) if self.lowest else self.slow(ask)[..., 0]
                    y = torch.as_tensor((still[i] - f * still[j]).astype(np.float32)) + torch.as_tensor(f.astype(np.float32)) * later
            loss = ((self.net(torch.cat([S[i], a[i]], -1))[..., 0] - y) ** 2).mean(1).sum()
            self.opt.zero_grad(); loss.backward(); self.opt.step()
            with torch.no_grad():
                for u, v in zip(self.slow.parameters(), self.net.parameters()):
                    u.lerp_(v, self.rate)

    def score(self, S, cand):
        m = len(self.net.w[0])
        return evaluate(self.net, torch.full((m,), 1 / m), S, cand)


def fit_mean(center, S, target, c: Settings, seed=0, batch=512, lr=1e-3):
    """The network G: regression on the average noise that the controller chooses, ``target`` [N, D].  Training goes on from ``center`` if there is one."""
    torch.manual_seed(seed)
    g = np.random.default_rng(seed)
    net = Networks(1, S.shape[1], c.mean_hidden, target.shape[1], zero=True) if center is None else copy.deepcopy(center).requires_grad_(True)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    S, T = torch.as_tensor(S), torch.as_tensor(target)
    for _ in range(c.mean_steps):
        i = torch.as_tensor(g.integers(len(S), size=batch))
        loss = ((net(S[i])[0] - T[i]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return net.requires_grad_(False)
