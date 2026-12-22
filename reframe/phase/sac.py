"""Soft actor-critic in steering coordinates (Haarnoja et al., arXiv 1812.05905), small enough for one CPU core.

The learner never sees which steering interface is used: it maps features of the state to a vector z in [-1, 1]^k.
Discounts are stored per transition because an action chunk can end early.
"""
from __future__ import annotations

import copy
import math

import torch
from torch import nn
from torch.nn import functional as F


class EnsembleMLP(nn.Module):
    """``n`` independent MLPs with layer normalisation, evaluated together.  Input [B, d] -> output [n, B, out]."""

    def __init__(self, n, d, hidden, layers, out, layer_norm=True):
        super().__init__()
        sizes = [d] + [hidden] * layers + [out]
        self.w = nn.ParameterList([nn.Parameter(torch.empty(n, a, b)) for a, b in zip(sizes[:-1], sizes[1:])])
        self.b = nn.ParameterList([nn.Parameter(torch.zeros(n, 1, b)) for b in sizes[1:]])
        for w in self.w:                                                  # the default initialisation of nn.Linear
            nn.init.uniform_(w, -1 / math.sqrt(w.shape[1]), 1 / math.sqrt(w.shape[1]))
        self.layer_norm = layer_norm

    def forward(self, x):
        x = x.expand(self.w[0].shape[0], *x.shape)
        for i, (w, b) in enumerate(zip(self.w, self.b)):
            x = torch.baddbmm(b, x, w)
            if i < len(self.w) - 1:
                x = F.relu(F.layer_norm(x, x.shape[-1:]) if self.layer_norm else x)
        return x


class Actor(nn.Module):
    """tanh-Gaussian policy over z in [-1, 1]^k."""

    def __init__(self, d, k, hidden, layers):
        super().__init__()
        self.net = EnsembleMLP(1, d, hidden, layers, 2 * k, layer_norm=False)

    def forward(self, x, noise):
        mean, log_std = self.net(x)[0].chunk(2, -1)
        log_std = log_std.clamp(-5.0, 2.0)
        u = mean + log_std.exp() * noise
        log_prob = (-0.5 * noise ** 2 - log_std - 0.5 * math.log(2 * math.pi)
                    - 2 * (math.log(2) - u - F.softplus(-2 * u))).sum(-1)          # change of variables for tanh
        return torch.tanh(u), log_prob


class SAC:
    def __init__(self, d, k, *, hidden=256, layers=3, lr=3e-4, tau=0.005, target_entropy=None, init_alpha=0.1, seed=0):
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.actor = Actor(d, k, hidden, layers)
            self.critic = EnsembleMLP(2, d + k, hidden, layers, 1)
            self.target = EnsembleMLP(2, d + k, hidden, layers, 1)
        self.target.load_state_dict(self.critic.state_dict())
        self.target.requires_grad_(False)
        self.log_alpha = torch.tensor(math.log(init_alpha), requires_grad=True)
        self.k, self.tau = k, tau
        self.target_entropy = -float(k) if target_entropy is None else float(target_entropy)
        self.gen = torch.Generator().manual_seed(seed + 1)
        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=lr, foreach=True)
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=lr, foreach=True)
        self.opt_alpha = torch.optim.Adam([self.log_alpha], lr=lr)

    def _noise(self, n):
        return torch.randn(n, self.k, generator=self.gen)

    @torch.no_grad()
    def act(self, x, noise=None):
        return self.actor(x, self._noise(len(x)) if noise is None else noise)[0]

    def update(self, x, z, r, discount, x2) -> dict:
        """One gradient step on critic, actor and temperature.  ``discount`` is 0 after a true termination."""
        alpha = self.log_alpha.exp().detach()
        with torch.no_grad():
            z2, lp2 = self.actor(x2, self._noise(len(x2)))
            y = r + discount * (self.target(torch.cat([x2, z2], -1))[..., 0].min(0).values - alpha * lp2)
        q = self.critic(torch.cat([x, z], -1))[..., 0]
        loss_q = ((q - y) ** 2).mean(1).sum()
        self.opt_critic.zero_grad(set_to_none=True); loss_q.backward(); self.opt_critic.step()

        self.critic.requires_grad_(False)
        za, lp = self.actor(x, self._noise(len(x)))
        loss_pi = (alpha * lp - self.critic(torch.cat([x, za], -1))[..., 0].min(0).values).mean()
        self.opt_actor.zero_grad(set_to_none=True); loss_pi.backward(); self.opt_actor.step()
        self.critic.requires_grad_(True)

        loss_a = -self.log_alpha.exp() * (lp.detach().mean() + self.target_entropy)
        self.opt_alpha.zero_grad(set_to_none=True); loss_a.backward(); self.opt_alpha.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(self.target.parameters()), list(self.critic.parameters()), self.tau)
        return dict(q=q.mean(), loss_q=loss_q.detach(), entropy=-lp.detach().mean(), alpha=alpha)

    MODULES = ("actor", "critic", "target", "opt_actor", "opt_critic", "opt_alpha")

    def state_dict(self):
        # deep copy: optimiser states otherwise share memory with whoever loads them
        return copy.deepcopy({**{m: getattr(self, m).state_dict() for m in self.MODULES}, "log_alpha": self.log_alpha.detach(),
                              "gen": self.gen.get_state()})

    def load_state_dict(self, s):
        for m in self.MODULES:
            getattr(self, m).load_state_dict(s[m])
        with torch.no_grad():
            self.log_alpha.copy_(s["log_alpha"])
        self.gen.set_state(s["gen"])


class Replay:
    """Preallocated transitions.  Capacity is the interaction budget, so nothing is ever overwritten."""

    def __init__(self, capacity, d, k, seed):
        self.x, self.x2 = torch.zeros(capacity, d), torch.zeros(capacity, d)
        self.z, self.r, self.discount = torch.zeros(capacity, k), torch.zeros(capacity), torch.zeros(capacity)
        self.n, self.gen = 0, torch.Generator().manual_seed(seed)

    def add(self, x, z, r, discount, x2):
        i = self.n
        self.x[i], self.z[i], self.r[i], self.discount[i], self.x2[i] = x, z, r, discount, x2
        self.n += 1

    def sample(self, batch):
        i = torch.randint(self.n, (batch,), generator=self.gen)
        return self.x[i], self.z[i], self.r[i], self.discount[i], self.x2[i]

    FIELDS = ("x", "z", "r", "discount", "x2")

    def state_dict(self):
        return {**{f: getattr(self, f)[:self.n].clone() for f in self.FIELDS}, "n": self.n, "gen": self.gen.get_state()}

    def load_state_dict(self, s):
        self.n = s["n"]
        for f in self.FIELDS:
            getattr(self, f)[:self.n] = s[f]
        self.gen.set_state(s["gen"])
