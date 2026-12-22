"""Off-policy actor-critic on the noise of a frozen policy. The same learner is used for every steering interface.

Two actors are available.

* ``prior`` (default): a Gaussian N(mu(s), sigma(s)^2) that starts exactly at the noise prior N(0, I), so the first adapted policy
  is the pretrained policy. The actor maximises Q minus alpha times KL(pi || N(0, I)). ``alpha`` is adjusted so that the mean KL
  stays near ``kl_target``, over all steered decisions or (``phase_alpha``) in every phase.
* ``squash``: the tanh-squashed SAC actor of DSRL, bounded to [-bound, bound], with the usual entropy temperature.

Two critics are available.

* ``noise``: Q(s, z) learned by temporal differences (DSRL-SAC).
* ``aliased``: an action critic Q_A(s, a) learned by temporal differences and distilled into Q(s, z) on noise samples that were
  decoded by the frozen policy (the idea of DSRL-NA). The decoded samples are cached when the state is visited, and the
  bootstrap target uses the distilled critic, so no decoding happens inside a gradient step. This differs from the published
  algorithm and must be described as DSRL-NA-style.

A decision is one action chunk. When some phases are not steered, the learner sees only the steered decisions: the reward collected
until the next steered decision is summed with its discount, and the discount of the next value is gamma to the number of
decisions in between.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .phases import N_PHASES

PHASE_AT = 24                       # position of the phase one-hot vector in the state features


@dataclass
class AgentConfig:
    actor: str = "prior"            # "prior" | "squash"
    critic: str = "noise"           # "noise" | "aliased"
    hidden: int = 256
    layers: int = 2
    lr: float = 3e-4
    gamma: float = 0.99             # per decision
    tau: float = 0.005
    batch: int = 256
    updates_per_decision: float = 2.0
    kl_target: float = 1.0          # nats per decision ("prior" actor)
    bound: float = 1.5              # noise bound ("squash" actor)
    target_entropy: float = 0.0     # "squash" actor
    alpha_init: float = 0.01
    alpha_lr: float = 3e-4
    phase_alpha: bool = False       # one temperature per phase, so that the mean KL reaches ``kl_target`` in every phase
    n_cached: int = 8               # decoded noise samples per visited state ("aliased" critic)
    n_step: int = 1                 # steered decisions between a state and its bootstrap state
    q_max: float = 1.0              # bootstrap values are clipped to [0, q_max]; the return of a 0/1 objective lies in [0, 1]


class Ensemble(nn.Module):
    """``n`` independent MLPs with LayerNorm (no learned scale), evaluated together. Input [B, d] or [n, B, d]; output [n, B]."""

    def __init__(self, n, d_in, hidden, layers):
        super().__init__()
        dims = [d_in] + [hidden] * layers + [1]
        self.n = n
        self.W, self.b = nn.ParameterList(), nn.ParameterList()
        for i, (a, o) in enumerate(zip(dims[:-1], dims[1:])):
            lim = math.sqrt(6.0 / a) if i < layers else 3e-3
            self.W.append(nn.Parameter(torch.empty(n, a, o).uniform_(-lim, lim)))
            self.b.append(nn.Parameter(torch.zeros(n, 1, o)))

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(0).expand(self.n, -1, -1)
        for i, W in enumerate(self.W):
            x = torch.baddbmm(self.b[i], x, W)
            if i < len(self.W) - 1:
                x = F.relu(F.layer_norm(x, x.shape[-1:]))
        return x.squeeze(-1)


class Actor(nn.Module):
    def __init__(self, d_obs, k, cfg: AgentConfig):
        super().__init__()
        mods, d = [], d_obs
        for _ in range(cfg.layers):
            mods += [nn.Linear(d, cfg.hidden), nn.ReLU()]
            d = cfg.hidden
        self.body, self.head = nn.Sequential(*mods), nn.Linear(d, 2 * k)
        self.kind, self.bound = cfg.actor, cfg.bound
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def dist(self, s):
        mu, ls = self.head(self.body(s)).chunk(2, -1)
        return mu, ls.clamp(-5, 2)

    def sample(self, s, xi):
        """Reparameterised sample. Returns (z, cost): KL to the prior ("prior") or log-density ("squash"), both [B]."""
        mu, ls = self.dist(s)
        u = mu + ls.exp() * xi
        if self.kind == "prior":
            return u, 0.5 * (mu ** 2 + (2 * ls).exp() - 1 - 2 * ls).sum(-1)
        logp = (-0.5 * xi ** 2 - ls - 0.5 * math.log(2 * math.pi) - 2 * (math.log(2) - u - F.softplus(-2 * u))).sum(-1)
        return self.bound * torch.tanh(u), logp

    def mode(self, s):
        mu, _ = self.dist(s)
        return mu if self.kind == "prior" else self.bound * torch.tanh(mu)


class Replay:
    """Growing arrays of steered decisions."""

    def __init__(self, d_obs, k, d_act, n_cached):
        self.shapes = dict(s=(d_obs,), z=(k,), a=(d_act,), r=(), disc=(), s2=(d_obs,), zc=(n_cached, k), ac=(n_cached, d_act))
        self.n, self.cap = 0, 1024
        self.data = {q: np.zeros((self.cap, *v), np.float32) for q, v in self.shapes.items()}

    def add(self, **row):
        if self.n == self.cap:
            self.cap *= 2
            self.data = {q: np.concatenate([v, np.zeros_like(v)]) for q, v in self.data.items()}
        for q, v in row.items():
            self.data[q][self.n] = v
        self.n += 1

    def state(self):
        return dict(n=self.n, data={q: v[:self.n].copy() for q, v in self.data.items()})

    def load(self, st):
        self.n = st["n"]
        self.cap = max(1024, 2 * self.n)
        for q, v in st["data"].items():
            self.data[q] = np.zeros((self.cap, *self.shapes[q]), np.float32)
            self.data[q][:self.n] = v


def draw(replay: Replay, rng: np.random.Generator, c: AgentConfig, k: int):
    """All randomness of one gradient step: rows, cached-sample indices, and two standard normal draws."""
    return (rng.integers(replay.n, size=c.batch), rng.integers(c.n_cached, size=c.batch),
            rng.standard_normal((c.batch, k), np.float32), rng.standard_normal((c.batch, k), np.float32))


class Agent:
    def __init__(self, d_obs: int, k: int, d_act: int, cfg: AgentConfig, seed: int):
        self.cfg, self.k = cfg, k
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.actor = Actor(d_obs, k, cfg)
            self.q = Ensemble(2, d_obs + k, cfg.hidden, cfg.layers)
            self.qt = Ensemble(2, d_obs + k, cfg.hidden, cfg.layers)
            self.qa = Ensemble(2, d_obs + d_act, cfg.hidden, cfg.layers) if cfg.critic == "aliased" else None
        self.qt.load_state_dict(self.q.state_dict())
        self.log_alpha = torch.full((N_PHASES if cfg.phase_alpha else 1,), math.log(cfg.alpha_init), requires_grad=True)
        self.opt_pi = torch.optim.Adam(self.actor.parameters(), cfg.lr)
        qs = list(self.q.parameters()) + (list(self.qa.parameters()) if self.qa is not None else [])
        self.opt_q = torch.optim.Adam(qs, cfg.lr)
        self.opt_a = torch.optim.Adam([self.log_alpha], cfg.alpha_lr)
        self.updates = 0

    def act(self, s: np.ndarray, xi) -> np.ndarray:
        """Noise coordinates for one state. ``xi`` is a standard normal draw, or None for the actor's mode."""
        with torch.no_grad():
            s = torch.as_tensor(s, dtype=torch.float32)[None]
            z = self.actor.mode(s) if xi is None else self.actor.sample(s, torch.as_tensor(xi, dtype=torch.float32)[None])[0]
        return z[0].numpy().astype(np.float64)

    def update(self, replay: Replay, rng: np.random.Generator, critic_only=False) -> dict:
        return self.step(replay, *draw(replay, rng, self.cfg, self.k), critic_only)

    def step(self, replay, i, j, xi1, xi2, critic_only=False) -> dict:
        """One gradient step on rows ``i`` with cached samples ``j`` and the given standard normal draws. With ``critic_only``
        the actor and alpha stay fixed, which evaluates the current policy."""
        c = self.cfg
        b = {q: torch.from_numpy(replay.data[q][i]) for q in ("s", "z", "r", "disc", "s2")}
        al = self.log_alpha.exp().detach()
        u = b["s"][:, PHASE_AT:PHASE_AT + N_PHASES].argmax(1) if c.phase_alpha else torch.zeros(len(b["s"]), dtype=torch.long)
        with torch.no_grad():
            z2, _ = self.actor.sample(b["s2"], torch.from_numpy(xi1))
            y = b["r"] + b["disc"] * self.qt(torch.cat([b["s2"], z2], -1)).min(0).values.clamp(0, c.q_max)
        if self.qa is None:
            loss_q = F.mse_loss(self.q(torch.cat([b["s"], b["z"]], -1)), y.expand(2, -1)) * 2
        else:
            a = torch.from_numpy(replay.data["a"][i])
            zc, ac = torch.from_numpy(replay.data["zc"][i, j]), torch.from_numpy(replay.data["ac"][i, j])
            td = F.mse_loss(self.qa(torch.cat([b["s"], a], -1)), y.expand(2, -1)) * 2
            with torch.no_grad():
                lab = self.qa(torch.cat([b["s"], ac], -1))
                lab2 = self.qa(torch.cat([b["s"], a], -1))
            fit = F.mse_loss(self.q(torch.cat([b["s"], zc], -1)), lab) + F.mse_loss(self.q(torch.cat([b["s"], b["z"]], -1)), lab2)
            loss_q = td + 2 * fit
        self.opt_q.zero_grad(set_to_none=True)
        loss_q.backward()
        self.opt_q.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(self.qt.parameters()), list(self.q.parameters()), c.tau)

        self.updates += 1
        if critic_only:
            return dict(loss_q=float(loss_q.detach()), q=float(y.mean()), cost=0.0, alpha=float(al.mean()))
        z, cost = self.actor.sample(b["s"], torch.from_numpy(xi2))
        for p in self.q.parameters():
            p.requires_grad_(False)
        qv = self.q(torch.cat([b["s"], z], -1)).min(0).values
        loss_pi = (al[u] * cost - qv).mean()
        self.opt_pi.zero_grad(set_to_none=True)
        loss_pi.backward()
        self.opt_pi.step()
        for p in self.q.parameters():
            p.requires_grad_(True)

        cost = cost.detach()
        mean_cost = torch.stack([cost[u == g].mean() if (u == g).any() else torch.tensor(float("nan")) for g in range(len(al))])
        # raise alpha when the policy is too far from the prior ("prior") or not random enough ("squash")
        gap = mean_cost - c.kl_target if c.actor == "prior" else mean_cost + c.target_entropy
        self.opt_a.zero_grad(set_to_none=True)
        (-self.log_alpha * torch.nan_to_num(gap)).sum().backward()        # a phase without samples keeps its temperature
        self.opt_a.step()
        return dict(loss_q=float(loss_q.detach()), q=float(qv.detach().mean()), cost=float(cost.mean()), alpha=float(al.mean()))

    def state(self):
        out = dict(actor=self.actor.state_dict(), q=self.q.state_dict(), qt=self.qt.state_dict(), log_alpha=self.log_alpha.detach(),
                   opt=[o.state_dict() for o in (self.opt_pi, self.opt_q, self.opt_a)], updates=self.updates)
        if self.qa is not None:
            out["qa"] = self.qa.state_dict()
        return out

    def load(self, st):
        self.actor.load_state_dict(st["actor"]); self.q.load_state_dict(st["q"]); self.qt.load_state_dict(st["qt"])
        if self.qa is not None:
            self.qa.load_state_dict(st["qa"])
        with torch.no_grad():
            self.log_alpha.copy_(st["log_alpha"])
        for o, s in zip((self.opt_pi, self.opt_q, self.opt_a), st["opt"]):
            o.load_state_dict(s)
        self.updates = st["updates"]
