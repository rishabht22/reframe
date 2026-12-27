"""DSRL-style baseline: soft actor-critic whose action is the noise of a frozen diffusion policy.  Two variants: "sac", and "na" (dsrl_na.py), which the authors use for all tasks except Transport.

The class SAC follows the SAC variant of DSRL (Wagenmaker et al., arXiv 2506.15799; code github.com/ajwagen/dsrl, cfg/robomimic/dsrl_transport.yaml): actor and two critics with three layers of 128 units, layer
normalisation and tanh; reward -1 per simulator step until success; four parallel simulators; five gradient steps per decision; target entropy 0; noise limited to [-1, 1] per dimension; an episode ends for the
learner when its time is up.  With ``to_limit``, training episodes on manipulation tasks go on after success until the time limit, with reward 0 for every step in which the task is solved, as in the original (its
environment never reports the end of an episode at success); without it they end at success, which leaves the critic with a single solved state per episode.  ``half``: matrix products in bfloat16.  Difference: policies that execute he steps per decision use the discount 0.99 ** (he / 4) and 5 he / 4 gradient steps per
decision, so that both are the same per simulator step as for the chunks of four steps that the authors used on Lift, Can and Square.
"""
from __future__ import annotations

import dataclasses
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from reframe.fastsim.rollout import rng, run_episodes, start_seed


@dataclasses.dataclass
class Config:
    policy: str
    seed: int
    budget: int                        # simulator steps, the first ones with the frozen policy included
    eval_every: int
    eval_episodes: int = 400
    n_envs: int = 4
    first_steps: int = 24_000          # simulator steps of the frozen policy before training
    magnitude: float = 1.0
    updates_per_step: float = 1.25     # 20 gradient steps for 4 decisions of 4 steps
    discount: float = 0.99             # per 4 simulator steps
    hidden: int = 128
    layers: int = 3
    batch: int = 256
    lr: float = 3e-4
    tau: float = 0.005
    target_entropy: float = 0.0
    variant: str = "sac"
    block: int = 20                    # variant "na": after so many gradient steps ...
    noise_critic_steps: int = 10       # ... follow so many steps of the critic on the noise
    to_limit: bool = False             # training episodes go on after success
    half: bool = False


class Net(nn.Module):
    """``n`` independent networks evaluated together: linear, layer normalisation, tanh.  [B, d] -> [n, B, out]"""

    def __init__(self, n, d, hidden, layers, out):
        super().__init__()
        s = [d] + [hidden] * layers + [out]
        self.w = nn.ParameterList([nn.Parameter(torch.empty(n, a, b).uniform_(-1 / math.sqrt(a), 1 / math.sqrt(a))) for a, b in zip(s[:-1], s[1:])])
        self.b = nn.ParameterList([nn.Parameter(torch.empty(n, 1, b).uniform_(-1 / math.sqrt(a), 1 / math.sqrt(a))) for a, b in zip(s[:-1], s[1:])])
        self.g = nn.ParameterList([nn.Parameter(torch.ones(n, 1, h)) for h in s[1:-1]])
        self.c = nn.ParameterList([nn.Parameter(torch.zeros(n, 1, h)) for h in s[1:-1]])

    def forward(self, x):
        x = x.expand(len(self.w[0]), *x.shape)
        for i, (w, b) in enumerate(zip(self.w, self.b)):
            x = torch.baddbmm(b, x, w)
            if i < len(self.w) - 1:
                x = torch.tanh(F.layer_norm(x, x.shape[-1:]) * self.g[i] + self.c[i])
        return x


def squashed(out, noise):
    """Actor output [B, 2k] and Gaussian noise [B, k] -> (action in [-1, 1], log-density)."""
    mean, ls = out.chunk(2, -1)
    ls = ls.clamp(-20, 2)
    u = mean + ls.exp() * noise
    return torch.tanh(u), (-0.5 * noise ** 2 - ls - 0.5 * math.log(2 * math.pi) - 2 * (math.log(2) - u - F.softplus(-2 * u))).sum(-1)


class SAC:
    def __init__(self, d, k, c: Config, discount, seed):
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.actor, self.critic, self.target = Net(1, d, c.hidden, c.layers, 2 * k), Net(2, d + k, c.hidden, c.layers, 1), Net(2, d + k, c.hidden, c.layers, 1)
        self.target.load_state_dict(self.critic.state_dict())
        self.target.requires_grad_(False)
        self.log_alpha = torch.zeros((), requires_grad=True)
        self.k, self.c, self.discount, self.gen = k, c, discount, torch.Generator().manual_seed(seed + 1)
        self.opts = [torch.optim.Adam(p, lr=c.lr, foreach=True) for p in (self.actor.parameters(), self.critic.parameters(), [self.log_alpha])]

    def update(self, x, a, r, end, x2):
        c, (oa, oc, ot), alpha = self.c, self.opts, self.log_alpha.exp().detach()
        noise = torch.randn(2, len(x), self.k, generator=self.gen)
        new, lp = squashed(self.actor(x)[0], noise[0])
        ot.zero_grad(); (-self.log_alpha * (lp.detach().mean() + c.target_entropy)).backward(); ot.step()
        with torch.no_grad():
            a2, lp2 = squashed(self.actor(x2)[0], noise[1])
            y = r + (1 - end) * self.discount * (self.target(torch.cat([x2, a2], -1))[..., 0].min(0).values - alpha * lp2)
        q = self.critic(torch.cat([x, a], -1))[..., 0]
        oc.zero_grad(); (0.5 * ((q - y) ** 2).mean(1).sum()).backward(); oc.step()
        self.critic.requires_grad_(False)
        oa.zero_grad(); (alpha * lp - self.critic(torch.cat([x, new], -1))[..., 0].min(0).values).mean().backward(); oa.step()
        self.critic.requires_grad_(True)
        with torch.no_grad():
            torch._foreach_lerp_(list(self.target.parameters()), list(self.critic.parameters()), c.tau)
        return float(q.mean()), float(-lp.mean()), float(alpha)

    def state_dict(self):
        return dict(actor=self.actor.state_dict(), critic=self.critic.state_dict(), target=self.target.state_dict(), opts=[o.state_dict() for o in self.opts], log_alpha=self.log_alpha.detach().clone(), gen=self.gen.get_state())

    def load_state_dict(self, s):
        for m in ("actor", "critic", "target"):
            getattr(self, m).load_state_dict(s[m])
        for o, q in zip(self.opts, s["opts"]):
            o.load_state_dict(q)
        with torch.no_grad():
            self.log_alpha.copy_(s["log_alpha"])
        self.gen.set_state(s["gen"])


class Rule:
    """The trained controller, drawing from the given fresh noise.  ``spent``: KL from the frozen noise as the average log-ratio of the densities, summed over decisions."""

    def __init__(self, actor, norm, magnitude):
        self.actor, self.norm, self.m, self.spent, self.decisions = actor, norm, magnitude, 0.0, 0

    @torch.no_grad()
    def act(self, obs, eps):
        a, lp = squashed(self.actor(self.norm(torch.as_tensor(obs, dtype=torch.float32)))[0], torch.as_tensor(eps, dtype=torch.float32))
        w = self.m * a
        self.spent += float((lp - w.shape[1] * math.log(self.m) + 0.5 * (w ** 2).sum(-1) + 0.5 * w.shape[1] * math.log(2 * math.pi)).sum())
        self.decisions += len(w)
        return a, w

    def __call__(self, obs, eps, first):
        return self.act(obs, eps)[1].numpy()


def evaluate(gen, sim, rule, c: Config):
    rule.spent, rule.decisions = 0.0, 0
    rows = run_episodes(gen, sim, c.seed, range(c.eval_episodes), rule)
    y = [r["score"] for r in rows]
    return dict(score=float(np.mean(y)), outcomes="".join("1" if x else "0" for x in y) if np.isin(y, (0, 1)).all() else [round(float(x), 1) for x in y], length=float(np.mean([r["length"] for r in rows])), cost=rule.spent / len(rows), decisions=rule.decisions / len(rows))


def execute(sim, i, actions, to_limit):
    """Execute one action chunk in slot i -> (observation, simulator steps, solved steps, end of the episode, reward of a dense task)."""
    r = sim.step_chunk(i, actions)
    if not to_limit:
        return r.obs, r.steps, int(r.success), r.done, getattr(r, "reward", None)
    steps, solved = r.steps, int(r.success)
    while steps < len(actions) and sim.t(i) < sim.max_steps:                   # the simulator stops after every solved step
        r = sim.step_chunk(i, actions[steps:])
        steps, solved = steps + r.steps, solved + int(r.success)
    return r.obs, steps, solved, sim.t(i) >= sim.max_steps, None


def train(gen, sim, c: Config, save=None, log=lambda m: None, resume=None, save_every=600) -> dict:
    """With ``resume``, the state is written after every evaluation and every ``save_every`` seconds, and a stopped run continues to exactly the result of an uninterrupted one."""
    D, he, N, t0 = gen.spec.noise_dim, gen.spec.execute, c.n_envs, time.time()
    saved = time.time()
    norm = gen.normalize_obs
    from ..fastsim.loco import LocoSim
    from .dsrl_na import NA
    args = gen.spec.obs_dim, D, c, c.discount ** (he / 4), int(rng(c.seed, "network").integers(2 ** 31))
    na, dense = c.variant == "na", isinstance(sim, LocoSim)
    sac = NA(gen, *args) if na else SAC(*args)
    rule = Rule(sac.actor, norm, c.magnitude)
    noise, pick = [rng(c.seed, "train_noise", i) for i in range(N)], torch.Generator().manual_seed(int(rng(c.seed, "minibatch").integers(2 ** 31)))
    cap = c.budget // he * 2 + 10_000 if he > 1 else c.budget + 10_000
    B = {k: torch.zeros(cap, *s) for k, s in dict(x=(gen.spec.obs_dim,), a=(he * gen.spec.action_dim if na else D,), r=(), end=(), x2=(gen.spec.obs_dim,)).items()}
    v = dict(n=0, n_ep=0, steps=0, owed=0.0, updates=0, evals=[], logs=[], ok=[], ids=[0] * N, total=[0.0] * N, taken=[[] for _ in range(N)])

    def start(i):
        v["n_ep"] += 1
        v["ids"][i], v["taken"][i], v["total"][i] = v["n_ep"], [], 0.0
        o = sim.reset(i, start_seed(c.seed, v["n_ep"], "train_start"))
        if len(getattr(sim, "_start", ())) > 100:                              # start states that the simulator keeps
            sim._start.clear()
        return o

    def record():
        snaps = [sim.save(i) for i in range(N)]
        v["evals"].append(dict(steps=v["steps"], needed=v.get("needed", 0), **evaluate(gen, sim, rule if v["updates"] else FROZEN, c)))
        for i in range(N):
            sim.load(i, snaps[i])
        log(f"{v['steps']} {v['evals'][-1]['score']:.3f}")

    def rebuild(i):
        o = sim.reset(i, start_seed(c.seed, v["ids"][i], "train_start"))
        for a in v["taken"][i]:
            o = execute(sim, i, a, c.to_limit)[0]
        return o

    if resume and Path(resume).exists():
        z = torch.load(resume, weights_only=False)
        assert Config(**z["config"]) == c, "the file belongs to another run"
        sac.load_state_dict(z["sac"]); v = z["v"]; pick.set_state(z["pick"]); t0 -= z["seconds"]
        for g, s in zip(noise, z["noise"]):
            g.bit_generator.state = s
        for k in B:
            B[k][:v["n"]] = z["B"][k]
        obs = np.stack([rebuild(i) for i in range(N)])
    else:
        record()
        obs = np.stack([start(i) for i in range(N)])
    x = norm(torch.as_tensor(obs, dtype=torch.float32))
    while v["steps"] < c.budget:
        before = v["steps"]
        eps = np.stack([g.standard_normal(D) for g in noise]).astype(np.float32)
        if before < c.first_steps:                                             # the frozen policy; for "sac" its noise is limited to the range of the actor
            a = torch.as_tensor(eps / c.magnitude) if na else torch.as_tensor(eps / c.magnitude).clamp(-1, 1)
            w = c.magnitude * a
        else:
            a, w = rule.act(obs, eps)
        chunk, nobs, R, end = gen.decode_normalized(x, w), [], [], []
        act = gen.unnormalize_action(chunk).numpy()
        a = chunk[:, :he].reshape(N, -1) if na else a
        for i in range(N):
            o, k, solved, done, reward = execute(sim, i, act[i, :he], c.to_limit)
            v["taken"][i].append(act[i, :he].copy())
            nobs.append(o); R.append(float(reward) if dense else -float(k - solved)); end.append(done); v["steps"] += k
            v["needed"] = v.get("needed", 0) + (k if dense or not v["total"][i] else 0)      # without the steps after success
            v["total"][i] = v["total"][i] + float(reward) if dense else max(v["total"][i], float(solved > 0))
            if done:
                v["ok"] = (v["ok"] + [v["total"][i]])[-100:]
        nobs = np.stack(nobs)
        x2, n = norm(torch.as_tensor(nobs, dtype=torch.float32)), v["n"]
        for k, q in zip(B, (x, a, torch.tensor(R), torch.tensor(end, dtype=torch.float32), x2)):
            B[k][n:n + N] = q
        v["n"] = n = n + N
        obs = np.stack([start(i) if end[i] else nobs[i] for i in range(N)])
        x = norm(torch.as_tensor(obs, dtype=torch.float32))
        if v["steps"] >= c.first_steps:
            v["owed"] += c.updates_per_step * he * N                           # per decision, as in the original, also when a decision ends early
            while v["owed"] >= 1:
                j = torch.randint(n, (c.batch,), generator=pick)
                with torch.autocast("cpu", torch.bfloat16, enabled=c.half):
                    st = sac.update(*(B[k][j] for k in B))
                v["owed"] -= 1; v["updates"] += 1
                if na and v["updates"] % c.block == 0:
                    for _ in range(c.noise_critic_steps):
                        with torch.autocast("cpu", torch.bfloat16, enabled=c.half):
                            sac.distil(B["x"][torch.randint(n, (c.batch,), generator=pick)])
                if v["updates"] % 5000 == 0:
                    v["logs"].append(dict(steps=v["steps"], updates=v["updates"], train_success=float(np.mean(v["ok"])) if v["ok"] else None, q=st[0], entropy=st[1], alpha=st[2]))
        if v["steps"] // c.eval_every > before // c.eval_every or v["steps"] >= c.budget:
            record()
            saved = -float("inf")
        if resume and time.time() - saved > save_every:
            resume, saved = Path(resume), time.time()
            resume.parent.mkdir(parents=True, exist_ok=True)
            tmp = resume.with_suffix(f".{os.getpid()}.tmp")
            torch.save(dict(config=dataclasses.asdict(c), sac=sac.state_dict(), v=v, pick=pick.get_state(), noise=[g.bit_generator.state for g in noise], B={k: q[:n].clone() for k, q in B.items()}, seconds=time.time() - t0), tmp)
            os.replace(tmp, resume)
            log(f"{v['steps']} steps, {v['updates']} updates, last 100 episodes of training: {np.mean(v['ok']) if v['ok'] else float('nan'):.2f}")
    if save:
        Path(save).parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(actor=sac.actor.state_dict(), config=dataclasses.asdict(c)), save)
    e = v["evals"]
    return dict(config=dataclasses.asdict(c), start=e[0]["score"], final=e[-1]["score"], steps=v["steps"], episodes=v["n_ep"], updates=v["updates"], evals=e, log=v["logs"], seconds=round(time.time() - t0, 1),
                checkpoint_sha256=gen.checkpoint_sha256)


class Frozen:
    spent = decisions = 0

    def __call__(self, obs, eps, first):
        return eps


FROZEN = Frozen()
