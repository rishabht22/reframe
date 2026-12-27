"""Train a noise controller with PPO on the fast simulator.  Same learner and hyperparameters as phase two (reframe/steering/ppo.py).

Objective "return" is for the walking robots, whose simulators pay a reward in every step: the score is the sum of the rewards, PPO sees each reward divided by 100 times the average reward per step of the
frozen policy, so that values are near one as for success rates, and an episode ends for the learner when the robot falls.
"""
from __future__ import annotations

import dataclasses
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from reframe.fastsim.rollout import rng, run_episodes, start_seed
from reframe.steering.networks import build_networks
from reframe.steering.policy import gaussian_logp, kl_to_prior
from reframe.steering.ppo import PPO, PPOConfig, compute_gae

from .controller import Controller
from .objectives import met


@dataclasses.dataclass
class TrainConfig:
    policy: str
    seed: int
    objective: str = "success"
    budget: int = 100_000              # simulator steps of training
    eval_every: int = 25_000
    eval_episodes: int = 100
    n_envs: int = 8
    decisions_per_update: int = 1024
    target_kl: float = 0.01
    learn_std: bool = False
    sigma: float = 1.0                 # start (or fixed) size of the noise in the steered directions
    rest: float = 1.0                  # size of the noise in all other directions
    gamma: float = 0.99
    price: float = 0.0                 # success given up per nat of KL to the frozen noise
    minibatch: int = 256


def _ppo_config(c: TrainConfig) -> PPOConfig:
    return PPOConfig(gamma=c.gamma, decisions_per_update=c.decisions_per_update, minibatch=c.minibatch, target_kl=c.target_kl, kl_mode="target", max_actor_epochs=40, learn_std=c.learn_std,
                     init_log_std=float(np.log(c.sigma)), prior_price=c.price)


def evaluate(gen, sim, ctrl, cfg: TrainConfig, n=None):
    """Success of the controller, acting exactly as in training, on episodes that are the same for every method and every evaluation."""
    from .objectives import OBJECTIVES
    ctrl.spent, ctrl.decisions = 0.0, 0
    ok, rows = [], run_episodes(gen, sim, cfg.seed, range(n or cfg.eval_episodes), ctrl.rule())
    if cfg.objective == "return":
        y = [round(float(r["score"]), 2) for r in rows]
        return dict(score=float(np.mean(y)), outcomes=y, length=float(np.mean([r["length"] for r in rows])), cost=ctrl.spent / len(rows), decisions=ctrl.decisions / len(rows))
    for r in rows:
        ok.append(r["success"] and OBJECTIVES[cfg.objective](sim, np.array([r["end"] + [0] * 4]), r["length"]))
    return dict(score=float(np.mean(ok)), outcomes="".join("1" if x else "0" for x in ok), success=float(np.mean([r["success"] for r in rows])),
                length=float(np.mean([r["length"] for r in rows])), cost=ctrl.spent / len(rows),
                decisions=ctrl.decisions / len(rows))


def train(gen, sim, B, c: TrainConfig, save=None, log=lambda m: None, resume=None) -> dict:
    """``resume``: a file that is written after every evaluation.  If it exists, training goes on from it and ends with exactly the result of an uninterrupted run: the simulators are
    deterministic, so running episodes are rebuilt from their start and the actions taken so far."""
    D, he = gen.spec.noise_dim, gen.spec.execute
    k, t_wall = B.shape[1], time.time()
    init = int(rng(c.seed, "network").integers(2 ** 31))
    actor, critic = build_networks(gen.spec.obs_dim, k, init, learn_std=c.learn_std, init_log_std=float(np.log(c.sigma)))
    norm = gen.normalize_obs
    ctrl = Controller(B, actor, norm, c.rest)
    ppo = PPO(actor, critic, _ppo_config(c), torch.Generator().manual_seed(int(rng(c.seed, "minibatch").integers(2 ** 31))))
    noise = [rng(c.seed, "train_noise", i) for i in range(c.n_envs)]
    N, T = c.n_envs, c.decisions_per_update // c.n_envs
    n_ep, steps, update, evals, logs, ep_ok = 0, 0, 0, [], [], []
    dense, total = c.objective == "return", [0.0] * N              # total: sum of the rewards of the running episodes
    ids, taken = [0] * N, [[] for _ in range(N)]                    # the running episodes: number of their start and actions so far

    def start(i):
        nonlocal n_ep
        n_ep += 1
        ids[i], taken[i] = n_ep, []
        o = sim.reset(i, start_seed(c.seed, n_ep, "train_start"))
        if len(getattr(sim, "_start", ())) > 100:                                   # a stored start takes 0.9 MB and 4 ms to make again
            sim._start.clear()
        return o

    def record():
        snaps = [sim.save(i) for i in range(N)]
        evals.append(dict(steps=steps, **evaluate(gen, sim, ctrl, c)))
        for i in range(N):
            sim.load(i, snaps[i])
        log(f"{steps} {evals[-1]['score']:.2f}")

    def rebuild(i):
        o = sim.reset(i, start_seed(c.seed, ids[i], "train_start"))
        for a in taken[i]:
            r = sim.step_chunk(i, a)
            o, total[i] = r.obs, total[i] + getattr(r, "reward", 0.0)
        return o

    if resume and Path(resume).exists():
        z = torch.load(resume, weights_only=False)
        assert z["config"] == dataclasses.asdict(c), "the file belongs to another run"
        ppo.load_state_dict(z["ppo"])
        for g, state in zip(noise, z["noise"]):
            g.bit_generator.state = state
        n_ep, steps, update, evals, logs, ep_ok, ids, taken = (z[q] for q in ("n_ep", "steps", "update", "evals", "logs", "ep_ok", "ids", "taken"))
        t_wall -= z["seconds"]
        obs = np.stack([rebuild(i) for i in range(N)])
    else:
        record()
        obs = np.stack([start(i) for i in range(N)])
    unit = evals[0]["score"] / evals[0]["length"] * 100 if dense else 1.0
    while steps < c.budget:
        b = {q: [] for q in ("obs", "z", "rew", "disc", "term", "done", "nobs")}
        before = steps
        for _ in range(T):
            eps = np.stack([g.standard_normal(D) for g in noise]).astype(np.float32)
            w, z = ctrl.act(obs, eps)
            act = gen.decode(obs, w).numpy()
            nobs, R, G, tm, dn, wins = [], [], [], [], [], []
            for i in range(N):
                r = sim.step_chunk(i, act[i, :he])
                taken[i].append(act[i, :he].copy())
                if dense:
                    total[i] += r.reward
                    wins.append(total[i]); R.append(r.reward / unit); tm.append(r.fallen)
                    total[i] *= not r.done
                else:
                    win = met(c.objective, sim, i, r)
                    wins.append(win); R.append(c.gamma ** (r.steps - 1) * win); tm.append(r.success)
                G.append(c.gamma ** r.steps); dn.append(r.done)
                nobs.append(r.obs)
                steps += r.steps
            if c.price:
                with torch.no_grad():
                    R = np.asarray(R) - c.price * kl_to_prior(actor(norm(torch.as_tensor(obs, dtype=torch.float32))), actor.std_log()).numpy()
            for q, v in zip(b, (obs, z.numpy(), R, G, tm, dn, np.stack(nobs))):
                b[q].append(np.asarray(v))
            obs = np.stack([start(i) if dn[i] else nobs[i] for i in range(N)])
            ep_ok += [wins[i] for i in range(N) if dn[i]]
        O = norm(torch.as_tensor(np.stack(b["obs"]), dtype=torch.float32))
        NO = norm(torch.as_tensor(np.stack(b["nobs"]), dtype=torch.float32))
        with torch.no_grad():
            adv, ret = compute_gae(np.stack(b["rew"]), np.stack(b["disc"]), np.stack(b["term"]), np.stack(b["done"]), critic(O).numpy(), critic(NO).numpy(), 0.95)
            fo, fz = O.flatten(0, 1), torch.as_tensor(np.stack(b["z"]), dtype=torch.float32).flatten(0, 1)
            logp = gaussian_logp(fz, actor(fo), actor.std_log())
        st = ppo.update(fo, fz, logp, torch.as_tensor(adv, dtype=torch.float32).flatten(), torch.as_tensor(ret, dtype=torch.float32).flatten())
        update += 1
        logs.append(dict(steps=steps, train_success=float(np.mean(ep_ok[-100:])) if ep_ok else None, kl=st["kl_update"], prior_kl=st["prior_kl_new"], ev=st["explained_var"],
                         std=[round(float(x), 3) for x in actor.std_log().exp()] if c.learn_std else None))
        if steps // c.eval_every > before // c.eval_every or steps >= c.budget:
            record()
            if resume:
                z = dict(config=dataclasses.asdict(c), ppo=ppo.state_dict(), noise=[g.bit_generator.state for g in noise], n_ep=n_ep, steps=steps, update=update, evals=evals, logs=logs, ep_ok=ep_ok[-100:],
                         ids=ids, taken=taken, seconds=time.time() - t_wall)
                Path(resume).parent.mkdir(parents=True, exist_ok=True)
                tmp = Path(resume).with_suffix(f".{os.getpid()}.tmp")
                torch.save(z, tmp)
                os.replace(tmp, resume)
    if save:
        save = Path(save); save.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(actor=actor.state_dict(), B=np.asarray(B), config=dataclasses.asdict(c)), save)
    s, y = np.array([e["steps"] for e in evals], float), np.array([e["score"] for e in evals])
    s, y = np.append(s[s < c.budget], c.budget), np.append(y[s < c.budget], np.interp(c.budget, s, y))
    auc = float(np.trapezoid(y, s) / c.budget) if hasattr(np, "trapezoid") else float(np.trapz(y, s) / c.budget)
    return dict(config=dataclasses.asdict(c), k=k, start=evals[0]["score"], final=evals[-1]["score"], auc=auc, steps=steps, episodes=n_ep, updates=update, evals=evals, log=logs,
                seconds=round(time.time() - t_wall, 1), checkpoint_sha256=gen.checkpoint_sha256)


def write(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj))
    os.replace(tmp, path)
