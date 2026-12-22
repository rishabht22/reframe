"""Train one steering actor on a frozen diffusion policy (one process, one simulator, exact resume).

Loop: run one episode, store its decisions, then do ``updates_per_decision`` gradient steps for each of them.  The first
``warmup_steps`` environment steps use the frozen policy's own noise.  Evaluation runs between episodes on separate,
fixed initial states and is not charged to the budget.  Step 0 of the curve is the unmodified frozen policy.

The seed fixes the initial states, the base noise and the evaluation episodes for every method, so methods can be compared
seed by seed.  All methods get the same features: the policy's normalised observation and the phase label.
"""
from __future__ import annotations

import dataclasses
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from reframe.experiments.adapt import code_state, get_reward, versions
from reframe.experiments.seeding import SeedStreamsV2, check_reset_seeds
from reframe.experiments.stats import normalized_auc, wilson_interval

from .interface import SteeringInterface
from .labels import PHASES
from .sac import SAC, Replay


@dataclass(frozen=True)
class TrainConfig:
    ckpt: str
    method: str                        # a name for the tables; the interface file defines the method
    interface: str                     # path to a SteeringInterface file
    seed: int
    reward_id: str = "success_original"
    job_role: str = "train"
    reward_shift: float = -1.0         # added at every environment step, so finishing sooner is better
    budget_steps: int = 200_000
    warmup_steps: int = 10_000
    eval_every: int = 20_000
    eval_episodes: int = 50
    final_eval_episodes: int = 100
    updates_per_decision: int = 10
    batch: int = 256
    hidden: int = 256
    layers: int = 2
    lr: float = 3e-4
    tau: float = 0.005
    gamma: float = 0.99                # per environment step
    target_entropy_per_dim: float = -1.0
    init_alpha: float = 0.1
    checkpoint_every: int = 10_000     # environment steps


def _write(path: Path, data):
    tmp = path.with_name(path.name + ".tmp")
    torch.save(data, tmp) if path.suffix == ".pt" else tmp.write_text(json.dumps(data, indent=1, default=str))
    os.replace(tmp, path)


def _lines(path: Path):
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


class SteeringRun:
    def __init__(self, cfg: TrainConfig, run_dir, generator=None, env=None):
        self.cfg, self.dir = cfg, Path(run_dir)
        self.itf = SteeringInterface.load(cfg.interface)
        if generator is None:
            from reframe.envs import RobomimicLowdimEnv
            from reframe.generators import load_generator, max_episode_steps, task_of
            generator = load_generator(cfg.ckpt, ddim_steps=8)
            env = RobomimicLowdimEnv(task_of(cfg.ckpt), max_episode_steps=max_episode_steps(cfg.ckpt))
        self.gen, self.env = generator, env
        self.reward = get_reward(cfg.reward_id, cfg.job_role)
        self.streams = SeedStreamsV2(cfg.seed, f"redesign-v1|{cfg.ckpt}|{cfg.reward_id}")
        s = lambda name: int(self.streams.np_gen(name).integers(2 ** 31))
        d = generator.spec.obs_dim + len(PHASES)
        self.sac = SAC(d, self.itf.k, hidden=cfg.hidden, layers=cfg.layers, lr=cfg.lr, tau=cfg.tau, init_alpha=cfg.init_alpha,
                       target_entropy=cfg.target_entropy_per_dim * self.itf.k, seed=s("network_init"))
        H = generator.spec.horizon
        self.replay = Replay(cfg.budget_steps // H + 2000, d, self.itf.k, s("minibatch"))
        self.steps = self.episode = 0
        self.next_eval, self.next_ckpt = cfg.eval_every, cfg.checkpoint_every
        self.wall = dict(simulate=0.0, learn=0.0, evaluate=0.0)

    # ------------------------------------------------------------------ one episode
    def features(self, obs, p):
        x = self.gen.normalize_obs(torch.as_tensor(obs, dtype=torch.float32))
        return torch.cat([x, torch.eye(len(PHASES))[p]])

    def run_episode(self, reset_seed, noise_rng, source, store=False) -> dict:
        """source: "frozen" (untouched policy), "warmup" (frozen noise, clipped and stored) or "actor"."""
        cfg, env, itf = self.cfg, self.env, self.itf
        obs = env.reset(reset_seed)
        self.reward.reset(env)
        ret, decisions, t0 = 0.0, 0, env.t
        p = itf.phase(obs)
        x = self.features(obs, p)
        while not env.done:
            eps, xi = noise_rng.standard_normal(itf.D), noise_rng.standard_normal(itf.D)[:itf.k]
            if source == "actor":
                z = self.sac.act(x[None], torch.as_tensor(xi[None], dtype=torch.float32))[0].numpy()
            else:
                z = itf.frozen_z(p, eps)
            w = eps if source == "frozen" else itf.noise(z, p, eps)
            chunk = self.gen.decode(obs[None], w[None])[0].numpy()
            r, m = 0.0, 0
            for a in chunk:
                res = env.step(a)
                r += cfg.gamma ** m * (float(self.reward.step(env, a, res)) + cfg.reward_shift)
                m += 1
                if env.done:
                    break
            obs, ret, decisions = res.obs, ret + r, decisions + 1
            p = itf.phase(obs)
            x2 = self.features(obs, p)
            if store:                                        # a time limit is not a real end, so it still bootstraps
                self.replay.add(x, torch.as_tensor(z, dtype=torch.float32), r, 0.0 if res.terminated else cfg.gamma ** m, x2)
            x = x2
        return dict(success=bool(env.success_seen), length=env.t - t0, decisions=decisions, final_phase=PHASES[p])

    def evaluate(self, n, source="actor"):
        t = time.time()
        eps = [self.run_episode(self.streams.int_seed("evaluation", e, 0), self.streams.np_gen("evaluation", e, 1), source)
               for e in range(n)]
        k = sum(e["success"] for e in eps)
        row = dict(steps=self.steps, n=n, success=k / n, wilson95=wilson_interval(k, n), mean_length=float(np.mean([e["length"] for e in eps])),
                   outcomes="".join("1" if e["success"] else "0" for e in eps),
                   failures={ph: sum(not e["success"] and e["final_phase"] == ph for e in eps) for ph in PHASES})
        self._log("evals.jsonl", row)
        self.wall["evaluate"] += time.time() - t
        return row

    # ------------------------------------------------------------------ files
    def _log(self, name, row):
        with open(self.dir / name, "a") as f:
            f.write(json.dumps(row) + "\n")

    def _save(self):
        _write(self.dir / "checkpoint.pt", dict(sac=self.sac.state_dict(), replay=self.replay.state_dict(), steps=self.steps,
               episode=self.episode, next_eval=self.next_eval, next_ckpt=self.next_ckpt, wall=self.wall,
               n_logs={n: len(_lines(self.dir / n)) for n in ("evals.jsonl", "episodes.jsonl")}))

    def _start(self):
        manifest = dict(config=dataclasses.asdict(self.cfg), interface=dict(sha256=self.itf.sha256(), k=self.itf.k, **self.itf.meta),
                        code=code_state(), versions=versions(), generator=self.gen.manifest() if hasattr(self.gen, "manifest") else {},
                        reward=self.reward.manifest(), seeds=self.streams.manifest())
        f = self.dir / "manifest.json"
        if not f.exists():
            check_reset_seeds(self.streams, 1, 5000, max(self.cfg.eval_episodes, self.cfg.final_eval_episodes))
            self.dir.mkdir(parents=True, exist_ok=True)
            _write(f, manifest)
            return
        old = json.loads(f.read_text())
        for key in ("config", "interface"):
            if old[key] != json.loads(json.dumps(manifest[key])):
                raise RuntimeError(f"{self.dir} belongs to a run with a different {key}")
        if (self.dir / "checkpoint.pt").exists():
            s = torch.load(self.dir / "checkpoint.pt", weights_only=False)      # written by this program only
            self.sac.load_state_dict(s["sac"]); self.replay.load_state_dict(s["replay"])
            self.steps, self.episode, self.next_eval, self.next_ckpt = s["steps"], s["episode"], s["next_eval"], s["next_ckpt"]
            self.wall = s["wall"]
        kept = s["n_logs"] if (self.dir / "checkpoint.pt").exists() else {"evals.jsonl": 0, "episodes.jsonl": 0}
        for n, c in kept.items():                                               # drop log lines after the checkpoint
            rows = _lines(self.dir / n)[:c]
            (self.dir / n).write_text("".join(json.dumps(r) + "\n" for r in rows))

    # ------------------------------------------------------------------ main loop
    def run(self, stop_after_steps=None) -> dict | None:
        cfg = self.cfg
        if (self.dir / "summary.json").exists():
            return json.loads((self.dir / "summary.json").read_text())
        self._start()
        if self.steps == 0:
            self.evaluate(cfg.eval_episodes, "frozen")
        while self.steps < cfg.budget_steps:
            t = time.time()
            ep = self.run_episode(self.streams.int_seed("environment", 0, self.episode), self.streams.np_gen("policy_noise", self.episode),
                                  "warmup" if self.steps < cfg.warmup_steps else "actor", store=True)
            self.steps += ep["length"]; self.episode += 1
            self.wall["simulate"] += time.time() - t
            t, stats = time.time(), {}
            if self.steps >= cfg.warmup_steps:
                for _ in range(cfg.updates_per_decision * ep["decisions"]):
                    stats = self.sac.update(*self.replay.sample(cfg.batch))
            self.wall["learn"] += time.time() - t
            self._log("episodes.jsonl", dict(episode=self.episode, steps=self.steps, **ep, **{k: float(v) for k, v in stats.items()}))
            if self.steps >= self.next_eval and self.steps < cfg.budget_steps:
                self.evaluate(cfg.eval_episodes)
                self.next_eval = (self.steps // cfg.eval_every + 1) * cfg.eval_every
            if self.steps >= self.next_ckpt:
                self.next_ckpt = (self.steps // cfg.checkpoint_every + 1) * cfg.checkpoint_every
                self._save()
            if stop_after_steps and self.steps >= stop_after_steps:
                return None
        self.evaluate(cfg.final_eval_episodes)
        ev = _lines(self.dir / "evals.jsonl")
        out = dict(config=dataclasses.asdict(cfg), k=self.itf.k, steps=self.steps, episodes=self.episode, wall_seconds=self.wall,
                   success_auc=normalized_auc([e["steps"] for e in ev], [e["success"] for e in ev], cfg.budget_steps, 0.0, 1.0),
                   final_success=ev[-1]["success"], start_success=ev[0]["success"], evals=ev,
                   actor_parameters=sum(p.numel() for p in self.sac.actor.parameters()))
        torch.save(self.sac.actor.state_dict(), self.dir / "actor.pt")
        _write(self.dir / "summary.json", out)
        (self.dir / "checkpoint.pt").unlink(missing_ok=True)
        return out
