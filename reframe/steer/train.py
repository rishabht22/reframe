"""One adaptation run: a frozen policy, one steering interface, one objective, one seed.

The interaction budget counts low-level simulator steps of training episodes. Every method starts from the same source rollouts of
the frozen policy (reported separately), sees the same reset seeds, and does the same number of gradient steps per environment
step. Runs save their state at every evaluation and continue from it exactly.
"""
from __future__ import annotations

import json
import os
import pickle
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .agent import AgentConfig, Replay
from .fast import FastAgent
from .interface import ResidualInterface, load_interface
from .objectives import OBJECTIVES
from .phases import N_PHASES, RULES
from .rollout import Policy, shift_object
from .seeds import episode_seeds


@dataclass
class RunConfig:
    ckpt: str
    objective: str
    interface: str                       # path of a saved interface (.npz)
    seed: int
    budget: int = 0                      # low-level simulator steps of online adaptation, after the offline stage
    source: str = ""                     # pickled base rollouts that fill the replay buffer
    source_episodes: int = 100
    critic_updates: int = 5000           # offline stage: gradient steps on the source rollouts for the critic alone,
    actor_updates: int = 5000            # then for critic and actor. Without source rollouts the frozen policy is evaluated
    save_every: int = 20_000
    eval_episodes: int = 200             # after the offline stage, and again after the online stage
    eval_offline: bool = True            # False when the same offline stage has its own run
    eval_mean: bool = False              # also evaluate the actor's mean (its noise is too short, so the policy often stalls)
    split: str = "dev"                   # "dev" (pilots) or "main" (registered runs): disjoint reset seeds
    agent: AgentConfig = field(default_factory=AgentConfig)


class Runner:
    def __init__(self, cfg: RunConfig, out: Path):
        self.cfg, self.out = cfg, Path(out)
        self.pol = Policy(cfg.ckpt)
        self.task = self.pol.task
        self.obj = OBJECTIVES[self.task][cfg.objective]
        self.itf, self.rule = load_interface(cfg.interface), RULES[self.task]
        from reframe.envs.fast_env import FastLowdimEnv
        self.env = FastLowdimEnv(self.task, max_episode_steps=self.obj.max_steps)
        self.residual = isinstance(self.itf, ResidualInterface)
        self.ds = 23 + 1 + N_PHASES + (self.pol.D if self.residual else 0)
        self.agent = FastAgent(self.ds, self.itf.k, self.pol.D, cfg.agent, seed=cfg.seed)
        self.replay = Replay(self.ds, self.itf.k, self.pol.D, cfg.agent.n_cached)
        ss = np.random.SeedSequence([cfg.seed, 2026])
        self.rng_noise, self.rng_batch, self.rng_cache = (np.random.default_rng(s) for s in ss.spawn(3))
        tr, ev = ("dev_train", "dev_eval") if cfg.split == "dev" else ("train", "eval")
        self.train_seeds = episode_seeds(tr, 5000, cfg.seed)
        self.eval_seeds = episode_seeds(ev, cfg.eval_episodes, cfg.seed)
        self.steps, self.episodes, self.debt, self.next_save, self.wall = 0, 0, 0.0, cfg.save_every, 0.0
        self.stats = {}

    # ------------------------------------------------------------------------------------------------ data
    def features(self, obs, t) -> np.ndarray:
        """What the actor and critic see: normalised observation, elapsed time, and the phase as a one-hot vector."""
        ph = np.zeros(N_PHASES, np.float32)
        ph[int(self.rule(obs))] = 1
        return np.concatenate([self.pol.normalize(obs), [min(t / self.obj.max_steps, 1.0)], ph]).astype(np.float32)

    def store(self, steered: list, n_decisions: int, reward: float):
        """Turn the steered decisions of one finished episode into transitions that span ``n_step`` steered decisions."""
        g = self.cfg.agent.gamma
        n = self.cfg.agent.n_step
        for m, d in enumerate(steered):
            if m + n < len(steered):
                nxt = steered[m + n]
                r, disc, s2 = 0.0, g ** (nxt["i"] - d["i"]), nxt["s"]
            else:
                r, disc, s2 = reward * g ** (n_decisions - 1 - d["i"]), 0.0, d["s"]
            self.replay.add(s=d["s"], z=d["z"], a=d["a"], r=r, disc=disc, s2=s2, zc=d["zc"], ac=d["ac"])

    def decide(self, obs, i, t, mode, rng, cache=True, past=None):
        """Action chunk and (if this phase is steered) the record of decision ``i`` at low-level step ``t``. ``past`` holds the
        noise and the chunk of a recorded decision of the frozen policy, and optionally the further decoded draws."""
        ph = int(self.rule(obs))
        on = bool(self.itf.active[ph])
        eps = rng.standard_normal(self.pol.D)
        s = self.features(obs, t) if on else None
        if self.residual:
            return self.correct(obs, s, eps, rng, i, mode, past)
        xi = self.itf.project(eps, ph)           # an untrained actor returns eps, so methods differ only where they steer
        if past is not None:
            w = past[0].astype(np.float64)
        else:
            w = self.itf.compose(self.agent.act(s, None if mode else xi), ph, eps) if on else eps
        n = self.cfg.agent.n_cached
        extra = self.rng_cache.standard_normal((n, self.pol.D)) if (cache and on and self.agent.hyper.aliased) else None
        if past is not None and (extra is None or len(past) == 4):
            a, chunk = past[1][None], [None]
            if extra is not None:
                extra, a = past[2][:n].astype(np.float64), np.concatenate([a, past[3][:n]])
        else:
            a, chunk = self.pol.decode(obs, w if extra is None else np.concatenate([w[None], extra]))
        rec = None
        if on:
            zc = np.zeros((self.cfg.agent.n_cached, self.itf.k)) if extra is None else self.itf.project(extra, ph)
            ac = np.zeros((self.cfg.agent.n_cached, self.pol.D)) if extra is None else a[1:]
            rec = dict(i=i, s=s, z=self.itf.project(w, ph), a=a[0], zc=zc, ac=ac)
        return chunk[0], rec

    def correct(self, obs, s, w, rng, i, mode, past):
        """Residual baseline: decode the frozen policy's own noise, then add the actor's correction (none in source rollouts).
        The action critic is distilled on random corrections of the same proposed chunk, which needs no decoding."""
        a, chunk = self.pol.decode(obs, w) if past is None else (past[1][None], [None])
        if s is None:
            return chunk[0], None
        s, n = np.concatenate([s, a[0]]), self.cfg.agent.n_cached
        add = lambda z: np.clip(a + np.float32(self.itf.scale) * np.atleast_2d(z).astype(np.float32), -1, 1)
        if past is not None:
            z = np.zeros(self.itf.k)
        else:
            z = self.agent.act(s, None if mode else rng.standard_normal(self.itf.k))
        zc, act = self.rng_cache.standard_normal((n, self.itf.k)), add(z)
        return self.pol.to_env(act)[0], dict(i=i, s=s, z=z, a=act[0], zc=zc, ac=add(zc))

    def load_source(self):
        """Fill the replay buffer with source rollouts of the frozen policy, relabelled with this objective."""
        with open(self.cfg.source, "rb") as f:
            eps = pickle.load(f)[: self.cfg.source_episodes]
        for e in eps:
            T = self.obj.max_steps
            ok = e["success"] and e["length"] <= T
            r = self.obj.reward(self.task, e["obs"][-1], ok)
            starts = [t for t in e["start"] if t < T]
            recs = [self.decide(e["obs"][t], i, t, False, self.rng_cache, past=tuple(e[q][i] for q in ("w", "a", "wx", "ax") if q in e))[1] for i, t in enumerate(starts)]
            self.store([d for d in recs if d is not None], len(starts), r)
        self.source_steps = int(sum(min(e["length"], self.obj.max_steps) for e in eps))

    # ------------------------------------------------------------------------------------------------ episodes
    def episode(self, seed, rng, mode=False, train=False, offset=None, hook=None) -> dict:
        """One episode. Training episodes end at the objective's time limit. Evaluation episodes run to the benchmark's limit, so that
        success on the original task stays visible under every objective. ``offset`` [3] is a constant error of the observed object
        position (phase rule, actor and policy see it). ``hook(t, obs, phase, noise_kl)`` is called at every decision and at the end."""
        self.env.max_episode_steps = self.obj.max_steps if train else self.pol.max_steps
        see = (lambda o: o) if offset is None else (lambda o: shift_object(o, offset))
        obs, t, i, steered, done = self.env.reset(seed), 0, 0, [], False
        ph_n = np.zeros(N_PHASES, int)
        path, last, kl = 0.0, obs[:3].copy(), np.zeros(N_PHASES)
        while not done:
            ph = int(self.rule(see(obs)))
            ph_n[ph] += 1
            chunk, rec = self.decide(see(obs), i, t, mode, rng, cache=train)
            step_kl = self.agent.last_kl if rec is not None and not self.residual else 0.0
            kl[ph] += step_kl
            if hook:
                hook(t, obs, ph, step_kl)
            if rec is not None and train:
                steered.append(rec)
            for u in chunk:
                r = self.env.step(u)
                t += 1
                path += float(np.linalg.norm(r.obs[:3] - last))
                last = r.obs[:3].copy()
                done = r.terminated or r.truncated
                if done:
                    break
            obs = r.obs
            i += 1
        if hook:
            hook(t, obs, int(self.rule(see(obs))), 0.0)
        rew = self.obj.reward(self.task, obs, bool(r.success and t <= self.obj.max_steps))
        if train:
            self.store(steered, i, rew)
        return dict(seed=int(seed), objective=rew, success=bool(r.success), length=t, decisions=i, steered=len(steered) if train else None,
                    path=round(path, 4), phase=ph_n.tolist(), kl=kl.round(3).tolist(), final_phase=int(self.rule(see(obs))),
                    goal_dist=round(float(np.linalg.norm(obs[9:11] - np.asarray(self.rule.goal))), 4))

    def evaluate(self, n):
        if not n:
            return
        for mode in (False, True) if self.cfg.eval_mean else (False,):
            rows = [replay(self, s, mode=mode) for s in self.eval_seeds[:n]]
            self.log("eval.jsonl", [dict(steps=self.steps, mode="mean" if mode else "sample", **r) for r in rows])

    # ------------------------------------------------------------------------------------------------ bookkeeping
    def log(self, name, rows):
        with open(self.out / name, "a") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)

    def save(self):
        st = dict(agent=self.agent.state(), replay=self.replay.state(), counters=(self.steps, self.episodes, self.debt, self.next_save, self.wall),
                  rng=[r.bit_generator.state for r in (self.rng_noise, self.rng_batch, self.rng_cache)],
                  logs={n: (self.out / n).stat().st_size for n in ("train.jsonl", "eval.jsonl") if (self.out / n).exists()})
        tmp = self.out / "state.tmp"
        with open(tmp, "wb") as f:
            pickle.dump(st, f)
        os.replace(tmp, self.out / "state.pkl")

    def restore(self):
        with open(self.out / "state.pkl", "rb") as f:
            st = pickle.load(f)
        self.agent.load(st["agent"]); self.replay.load(st["replay"])
        self.steps, self.episodes, self.debt, self.next_save, self.wall = st["counters"]
        for r, s in zip((self.rng_noise, self.rng_batch, self.rng_cache), st["rng"]):
            r.bit_generator.state = s
        for n in ("train.jsonl", "eval.jsonl"):          # drop rows written after the saved state
            if (self.out / n).exists():
                os.truncate(self.out / n, st["logs"].get(n, 0))

    def run(self):
        c = self.cfg
        if (self.out / "done.json").exists():
            return
        self.out.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        if (self.out / "state.pkl").exists():
            self.restore()
            t0 -= self.wall
        else:
            for n in ("train.jsonl", "eval.jsonl"):
                (self.out / n).write_text("")
            if c.source:
                self.load_source()
            (self.out / "config.json").write_text(json.dumps(dict(
                config=asdict(c), interface=self.itf.manifest(), objective=asdict(self.obj), generator=self.pol.gen.manifest(),
                source_steps=getattr(self, "source_steps", 0), source_transitions=self.replay.n, code=code_version()), indent=1, default=str))
            if c.source:
                self.learn(c.critic_updates, critic_only=True)
                self.learn(c.actor_updates)
            self.evaluate(c.eval_episodes if c.eval_offline else 0)
            self.wall = time.time() - t0
            if c.budget:
                self.save()
        while self.steps < c.budget:
            ep = self.episode(self.train_seeds[self.episodes], self.rng_noise, train=True)
            self.episodes += 1
            self.steps += ep["length"]
            self.learn(ep["decisions"] * c.agent.updates_per_decision)
            self.log("train.jsonl", [dict(episode=self.episodes, steps=self.steps, **ep, **self.stats)])
            if self.steps >= self.next_save or self.steps >= c.budget:
                if self.steps >= c.budget:
                    self.evaluate(c.eval_episodes)
                self.next_save = (self.steps // c.save_every + 1) * c.save_every
                self.wall = time.time() - t0
                self.save()
        (self.out / "done.json").write_text(json.dumps(dict(steps=self.steps, episodes=self.episodes, updates=self.agent.updates, wall_s=self.wall, stats=self.stats)))
        (self.out / "state.pkl").unlink(missing_ok=True)
        np.savez(self.out / "actor.npz", pi=self.agent.arr["pi"][: self.agent.arr["pi"].size // 3])

    def learn(self, amount, critic_only=False):
        self.debt += amount
        n = int(self.debt)
        self.debt -= n
        if n and self.replay.n:
            tot = {}
            for _ in range(n):
                for k, v in self.agent.update(self.replay, self.rng_batch, critic_only).items():
                    tot[k] = tot.get(k, 0.0) + v
            self.stats = {k: round(v / n, 5) for k, v in tot.items()}
            if not np.isfinite(self.agent.arr["pi"]).all():
                raise FloatingPointError(f"{self.out}: actor parameters are not finite")


def load_run(out: Path) -> Runner:
    """A finished run, ready for more evaluation episodes."""
    c = json.loads((out / "config.json").read_text())["config"]
    r = Runner(RunConfig(**{**c, "agent": AgentConfig(**c["agent"])}), out)
    pi = np.load(out / "actor.npz")["pi"]
    r.agent.arr["pi"][:pi.size] = pi
    return r


def replay(r: Runner, seed, **kw) -> dict:
    """The evaluation episode of a run with this seed, with the same noise."""
    return r.episode(seed, np.random.default_rng([seed, 11]), **kw)


def code_version() -> dict:
    import subprocess
    root = Path(__file__).resolve().parents[2]
    git = lambda *a: subprocess.run(["git", "-C", str(root), *a], capture_output=True, text=True).stdout.strip()
    return dict(commit=git("rev-parse", "HEAD"), dirty=bool(git("status", "--porcelain", "--", "reframe", "scripts")))
