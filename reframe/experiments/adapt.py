"""Target adaptation: mean-shift PPO on a frozen generator with evaluation, exact resume and a run manifest.

Pipeline per run (PDF p.8, p.16-17, DECISIONS D-006, D-011):
  * ``n_envs`` simulator slots (one process each) step in lock-step; the main process runs the actor, critic and
    the frozen generator in batches.  One PPO update = ``decisions_per_update`` latent decisions.
  * The budget counts low-level simulator actions of TRAINING episodes only, summed from the true executed step
    count m of every chunk.  Training stops after the first update whose end is at or beyond ``budget_steps`` (the
    last update is never truncated, so the total can exceed the budget by less than one update; the actual
    count is recorded and the statistics clip the learning curve to the budget).
  * Evaluation (not charged to the budget) runs on the current stochastic steering policy at step 0, whenever
    training crosses a multiple of ``eval_every`` low-level steps, and at the end (``final_eval_episodes``).  The
    actual training step count is recorded.  Evaluation episodes use fixed seeds that are the same at every
    evaluation, for every method (named stream "evaluation").
  * Every update ends with an atomic checkpoint.  Resume reloads it (including every simulator slot, RNG streams
    and optimiser state) and reproduces an uninterrupted run exactly on CPU.

Reward access goes through ``reframe.envs.rewards.Registry.get(reward_id, role)`` (role guard: a "train" job cannot
read validation/test IDs).  A registry ID becomes a per-step reward r_t = w1 dp_t + w2 1[first success under the
criterion] - w3 e_t - w4 computed from the raw geometry (``RegistryReward``).  The registry has no plain
benchmark-success ID, so the ORIGINAL success reward is the local source objective ``success_original``
(split "train"; 1 at the step the benchmark success holds, 0 otherwise), subject to the same role check.
"""
from __future__ import annotations

import collections
import hashlib
import importlib
import json
import math
import os
import platform
import subprocess
import threading
import time
import traceback
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

from reframe.envs.chunk import ChunkTransition
from reframe.paths import RUNS_ROOT as _RUNS_ROOT
from reframe.phase.objectives import OBJECTIVES
from reframe.steering.networks import build_networks
from reframe.steering.policy import LatentSteering, file_sha256, gaussian_logp, kl_to_prior, load_steering
from reframe.steering.ppo import PPO, PPOConfig, compute_gae

RUNS_ROOT = _RUNS_ROOT / "adapt"
STREAM_NAMES = ("environment", "evaluation", "policy_noise", "network_init", "minibatch", "map_init",
                "probe_noise", "continuation")
REPO = Path(__file__).resolve().parents[2]


# ====================================================================== seeds (D-011)
class SeedStreams:
    """Named independent streams from numpy SeedSequence.

    entropy = [seed, H(target_id)] with the target id = "<checkpoint>|<reward id>"; the method is NOT part of the
    entropy, so every stream is shared across methods for a given (seed, target); methods differ only in what they
    do with the numbers.  Stream i is ``SeedSequence(entropy, spawn_key=(i, *index))``.
    """

    def __init__(self, seed: int, target_id: str):
        self.seed, self.target_id = int(seed), target_id
        self.entropy = [self.seed, int(hashlib.sha256(target_id.encode()).hexdigest()[:8], 16)]

    def seq(self, name: str, *index: int) -> np.random.SeedSequence:
        return np.random.SeedSequence(self.entropy, spawn_key=(STREAM_NAMES.index(name), *map(int, index)))

    def int_seed(self, name: str, *index: int) -> int:
        """Deterministic 32-bit seed (robosuite reseeds numpy with a 32-bit value)."""
        return int(self.seq(name, *index).generate_state(1, dtype=np.uint32)[0])

    version = 1

    def stream(self, name: str, *index: int):
        from reframe.experiments.seeding import TorchStream
        return TorchStream(self.torch_gen(name, *index))

    def torch_gen(self, name: str, *index: int) -> torch.Generator:
        s = self.seq(name, *index).generate_state(2, dtype=np.uint64)
        return torch.Generator().manual_seed(int(s[0] % np.uint64(2 ** 62)))

    def manifest(self) -> dict:
        return dict(version=1, entropy=self.entropy, target_id=self.target_id,
                    streams={n: dict(spawn_key_prefix=[i]) for i, n in enumerate(STREAM_NAMES)},
                    note="stream i = SeedSequence(entropy, spawn_key=(i, *index)); shared across methods")


# ====================================================================== reward interface
class SuccessRewardStub:
    """Original benchmark success reward (sparse), a local source objective: the registry has no plain-success ID."""
    id, role = "success_original", "train"

    def reset(self, env): pass
    def step(self, env, action, res): return float(res.success)
    def manifest(self): return dict(id=self.id, role=self.role, definition="1 at the step the benchmark success holds, else 0",
                                    source="local source objective (not a registry entry)")
    def state(self): return {}
    def load_state(self, s): pass


_STUB_IDS = {"success_original": ("train", SuccessRewardStub)}
_STUB_IDS |= OBJECTIVES                                 # the redesign's objectives, reframe/phase/objectives.py
_ALLOWED = {"train": {"train"}, "validation": {"train", "validation"}, "test": {"train", "validation", "test"}}


class RegistryReward:
    """Per-step reward of a registry objective, computed through the SAME functions as the offline path.

    The reward at low-level step t is ``RewardSpec.step_rewards(trace[:t+1])[t]`` where ``trace`` is the
    ``FeatureRecorder`` trace of the episode so far (all channels, the criterion success and the deadline need only
    the past, so the prefix value equals the value in the full offline trace).  Nothing of the formula is
    re-implemented here.  Per-episode state (the recorder rows/actions and the step count) is part of
    ``state()``/``load_state()``, so resume in the middle of an episode is exact.  Unknown success kinds, missing
    criterion parameters and weights without a matching channel raise at construction.
    """

    def __init__(self, spec, registry_digest: str = ""):
        from reframe.envs import rewards as R
        self.R, self.spec, self.digest = R, spec, registry_digest
        self.id, self.role = spec.id, spec.split
        if len(spec.weights) != R.N_CH:
            raise ValueError(f"{spec.id}: {len(spec.weights)} weights for {R.N_CH} channels {R.CHANNELS}")
        # validate the criterion kind and its parameters now (a dummy one-step success trace), not at the first success
        z = np.zeros((1, 3))
        R.criterion_success(spec.success_kind, spec.success_params,
                            dict(success=np.ones(1), obj_pos=z, target_pos=z), dict(region_half=[1.0, 1.0], floor=0.0))
        self.rec = None
        self.consts = None
        self.env = None
        self.t = 0

    def reset(self, env):
        R = self.R
        self.env = env
        self.rec = R.FeatureRecorder(env, dict(self.spec.task_cfg["progress"]))
        self.consts = R.task_constants(env)
        self.t = 0

    def step(self, env, action, res):
        self.rec.record(action)
        self.t += 1
        return float(self.spec.step_rewards(self.rec.arrays(), self.consts)[-1])

    def manifest(self):
        return dict(id=self.id, role=self.role, weights=list(self.spec.weights), success_kind=self.spec.success_kind,
                    success_params=self.spec.success_params, registry_sha256=self.digest)

    def state(self):
        r = self.rec
        if r is None:
            return {}
        return dict(rows=list(r.rows), actions=list(r.actions), start=r.start, start_stage=r.start_stage, t=self.t,
                    consts=self.consts)

    def bind(self, env):
        self.env = env

    def load_state(self, s):
        R = self.R
        if not s:
            return
        rec = object.__new__(R.FeatureRecorder)
        rec.renv = self.env
        rec.task, rec.cfg = self.spec.task, dict(self.spec.task_cfg["progress"])
        rec.rows, rec.actions, rec.start, rec.start_stage = list(s["rows"]), list(s["actions"]), s["start"], s["start_stage"]
        rec.da = len(rec.actions[0]) if rec.actions else 7
        self.rec, self.t, self.consts = rec, s["t"], s["consts"]


_REGISTRY = None


def get_reward(reward_id: str, job_role: str):
    """Role-guarded access: registry IDs through ``Registry.get``; ``success_original`` through the local source stub."""
    global _REGISTRY
    if reward_id in _STUB_IDS:
        if job_role not in _ALLOWED:
            raise ValueError(f"unknown job role {job_role!r}")
        role, cls = _STUB_IDS[reward_id]
        if role not in _ALLOWED[job_role]:
            raise PermissionError(f"a {job_role!r} job may not use the {role!r} reward {reward_id!r}")
        return cls()
    from reframe.envs.rewards import Registry
    if _REGISTRY is None:
        _REGISTRY = Registry.load()
    return RegistryReward(_REGISTRY.get(reward_id, job_role), _REGISTRY.digest())


# ====================================================================== environment wrapper
class RewardedChunkEnv:
    """Chunk environment with a pluggable per-step reward.  Same chunk semantics as ``reframe.envs.ChunkEnv``:
    reward = sum_{i<m} gamma^i r_i, discount = gamma^m with m the executed steps, termination ends the chunk."""

    def __init__(self, env, reward_spec: dict, gamma: float, he: int):
        self.env, self.gamma, self.he = env, gamma, he
        self.reward_spec = reward_spec
        self.reward_fn = get_reward(reward_spec["id"], reward_spec["role"])
        self._saved_reward_fn = None
        self.train_steps = 0   # executed low-level actions outside evaluation
        self.eval_mode = False
        self._saved = None

    def reset(self, seed):
        obs = self.env.reset(seed)
        self.reward_fn.reset(self.env)
        return obs

    def step_chunk(self, chunk) -> ChunkTransition:
        chunk = np.asarray(chunk)
        he = self.he
        R, m, obs, rewards = 0.0, 0, None, []
        success = term = trunc = False
        for i in range(he):
            a = chunk[i]
            res = self.env.step(a)
            r = float(self.reward_fn.step(self.env, a, res))
            R += (self.gamma ** i) * r
            rewards.append(r)
            m += 1
            obs = res.obs
            success |= res.success
            term, trunc = res.terminated, res.truncated
            if term or trunc:
                break
        if not self.eval_mode:
            self.train_steps += m
        return ChunkTransition(obs, R, self.gamma ** m, m, term, trunc, success, rewards)

    # -- snapshots (training state incl. reward-function state)
    def snapshot(self):
        from reframe.envs.snapshot import take_snapshot
        st = getattr(self.reward_fn, "state", lambda: {})()
        return dict(sim=take_snapshot(self.env), reward=st, train_steps=self.train_steps)

    def restore(self, snap):
        from reframe.envs.snapshot import restore_snapshot
        if self.env.last_obs is None:   # a fresh instance has no populated observable caches until its first reset
            self.env.reset(0)
        restore_snapshot(self.env, snap["sim"])
        getattr(self.reward_fn, "bind", lambda e: None)(self.env)
        getattr(self.reward_fn, "load_state", lambda s: None)(snap["reward"])
        self.train_steps = snap["train_steps"]

    def begin_eval(self):
        self._saved = self.snapshot()
        self._saved_reward_fn = self.reward_fn
        self.reward_fn = get_reward(self.reward_spec["id"], self.reward_spec["role"])
        self.eval_mode = True

    def end_eval(self):
        self.reward_fn = self._saved_reward_fn
        self.restore(self._saved)
        self._saved = self._saved_reward_fn = None
        self.eval_mode = False


def make_robomimic_env(task, max_episode_steps, gamma, he, reward_id, job_role, model_seed=0, **_):
    from reframe.envs import RobomimicLowdimEnv
    env = RobomimicLowdimEnv(task, max_episode_steps=max_episode_steps, terminate_on_success=True, model_seed=model_seed)
    return RewardedChunkEnv(env, dict(id=reward_id, role=job_role), gamma, he)


def _resolve(path: str):
    mod, fn = path.split(":")
    return getattr(importlib.import_module(mod), fn)


# ====================================================================== vector environment
def _worker_main(conn, factory: str, kwargs: dict):
    try:
        os.environ["OMP_NUM_THREADS"] = "1"
        torch.set_num_threads(1)
        env = _resolve(factory)(**kwargs)
        conn.send(("ok", None))
        while True:
            cmd, arg = conn.recv()
            if cmd == "close":
                break
            if cmd == "reset":
                out = env.reset(arg)
            elif cmd == "step":
                tr = env.step_chunk(arg)
                out = (tr, env.train_steps)
            elif cmd == "snapshot":
                out = env.snapshot()
            elif cmd == "restore":
                env.restore(arg); out = None
            elif cmd == "begin_eval":
                env.begin_eval(); out = None
            elif cmd == "end_eval":
                env.end_eval(); out = None
            else:
                raise ValueError(cmd)
            conn.send(("ok", out))
    except BaseException:
        try:
            conn.send(("err", traceback.format_exc()))
        except Exception:
            pass


class ProcVecEnv:
    """One spawned process per slot; commands are sent to all slots first, then collected (true parallelism)."""

    def __init__(self, n, factory, kwargs):
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        self.n, self.conns, self.procs = n, [], []
        for _ in range(n):
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker_main, args=(b, factory, kwargs), daemon=True)
            p.start()
            self.conns.append(a); self.procs.append(p)
        for c in self.conns:
            self._get(c)

    @staticmethod
    def _get(c):
        tag, val = c.recv()
        if tag == "err":
            raise RuntimeError("env worker failed:\n" + val)
        return val

    def call(self, cmd, args: dict):
        """args: slot -> argument.  Returns slot -> result."""
        for s, a in args.items():
            self.conns[s].send((cmd, a))
        return {s: self._get(self.conns[s]) for s in args}

    def close(self):
        for c in self.conns:
            try:
                c.send(("close", None))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()


class SerialVecEnv:
    """In-process slots, same interface (tests, debugging)."""

    def __init__(self, n, factory, kwargs):
        self.n = n
        self.envs = [_resolve(factory)(**kwargs) for _ in range(n)]

    def call(self, cmd, args: dict):
        out = {}
        for s, a in args.items():
            e = self.envs[s]
            if cmd == "reset": out[s] = e.reset(a)
            elif cmd == "step": tr = e.step_chunk(a); out[s] = (tr, e.train_steps)
            elif cmd == "snapshot": out[s] = e.snapshot()
            elif cmd == "restore": e.restore(a); out[s] = None
            elif cmd == "begin_eval": e.begin_eval(); out[s] = None
            elif cmd == "end_eval": e.end_eval(); out[s] = None
            else: raise ValueError(cmd)
        return out

    def close(self):
        pass


# ====================================================================== config
@dataclass
class AdaptConfig:
    ckpt: str = "can_dppo_e5000"
    ddim_steps: int = 8
    reward_id: str = "success_original"
    job_role: str = "train"
    method: str = "full_mean"
    U_path: Optional[str] = None
    T_path: Optional[str] = None
    seed: int = 0
    budget_steps: int = 100_000
    n_envs: int = 8
    eval_every: int = 10_000
    eval_every_late: Optional[int] = None   # evaluation spacing once training passes eval_late_after steps
    eval_late_after: Optional[int] = None
    eval_episodes: int = 50
    final_eval_episodes: int = 100
    ckpt_every: int = 1
    he: Optional[int] = None
    model_seed: int = 0
    device: str = "cpu"
    torch_threads: int = 2
    seed_version: int = 1                  # 1: torch generators (finished runs); 2: numpy generators on the full SeedSequence (D-029)
    backend: str = "proc"
    env_factory: str = "reframe.experiments.adapt:make_robomimic_env"
    generator_factory: str = "reframe.experiments.adapt:load_registry_generator"
    residual_scale: Optional[float] = None  # set only for the residual-action baseline (reframe/phase/residual.py)
    ppo: PPOConfig = field(default_factory=PPOConfig)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["ppo"]["actor_hidden"] = list(d["ppo"]["actor_hidden"]); d["ppo"]["critic_hidden"] = list(d["ppo"]["critic_hidden"])
        return d

    def hash(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()

    @classmethod
    def from_dict(cls, d: dict) -> "AdaptConfig":
        d = dict(d)
        pd = dict(d.pop("ppo", {}))
        for k in ("actor_hidden", "critic_hidden"):
            if k in pd:
                pd[k] = tuple(pd[k])
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise KeyError(f"unknown config keys {sorted(unknown)}")
        pnames = {f.name for f in fields(PPOConfig)}
        if set(pd) - pnames:
            raise KeyError(f"unknown ppo keys {sorted(set(pd) - pnames)}")
        return cls(**d, ppo=PPOConfig(**pd))


def load_config(path=None, overrides=()) -> AdaptConfig:
    import yaml
    d = yaml.safe_load(open(path)) if path else {}
    for o in overrides:
        key, val = o.split("=", 1)
        val = yaml.safe_load(val)
        tgt = d
        parts = key.split(".")
        for p in parts[:-1]:
            tgt = tgt.setdefault(p, {})
        tgt[parts[-1]] = val
    return AdaptConfig.from_dict(d)


def load_registry_generator(cfg: AdaptConfig):
    from reframe.generators import load_generator
    g = load_generator(cfg.ckpt, ddim_steps=cfg.ddim_steps, device=cfg.device)
    if cfg.residual_scale is None:
        return g
    from reframe.phase.residual import ResidualGenerator
    return ResidualGenerator(g, cfg.residual_scale)


def env_kwargs_for(cfg: AdaptConfig, gen) -> dict:
    from reframe.generators import max_episode_steps, task_of
    he = cfg.he or gen.spec.horizon
    return dict(task=task_of(cfg.ckpt), max_episode_steps=max_episode_steps(cfg.ckpt), gamma=cfg.ppo.gamma, he=he,
                reward_id=cfg.reward_id, job_role=cfg.job_role, model_seed=cfg.model_seed)


# ====================================================================== manifest helpers
def _git(*a):
    return subprocess.check_output(["git", "-C", str(REPO), *a], text=True, stderr=subprocess.DEVNULL)


def code_state() -> dict:
    """Commit and dirty flag, captured at process start (before any work)."""
    try:
        commit = _git("rev-parse", "HEAD").strip()
        dirty_files = [l for l in _git("status", "--porcelain", "--", "reframe", "scripts", "configs", "pyproject.toml").splitlines()]
    except Exception:
        commit, dirty_files = None, None
    return dict(commit=commit, dirty=None if dirty_files is None else bool(dirty_files), dirty_files=dirty_files)


def source_hashes() -> dict:
    """SHA-256 (first 16 hex) of the source files of every ``reframe`` module imported so far, plus the driver script."""
    import sys
    files = {Path(m.__file__).resolve() for n, m in list(sys.modules.items())
             if (n == "reframe" or n.startswith("reframe.")) and getattr(m, "__file__", None)}
    files.add(REPO / "scripts" / "train_target.py")
    return {str(f.relative_to(REPO)): hashlib.sha256(f.read_bytes()).hexdigest()[:16] for f in sorted(files)
            if f.exists() and REPO in f.parents}


def versions() -> dict:
    out = dict(python=platform.python_version(), numpy=np.__version__, torch=torch.__version__)
    for m in ("robosuite", "mujoco", "scipy", "yaml"):
        try:
            out[m] = getattr(importlib.import_module(m), "__version__", "?")
        except Exception:
            pass
    return out


def hardware(device: str) -> dict:
    cpu = "?"
    try:
        cpu = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except Exception:
        pass
    hw = dict(host=platform.node(), cpu_model=cpu, cpu_count=os.cpu_count(), loadavg_at_start=os.getloadavg(),
              device=device, nice=os.nice(0), omp_threads=os.environ.get("OMP_NUM_THREADS"))
    if device.startswith("cuda") and torch.cuda.is_available():
        hw.update(gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda,
                  cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"))
    return hw


class PauseMeter(threading.Thread):
    """Estimates time this process was suspended (the GPU launcher pauses it with SIGSTOP): sum of the overshoot of a
    0.1 s ticker beyond 0.25 s.  An estimate; the launcher's own log has the exact figure."""

    def __init__(self):
        super().__init__(daemon=True)
        self.total, self._stop_evt = 0.0, threading.Event()

    def run(self):
        last = time.monotonic()
        while not self._stop_evt.wait(0.1):
            now = time.monotonic()
            gap = now - last - 0.1
            if gap > 0.25:
                self.total += gap
            last = now

    def stop(self):
        self._stop_evt.set()


def wilson(k, n, z=1.959964):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def _atomic_write(path: Path, writer):
    tmp = path.with_suffix(path.suffix + ".tmp")
    writer(tmp)
    os.replace(tmp, path)


def _read_jsonl(path: Path):
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []


# ====================================================================== the run
class AdaptRun:
    """One (target, method, seed) run.  ``run_dir`` must not exist unless ``resume=True``."""

    def __init__(self, cfg: AdaptConfig, run_dir, resume: bool = False, generator=None, steering: LatentSteering = None,
                 log=print):
        self.code0 = code_state()   # at process start, before any work
        self.cfg, self.run_dir, self.log = cfg, Path(run_dir), log
        self.resume = resume
        if resume:
            if not (self.run_dir / "run_start.json").exists():
                raise FileNotFoundError(f"cannot resume: {self.run_dir} has no run_start.json")
            if (self.run_dir / "done.json").exists():
                raise RuntimeError(f"{self.run_dir} already finished")
        elif self.run_dir.exists() and any(self.run_dir.iterdir()):
            raise FileExistsError(f"refusing to overwrite existing run directory {self.run_dir}")
        torch.set_num_threads(cfg.torch_threads)
        self.dev = torch.device(cfg.device)
        self.gen = generator if generator is not None else _resolve(cfg.generator_factory)(cfg)
        sp = self.gen.spec
        self.D, self.H, self.da, self.ds = sp.noise_dim, sp.horizon, sp.action_dim, sp.obs_dim
        self.he = cfg.he or self.H
        self.steer = steering if steering is not None else load_steering(self.D, cfg.U_path, cfg.T_path, cfg.device)
        self.k = self.steer.k
        if cfg.ppo.decisions_per_update % cfg.n_envs:
            raise ValueError("decisions_per_update must be divisible by n_envs")
        self.T_round = cfg.ppo.decisions_per_update // cfg.n_envs
        self.N = cfg.n_envs
        self.target_id = f"{cfg.ckpt}|{cfg.reward_id}"
        if cfg.seed_version == 2:
            from reframe.experiments.seeding import SeedStreamsV2
            self.streams = SeedStreamsV2(cfg.seed, self.target_id)
        elif cfg.seed_version == 1:
            self.streams = SeedStreams(cfg.seed, self.target_id)
        else:
            raise ValueError(f"unknown seed_version {cfg.seed_version}")
        self.actor, self.critic = build_networks(self.ds, self.k, int(self.streams.seq("network_init").generate_state(1)[0]),
                                                 cfg.ppo.actor_hidden, cfg.ppo.critic_hidden, cfg.ppo.learn_std,
                                                 cfg.ppo.init_log_std)
        self.actor.to(self.dev); self.critic.to(self.dev)
        self.mb_gen = self.streams.stream("minibatch")
        self.ppo = PPO(self.actor, self.critic, cfg.ppo, self.mb_gen, self.dev)
        self.noise_gen = self.streams.stream("policy_noise")
        # counters
        self.update_idx = 0
        self.steps = 0
        self.decisions = 0
        self.episodes_started = [0] * self.N
        self.episodes_done = 0
        self.next_eval_at = cfg.eval_every
        self.slot_obs = None
        self.slot_ret = np.zeros(self.N); self.slot_len = np.zeros(self.N, dtype=np.int64)
        self.pause_total = 0.0
        self.wall_total = 0.0
        self.vec = None
        self.src = {}
        self.seed_check = None

    # ------------------------------------------------------------------ files
    def p(self, name): return self.run_dir / name

    def _write_start(self):
        self.run_dir.mkdir(parents=True, exist_ok=True)
        cfg = self.cfg
        start = dict(
            code=dict(self.code0, source_sha256_16=self.src), config=cfg.to_dict(), config_hash=cfg.hash(), argv_started=time.time(),
            generator=self.gen.manifest() if hasattr(self.gen, "manifest") else {},
            steering=self.steer.manifest(), target_id=self.target_id, seeds=self.streams.manifest(), reset_seed_check=self.seed_check,
            reward=get_reward(cfg.reward_id, cfg.job_role).manifest(), versions=versions(), hardware=hardware(cfg.device),
            budget_accounting="training low-level steps only, summed from true executed chunk lengths; stop after the "
                              "first update ending at >= budget_steps; evaluation steps are logged separately",
            kl_rule="exact Gaussian KL(old||new) on the rollout batch; actor early-stops after the minibatch step that "
                    "exceeds kl_stop_factor*target_kl; no penalty term",
            eval_policy="stochastic steering policy (z = U mu + eps), eps from per-episode evaluation-stream generators")
        _atomic_write(self.p("run_start.json"), lambda t: t.write_text(json.dumps(start, indent=1, default=str)))

    def _check_resume(self):
        prev = json.loads(self.p("run_start.json").read_text())
        if prev["config_hash"] != self.cfg.hash():
            raise RuntimeError("refusing to resume: config hash differs from the original run")
        a, b = prev["code"]["source_sha256_16"], self.src
        if a != b:
            ch = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
            raise RuntimeError(f"refusing to resume: source changed since run start: {ch}")
        for key in ("U_sha256", "T_sha256"):
            if prev["steering"][key] != self.steer.manifest()[key]:
                raise RuntimeError(f"refusing to resume: {key} differs")
        g = prev.get("generator", {}).get("checkpoint_sha256")
        if g is not None and g != getattr(self.gen, "checkpoint_sha256", g):
            raise RuntimeError("refusing to resume: generator checkpoint hash differs")

    # ------------------------------------------------------------------ envs
    def _open_envs(self):
        kw = (env_kwargs_for(self.cfg, self.gen) if self.cfg.env_factory.endswith(":make_robomimic_env")
              else dict(getattr(self.gen, "env_kwargs", {})))
        self.vec = (ProcVecEnv if self.cfg.backend == "proc" else SerialVecEnv)(self.N, self.cfg.env_factory, kw)

    def _reset_slot(self, s, results=None):
        seed = self.streams.int_seed("environment", s, self.episodes_started[s])
        self.episodes_started[s] += 1
        self.slot_ret[s] = 0.0; self.slot_len[s] = 0
        return seed

    # ------------------------------------------------------------------ checkpoint
    def _save_ckpt(self):
        snaps = self.vec.call("snapshot", {s: None for s in range(self.N)})
        blob = dict(update_idx=self.update_idx, steps=self.steps, decisions=self.decisions,
                    episodes_started=list(self.episodes_started), episodes_done=self.episodes_done,
                    next_eval_at=self.next_eval_at, slot_obs=self.slot_obs, slot_ret=self.slot_ret, slot_len=self.slot_len,
                    noise_gen=self.noise_gen.get_state(), ppo=self.ppo.state_dict(), snaps=[snaps[s] for s in range(self.N)],
                    pause_total=self.pause_total, wall_total=self.wall_total, config_hash=self.cfg.hash())
        _atomic_write(self.p("ckpt.pt"), lambda t: torch.save(blob, t))
        # Normalise the live state through the very snapshot that was saved, so that a run that is resumed from this
        # checkpoint and one that continues are identical by construction (not only by the fidelity of restore).
        self.vec.call("restore", {s: snaps[s] for s in range(self.N)})

    def _load_ckpt(self):
        b = torch.load(self.p("ckpt.pt"), map_location="cpu", weights_only=False)
        if b["config_hash"] != self.cfg.hash():
            raise RuntimeError("checkpoint config hash mismatch")
        self.update_idx, self.steps, self.decisions = b["update_idx"], b["steps"], b["decisions"]
        self.episodes_started, self.episodes_done = list(b["episodes_started"]), b["episodes_done"]
        self.next_eval_at = b["next_eval_at"]
        self.slot_obs, self.slot_ret, self.slot_len = b["slot_obs"], b["slot_ret"], b["slot_len"]
        self.noise_gen.set_state(b["noise_gen"])
        self.ppo.load_state_dict(b["ppo"])
        self.pause_total, self.wall_total = b["pause_total"], b["wall_total"]
        self.vec.call("restore", {s: b["snaps"][s] for s in range(self.N)})
        # drop any log lines written after the checkpoint
        for name in ("train_log.jsonl", "eval_summary.jsonl", "eval_episodes.jsonl"):
            rows = [r for r in _read_jsonl(self.p(name)) if r["update"] <= self.update_idx]
            self.p(name).write_text("".join(json.dumps(r) + "\n" for r in rows))

    def _append(self, name, rows):
        with open(self.p(name), "a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

    # ------------------------------------------------------------------ policy step
    def _act(self, obs_np, eps, deterministic_mu=False):
        """obs_np [n, ds] float64 -> (obs_n, mu, ls, v?, z, y, logp, chunks[n, he, da] numpy)."""
        obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=self.dev)
        with torch.no_grad():
            obs_n = self.gen.normalize_obs(obs_t)
            mu = self.actor(obs_n)
            ls = self.actor.std_log()
            z, y = self.steer.compose(mu, ls, eps.to(self.dev))
            logp = gaussian_logp(y, mu, ls)
            x = self.steer.native(z, obs_n)
            a = self.gen.decode(obs_t, x)
        return obs_n, mu, ls, y, logp, a[:, :self.he].detach().cpu().numpy().astype(np.float64)

    # ------------------------------------------------------------------ rollout
    def _rollout(self):
        T, N = self.T_round, self.N
        buf = dict(obs=np.zeros((T, N, self.ds), np.float32), y=np.zeros((T, N, self.k), np.float32),
                   logp=np.zeros((T, N), np.float32), val=np.zeros((T, N)), R=np.zeros((T, N)), disc=np.zeros((T, N)),
                   term=np.zeros((T, N)), done=np.zeros((T, N)), nobs=np.zeros((T, N, self.ds), np.float32))
        ep_ret, ep_len, ep_succ, steps_this = [], [], [], 0
        t_env = t_pol = 0.0
        for t in range(T):
            t0 = time.perf_counter()
            eps = self.noise_gen.randn(N, self.D)
            obs_n, mu, ls, y, logp, chunks = self._act(self.slot_obs, eps)
            with torch.no_grad():
                v = self.critic(obs_n)
            t1 = time.perf_counter()
            res = self.vec.call("step", {s: chunks[s] for s in range(N)})
            t2 = time.perf_counter()
            t_pol += t1 - t0; t_env += t2 - t1
            buf["obs"][t] = obs_n.cpu().numpy(); buf["y"][t] = y.cpu().numpy(); buf["logp"][t] = logp.cpu().numpy()
            buf["val"][t] = v.cpu().numpy()
            final_obs = np.zeros((N, self.ds))
            resets = {}
            for s in range(N):
                tr, _ = res[s]
                buf["R"][t, s], buf["disc"][t, s] = tr.reward, tr.discount
                buf["term"][t, s], buf["done"][t, s] = float(tr.terminated), float(tr.done)
                final_obs[s] = tr.obs
                steps_this += tr.steps
                self.slot_ret[s] += sum(tr.rewards); self.slot_len[s] += tr.steps
                if tr.done:
                    ep_ret.append(self.slot_ret[s]); ep_len.append(int(self.slot_len[s])); ep_succ.append(bool(tr.success or tr.terminated))
                    self.episodes_done += 1
                    resets[s] = self._reset_slot(s)
                else:
                    self.slot_obs[s] = tr.obs
            with torch.no_grad():
                buf["nobs"][t] = self.gen.normalize_obs(torch.as_tensor(final_obs, dtype=torch.float32, device=self.dev)).cpu().numpy()
            if resets:
                new = self.vec.call("reset", resets)
                for s, o in new.items():
                    self.slot_obs[s] = o
            # cross-check the budget accounting against the workers' own counters
            self.decisions += N
        self.steps += steps_this
        worker_steps = sum(r[1] for r in res.values())
        return buf, dict(steps=steps_this, ep_ret=ep_ret, ep_len=ep_len, ep_succ=ep_succ, t_env=t_env, t_policy=t_pol,
                         worker_train_steps_last_round=worker_steps)

    # ------------------------------------------------------------------ update
    def _update(self, buf):
        with torch.no_grad():
            T, N = self.T_round, self.N
            nv = self.critic(torch.as_tensor(buf["nobs"].reshape(T * N, -1), device=self.dev)).cpu().numpy().reshape(T, N)
        adv, ret = compute_gae(buf["R"], buf["disc"], buf["term"], buf["done"], buf["val"], nv, self.cfg.ppo.gae_lambda)
        f = lambda a, dt=torch.float32: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=self.dev)
        B = T * N
        stats = self.ppo.update(f(buf["obs"].reshape(B, -1)), f(buf["y"].reshape(B, -1)), f(buf["logp"].reshape(B)),
                                f(adv.reshape(B)), f(ret.reshape(B)))
        stats["value_mean"] = float(buf["val"].mean()); stats["return_mean"] = float(ret.mean())
        return stats

    # ------------------------------------------------------------------ evaluation
    def _eval_noise(self, stream):
        """The policy's own random noise.  A residual controller is evaluated without its extra exploration noise."""
        if self.cfg.residual_scale is None:
            return stream.randn(self.D)
        d = self.D // 2
        return torch.cat([stream.randn(d), torch.zeros(d)])

    def evaluate(self, n_episodes: int, label: str) -> dict:
        t0 = time.perf_counter()
        N = self.N
        self.vec.call("begin_eval", {s: None for s in range(N)})
        queue = collections.deque(range(n_episodes))
        slot_ep, noise, acc = {}, {}, {}
        recs = []

        def start(s):
            e = queue.popleft()
            slot_ep[s] = e
            noise[s] = self.streams.stream("evaluation", e, 1)
            acc[s] = dict(ret=0.0, len=0, nd=0, pk=0.0, succ=False)
            return e, self.streams.int_seed("evaluation", e, 0)

        init = {}
        for s in range(min(N, n_episodes)):
            e, seed = start(s)
            init[s] = seed
        obs = {s: o for s, o in self.vec.call("reset", init).items()}
        while slot_ep:
            act = sorted(slot_ep)
            ob = np.stack([obs[s] for s in act])
            eps = torch.stack([self._eval_noise(noise[s]) for s in act])
            obs_n, mu, ls, y, logp, chunks = self._act(ob, eps)
            pk = kl_to_prior(mu, ls).cpu().numpy()
            res = self.vec.call("step", {s: chunks[i] for i, s in enumerate(act)})
            resets = {}
            for i, s in enumerate(act):
                tr, _ = res[s]
                a = acc[s]
                a["ret"] += sum(tr.rewards); a["len"] += tr.steps; a["nd"] += 1; a["pk"] += float(pk[i]); a["succ"] |= bool(tr.success)
                if tr.done:
                    e = slot_ep.pop(s)
                    recs.append(dict(update=self.update_idx, eval_label=label, train_steps=self.steps, episode=e,
                                     seed=self.streams.int_seed("evaluation", e, 0), success=bool(a["succ"]),
                                     ret=a["ret"], length=a["len"], decisions=a["nd"], prior_kl_mean=a["pk"] / a["nd"],
                                     final_obs=np.asarray(tr.obs, dtype=float).tolist()))
                    if queue:
                        e2, seed = start(s)
                        resets[s] = seed
                else:
                    obs[s] = tr.obs
            if resets:
                for s, o in self.vec.call("reset", resets).items():
                    obs[s] = o
        self.vec.call("end_eval", {s: None for s in range(N)})
        recs.sort(key=lambda r: r["episode"])
        k = sum(r["success"] for r in recs); n = len(recs)
        lo, hi = wilson(k, n)
        summ = dict(update=self.update_idx, eval_label=label, train_steps=self.steps, n=n, successes=k, rate=k / n,
                    wilson95=[lo, hi], mean_return=float(np.mean([r["ret"] for r in recs])),
                    mean_length=float(np.mean([r["length"] for r in recs])), low_level_steps_eval=int(sum(r["length"] for r in recs)),
                    prior_kl_mean=float(np.mean([r["prior_kl_mean"] for r in recs])), wall_s=time.perf_counter() - t0)
        self._append("eval_episodes.jsonl", recs)
        self._append("eval_summary.jsonl", [summ])
        return summ

    def _next_eval(self, steps: int) -> int:
        c = self.cfg
        if c.eval_late_after is not None and steps >= c.eval_late_after:
            return (steps // c.eval_every_late + 1) * c.eval_every_late
        return (steps // c.eval_every + 1) * c.eval_every

    # ------------------------------------------------------------------ main loop
    def run(self, max_updates: Optional[int] = None, stop_after_ckpt: bool = True) -> dict:
        """Run (or continue) until the budget is reached; ``max_updates`` stops early after that many updates of this
        invocation (used to simulate an interruption in tests)."""
        cfg = self.cfg
        meter = PauseMeter() if cfg.device.startswith("cuda") else None
        if meter:
            meter.start()
        t_start = time.perf_counter()
        pause0 = self.pause_total
        self._open_envs()
        try:
            get_reward(cfg.reward_id, cfg.job_role)   # imports the registry module, if any, before hashing sources
            self.src = source_hashes()
            from reframe.experiments.seeding import check_reset_seeds
            self.seed_check = check_reset_seeds(self.streams, self.N, cfg.budget_steps // self.N // self.he + 50,
                                                max(cfg.eval_episodes, cfg.final_eval_episodes))
            if self.resume:
                self._check_resume()
                self._load_ckpt()
                with open(self.p("resumes.jsonl"), "a") as f:
                    f.write(json.dumps(dict(time=time.time(), at_update=self.update_idx, steps=self.steps, code=self.code0)) + "\n")
                self.log(f"resumed at update {self.update_idx}, {self.steps} steps")
            else:
                self.run_dir.mkdir(parents=True, exist_ok=False)
                self._write_start()
                self.slot_obs = np.zeros((self.N, self.ds))
                init = {s: self._reset_slot(s) for s in range(self.N)}
                for s, o in self.vec.call("reset", init).items():
                    self.slot_obs[s] = o
                self.evaluate(cfg.eval_episodes, "initial")
                self._save_ckpt()
            n_done = 0
            while self.steps < cfg.budget_steps and (max_updates is None or n_done < max_updates):
                t0 = time.perf_counter()
                buf, info = self._rollout()
                t1 = time.perf_counter()
                stats = self._update(buf)
                t2 = time.perf_counter()
                self.update_idx += 1
                n_done += 1
                bad = [k for k, v in stats.items() if isinstance(v, float) and not math.isfinite(v)]
                if bad:
                    raise FloatingPointError(f"non-finite training statistics {bad} at update {self.update_idx}")
                row = dict(update=self.update_idx, steps=self.steps, decisions=self.decisions,
                           steps_this_update=info["steps"], episodes_done=self.episodes_done,
                           train_ep_return=float(np.mean(info["ep_ret"])) if info["ep_ret"] else None,
                           train_ep_success=float(np.mean(info["ep_succ"])) if info["ep_succ"] else None,
                           train_ep_len=float(np.mean(info["ep_len"])) if info["ep_len"] else None,
                           n_train_episodes=len(info["ep_ret"]), t_rollout_s=t1 - t0, t_env_s=info["t_env"],
                           t_policy_s=info["t_policy"], t_update_s=t2 - t1, **stats)
                final = self.steps >= cfg.budget_steps
                self._append("train_log.jsonl", [row])
                if final or self.steps >= self.next_eval_at:
                    self.evaluate(cfg.final_eval_episodes if final else cfg.eval_episodes, "final" if final else "periodic")
                    self.next_eval_at = self._next_eval(self.steps)
                self.wall_total += time.perf_counter() - t0
                self.pause_total = pause0 + (meter.total if meter else 0.0)
                if self.update_idx % cfg.ckpt_every == 0 or final:
                    self._save_ckpt()
                self.log(f"update {self.update_idx:3d} steps {self.steps:7d} kl {stats['kl_update']:.4f} "
                         f"prior_kl {stats['prior_kl_new']:.4f} succ_train {row['train_ep_success']} "
                         f"t_roll {t1 - t0:.1f}s t_upd {t2 - t1:.1f}s")
            finished = self.steps >= cfg.budget_steps
            if finished:
                self._finish()
            return dict(finished=finished, steps=self.steps, updates=self.update_idx)
        finally:
            if meter:
                meter.stop()
            if self.vec is not None:
                self.vec.close()

    def _finish(self):
        evals = _read_jsonl(self.p("eval_summary.jsonl"))
        man = dict(config_hash=self.cfg.hash(), commit_at_start=self.code0["commit"], dirty_at_start=self.code0["dirty"],
                   steering=self.steer.manifest(), seeds=self.streams.manifest(), versions=versions(),
                   hardware=hardware(self.cfg.device), updates=self.update_idx, training_low_level_steps=self.steps,
                   budget_steps=self.cfg.budget_steps, decisions=self.decisions, episodes_done=self.episodes_done,
                   wall_s_training_loop=self.wall_total, gpu_paused_s_estimate=self.pause_total,
                   eval_low_level_steps_total=int(sum(e["low_level_steps_eval"] for e in evals)),
                   evals=[dict(train_steps=e["train_steps"], n=e["n"], rate=e["rate"], wilson95=e["wilson95"]) for e in evals],
                   resumes=len(_read_jsonl(self.p("resumes.jsonl"))),
                   run_start=json.loads(self.p("run_start.json").read_text())["code"]["commit"])
        _atomic_write(self.p("manifest.json"), lambda t: t.write_text(json.dumps(man, indent=1, default=str)))
        _atomic_write(self.p("done.json"), lambda t: t.write_text(json.dumps(dict(steps=self.steps, updates=self.update_idx))))
