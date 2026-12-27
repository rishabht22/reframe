"""Episodes of a frozen policy on ``FastSim``, many slots in one process, with a rule that sets the noise."""
from __future__ import annotations

import numpy as np
import torch

from .loco import SPEC as LOCOMOTION, LocoSim
from .sim import FastSim

STREAMS = dict(start=0, noise=1, train_start=2, train_noise=3, network=4, minibatch=5, branch=6, continuation=7, select=8)


def rng(seed: int, stream: str, *idx) -> np.random.Generator:
    """Independent generator for (phase three, seed, stream, index)."""
    return np.random.default_rng(np.random.SeedSequence([20261225, int(seed)], spawn_key=(STREAMS[stream], *map(int, idx))))


def start_seed(seed: int, i: int, stream: str = "start") -> int:
    return int(np.random.SeedSequence([20261225, int(seed)], spawn_key=(STREAMS[stream], int(i))).generate_state(1)[0])


def run_episodes(gen, sim: FastSim, seed: int, episodes, noise_rule, record=False, repeats: int = 1):
    """Run the episodes with these indices.  ``noise_rule(obs [m, ds], eps [m, D], first [m, D]) -> w [m, D]`` maps fresh Gaussian noise (and the
    episode's first noise vector) to the policy's noise.  The same (seed, episode) has the same start and the same noise for every rule.
    A rule with the attribute ``timed`` also receives the step in the episode [m].  With ``repeats`` R, episodes e = R j, ..., R j + R - 1 share the start j and differ in their noise."""
    he, D = gen.spec.execute, gen.spec.noise_dim
    todo, rows, live = list(episodes), [], {}
    while todo or live:
        for i in range(sim.n):
            if i not in live and todo:
                e = todo.pop(0)
                g = rng(seed, "noise", e)
                live[i] = dict(e=e, g=g, obs=sim.reset(i, start_seed(seed, e // repeats)), first=None, log=[], trace=[])
        ids = list(live)
        eps = np.stack([live[i]["g"].standard_normal(D) for i in ids]).astype(np.float32)
        for i, x in zip(ids, eps):
            if live[i]["first"] is None:
                live[i]["first"] = x
        obs = np.stack([live[i]["obs"] for i in ids])
        extra = (np.array([sim.t(i) for i in ids]),) if getattr(noise_rule, "timed", False) else ()
        w = np.asarray(noise_rule(obs, eps, np.stack([live[i]["first"] for i in ids]), *extra), dtype=np.float32)
        act = gen.decode(obs, w).numpy()
        for j, i in enumerate(ids):
            r, v = sim.step_chunk(i, act[j, :he]), live[i]
            if record:
                v["log"].append((v["obs"], w[j], getattr(r, "reward", float(r.success)), eps[j]))
            v["obs"], v["score"] = r.obs, v.get("score", 0.0) + getattr(r, "reward", float(r.success))
            v["trace"].append(r.trace)
            if r.done:
                t = np.concatenate(v["trace"])
                row = dict(episode=v["e"], score=v["score"], success=r.success, length=len(t), end=t[-1, :3].round(5).tolist(), peak=float(t[:, 2].max()), rise=float(t[:, 2].max() - t[0, 2]))
                if record:
                    row |= dict(obs=np.stack([q[0] for q in v["log"]]), noise=np.stack([q[1] for q in v["log"]]), reward=np.array([q[2] for q in v["log"]]),
                                fresh=np.stack([q[3] for q in v["log"]]))
                rows.append(row)
                del live[i]
    return sorted(rows, key=lambda r: r["episode"])


# ---------------------------------------------------------------- noise rules without learning
def scale(s: float):
    return lambda obs, eps, first: s * eps


def held(s: float = 1.0):
    """One noise vector for the whole episode."""
    return lambda obs, eps, first: s * first


def make(name: str, slots: int = 8):
    """(generator, simulator) of a released policy."""
    from reframe.generators.registry import load_generator, max_episode_steps, task_of
    torch.set_num_threads(1)
    task = task_of(name)
    if task in LOCOMOTION:
        return load_generator(name), LocoSim(task, slots, max_steps=max_episode_steps(name))
    if name.endswith("_img"):
        from reframe.generators.image_policies import simulator
        return load_generator(name), simulator(name, slots, max_episode_steps(name))
    return load_generator(name), FastSim(task, slots, max_steps=max_episode_steps(name))
