"""Restart the simulator from one state of a frozen episode with many noise draws, and see how each ends.

For a state s, draw x_i ~ N(0, I) for the next decision, execute that chunk, and continue twice with the frozen policy and independent noise.
The two outcomes y_i1, y_i2 share x_i and nothing else, so their covariance over i is the variance that the *current* noise causes.
"""
from __future__ import annotations

import numpy as np

from .rollout import rng, start_seed


def replay(gen, sim, seed: int, episode: int, decision: int, slot: int = 0):
    """Bring ``slot`` to a decision of the frozen policy's own episode (same start, same noise).  Returns the observation or None if it ended before."""
    g, obs = rng(seed, "noise", episode), sim.reset(slot, start_seed(seed, episode))
    for _ in range(decision):
        r = sim.step_chunk(slot, gen.decode(obs[None], g.standard_normal(gen.spec.noise_dim).astype(np.float32)[None]).numpy()[0, : gen.spec.execute])
        if r.done:
            return None
        obs = r.obs
    return obs


def finish(gen, sim, obs, gens, alive):
    """Continue the slots with ``alive`` until their episodes end.  Returns success and executed steps per slot."""
    he, D = gen.spec.execute, gen.spec.noise_dim
    n = len(obs)
    ok, steps, obs, alive = np.zeros(n, bool), np.zeros(n, int), list(obs), list(alive)
    while any(alive):
        ids = [i for i in range(n) if alive[i]]
        w = np.stack([gens[i].standard_normal(D) for i in ids]).astype(np.float32)
        act = gen.decode(np.stack([obs[i] for i in ids]), w).numpy()
        for j, i in enumerate(ids):
            r = sim.step_chunk(i, act[j, :he])
            obs[i], ok[i], steps[i] = r.obs, r.success, steps[i] + r.steps
            alive[i] = not r.done
    return ok, steps


def branch(gen, sim, seed: int, state_id: int, episode: int, decision: int, draws: int, conts: int = 2) -> dict | None:
    he, D, K = gen.spec.execute, gen.spec.noise_dim, sim.n
    obs0 = replay(gen, sim, seed, episode, decision)
    if obs0 is None:
        return None
    snap, t0 = sim.save(0), sim.t(0)
    post = [sim.save(0) for _ in range(K)]
    x = rng(seed, "branch", state_id).standard_normal((draws, D)).astype(np.float32)
    act = gen.decode(np.repeat(obs0[None], draws, 0), x).numpy()
    y, nxt, total = np.zeros((draws, conts), bool), np.zeros((draws, len(obs0)), np.float32), 0
    ended = np.zeros(draws, bool)
    for lo in range(0, draws, K):
        ids = range(lo, min(lo + K, draws))
        res = []
        for k, i in enumerate(ids):
            sim.load(k, snap)
            res.append(sim.step_chunk(k, act[i, :he]))
            sim.save_into(k, post[k])
            nxt[i], ended[i] = res[-1].obs, res[-1].done
            total += res[-1].steps
        for c in range(conts):
            if c:
                for k in range(len(res)):
                    sim.load(k, post[k])
            ok, st = finish(gen, sim, [r.obs for r in res], [rng(seed, "continuation", state_id, i, c) for i in ids], [not r.done for r in res])
            total += int(st.sum())
            for k, i in enumerate(ids):
                y[i, c] = res[k].success if res[k].done else ok[k]
    return dict(obs=obs0.astype(np.float32), x=x, y=y, next_obs=nxt, ended=ended, t0=t0, steps=total, episode=episode, decision=decision, state_id=state_id)
