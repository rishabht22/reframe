"""Base-policy episodes, episode-level splits (assigned BEFORE any state is chosen) and state selection.

Episodes run the frozen policy with native N(0, I) noise and end at the first benchmark success or the
time limit (the same rule as every branch).  Per episode we store the executed actions, the chunk-boundary
observations and noise, per-step feature traces and the stage coordinate at each chunk boundary, so that
(a) baseline V_q can be fitted on whole baseline episodes, and (b) any chunk boundary can be reproduced by
deterministic replay of the stored actions from ``reset(seed)`` (checked bit-for-bit at branch time).
"""
from __future__ import annotations

import numpy as np
import torch

from ..envs import ChunkEnv, RobomimicLowdimEnv
from ..envs.rewards import FeatureRecorder, read_raw, stage_progress, task_constants
from .common import np_rng, torch_gen
from .rollout import step_chunk_recorded

SPLIT_NAMES = ("fit", "validation", "test", "baseline")


def assign_episodes(run_seed: int, counts: dict) -> dict:
    """Disjoint episode-ID blocks per split, shuffled with the 'split' stream.  Done before any episode runs."""
    n = sum(counts[s] for s in SPLIT_NAMES)
    perm = np_rng(run_seed, "split").permutation(n)
    out, i = {}, 0
    for s in SPLIT_NAMES:
        out[s] = sorted(int(e) for e in perm[i:i + counts[s]])
        i += counts[s]
    return out


def env_seed(run_seed: int, ep: int) -> int:
    return int(np_rng(run_seed, "env", ep).integers(1, 2 ** 31 - 1))


def collect_episode(gen, cenv: ChunkEnv, run_seed: int, ep: int, progress_cfg: dict, he: int, device="cpu") -> dict:
    renv = cenv.env
    seed = env_seed(run_seed, ep)
    obs = renv.reset(seed=seed)
    cenv.total_low_level_steps = 0
    rec = FeatureRecorder(renv, progress_cfg)
    consts = task_constants(renv)
    g = torch_gen(run_seed, "base_noise", ep)
    D = gen.spec.noise_dim
    obs_b, x_b, stage_b, t_b = [obs.copy()], [], [], []
    raw = read_raw(renv)
    stage_b.append(stage_progress(renv.task, raw.eef_pos, raw.obj_pos, raw.target_pos, progress_cfg))
    reason = None
    while reason is None:
        x = torch.randn(1, D, generator=g)
        chunk = gen.decode(torch.as_tensor(obs, dtype=torch.float32)[None].to(device), x.to(device))[0].cpu().numpy()
        t_b.append(len(rec.rows))
        x_b.append(x[0].numpy())
        m, done, reason = step_chunk_recorded(cenv, rec, chunk, he)
        obs = renv.last_obs.copy()
        obs_b.append(obs)
        raw = read_raw(renv)
        stage_b.append(stage_progress(renv.task, raw.eef_pos, raw.obj_pos, raw.target_pos, progress_cfg))
    arr = rec.arrays()
    arr.update(obs_b=np.asarray(obs_b), x_b=np.asarray(x_b, dtype=np.float32), stage_b=np.asarray(stage_b, dtype=np.float32),
               t_b=np.asarray(t_b), env_seed=np.int64(seed), steps=np.int64(len(rec.rows)),
               end_reason=np.int64(0 if reason == "success" else 1))
    arr["consts_json"] = np.array(__import__("json").dumps(consts))
    return arr


def select_states(eps_data: dict, n_states: int, n_bins: int, run_seed: int, split: str) -> list:
    """One state per episode, chunk boundaries before termination only, stratified by the stage coordinate.

    eps_data: {ep_id: base-episode arrays}.  Bin edges are quantiles of the stage coordinate pooled over all
    candidate boundary states of the split.  Episodes are visited in random order and each one is assigned to the
    bin with the largest unfilled quota among the bins it can reach; a random candidate chunk in that bin is used.
    Returns [{split, ep, chunk, bin, stage}], in randomised order."""
    rng = np_rng(run_seed, "select", {"fit": 0, "validation": 1, "test": 2}[split])
    cand = {e: np.asarray(d["stage_b"][:-1], dtype=np.float64) for e, d in eps_data.items()}  # exclude terminal boundary
    pooled = np.concatenate(list(cand.values()))
    edges = np.quantile(pooled, np.linspace(0, 1, n_bins + 1)[1:-1])
    quota = np.full(n_bins, n_states // n_bins)
    quota[: n_states - quota.sum()] += 1
    chosen, used = [], set()
    order = [int(e) for e in rng.permutation(sorted(cand))]
    for rounds in (0, 1):
        for e in order:
            if len(chosen) >= n_states:
                break
            if e in used:
                continue
            bins = np.searchsorted(edges, cand[e])
            reach = [b for b in range(n_bins) if (bins == b).any() and (quota[b] > 0 or rounds == 1)]
            if not reach:
                continue
            b = max(reach, key=lambda q: (quota[q], rng.random()))
            c = int(rng.choice(np.flatnonzero(bins == b)))
            chosen.append(dict(split=split, ep=e, chunk=c, bin=int(b), stage=float(cand[e][c])))
            quota[b] -= 1
            used.add(e)
    if len(chosen) < n_states:
        raise RuntimeError(f"only {len(chosen)} of {n_states} states selectable for split {split}; add episodes")
    chosen = [dict(c, idx=i) for i, c in enumerate(chosen)]
    return chosen
