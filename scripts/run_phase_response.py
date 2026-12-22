#!/usr/bin/env python3
"""Experiment B1 / gate G1: do the noise directions that move the robot differ between task phases?  No training.

  collect   roll out the frozen policy and save the observation of every decision (resumable, one file per episode)
  analyse   label phases, measure the response matrices, compare phase bases with global bases on held-out episodes

  python scripts/run_phase_response.py collect --config configs/redesign/b1_can.json --workers 4
  python scripts/run_phase_response.py analyse --config configs/redesign/b1_can.json

Fit and held-out states come from different episodes (even and odd episode numbers).  For each phase and each k the script
reports the share of the held-out response kept by
  phase     top-k basis of that phase's fit states
  global    top-k basis of all fit states, phases weighted as often as they occur (PSS-style)
  balanced  top-k basis of all fit states with equal weight per phase
  other     mean over the other phases' bases
  half      top-k basis of a random half of that phase's fit episodes (sampling noise of "phase")
Gate G1: gain = phase - max(global, balanced), so the phase basis must beat the stronger global one.  95% intervals resample
held-out episodes.  A cell passes when its gain reaches the threshold and its interval lies above zero.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

from reframe.paths import REPO, RUNS_ROOT  # noqa: E402
from reframe.phase.labels import PHASES, PhaseRule, phase_labels  # noqa: E402
from reframe.phase.response import kept, response_grams, top_basis  # noqa: E402

TAG = int.from_bytes(hashlib.sha256(b"redesign-v1").digest()[:4], "big")     # separates these streams from the first phase


def rng_for(seed, stream, *idx):
    return np.random.default_rng(np.random.SeedSequence([TAG, seed], spawn_key=(stream, *idx)))


def collect_worker(job):
    cfg, eps, out = job
    import torch
    torch.set_num_threads(1)
    from reframe.envs import RobomimicLowdimEnv
    from reframe.generators import load_generator, max_episode_steps, task_of
    gen = load_generator(cfg["ckpt"], ddim_steps=8)
    env = RobomimicLowdimEnv(task_of(cfg["ckpt"]), max_episode_steps=max_episode_steps(cfg["ckpt"]))
    for ep in eps:
        noise = rng_for(cfg["seed"], 1, ep)
        obs, seen = env.reset(int(rng_for(cfg["seed"], 0, ep).integers(2 ** 32))), []
        while not env.done:
            seen.append(obs)
            chunk = gen.decode(obs[None], noise.standard_normal((1, gen.spec.noise_dim)))[0].numpy()
            for a in chunk:
                res = env.step(a)
                obs = res.obs
                if env.done:
                    break
        tmp = out / f"ep{ep:04d}.tmp.npz"
        np.savez_compressed(tmp, obs=np.asarray(seen), success=env.success_seen, steps=env.t)
        tmp.rename(out / f"ep{ep:04d}.npz")


def collect(cfg, out, workers):
    import multiprocessing as mp
    out.mkdir(parents=True, exist_ok=True)
    todo = [e for e in range(cfg["episodes"]) if not (out / f"ep{e:04d}.npz").exists()]
    t0 = time.time()
    jobs = [(cfg, todo[i::workers], out) for i in range(workers) if todo[i::workers]]
    if jobs:
        with mp.get_context("spawn").Pool(len(jobs)) as pool:
            pool.map(collect_worker, jobs, chunksize=1)
    print(f"collected {len(todo)} episodes in {time.time() - t0:.0f} s")


def compare(G, phase, episode, ks, n_boot, rng, share):
    """G [N, D, D], phase [N], episode [N] -> {phase: {k: {...}}}.  Even episodes fit the bases, odd episodes test them.
    ``share`` [4]: how often each phase occurs in the rollouts.  States are sampled evenly over phases, so the global basis
    has to put the natural frequencies back."""
    fit, test = episode % 2 == 0, episode % 2 == 1
    present = [p for p in range(len(PHASES)) if (fit & (phase == p)).any() and (test & (phase == p)).any()]
    C = {p: G[fit & (phase == p)].mean(0) for p in present}
    pooled = sum(share[p] * c for p, c in C.items())
    balanced = sum(c / np.trace(c) for c in C.values()) / len(C)
    out = {}
    for p in present:
        sel = test & (phase == p)
        eps = np.unique(episode[sel])
        per_ep = np.stack([G[sel & (episode == e)].sum(0) for e in eps])          # episodes are the resampling unit
        fe = rng.permutation(np.unique(episode[fit & (phase == p)]))
        half = G[fit & (phase == p) & np.isin(episode, fe[:max(1, len(fe) // 2)])].mean(0)
        draws = rng.integers(0, len(eps), (n_boot, len(eps)))
        out[PHASES[p]] = {"n_fit": int((fit & (phase == p)).sum()), "n_test": int(sel.sum()), "test_episodes": len(eps), "k": {}}
        for k in ks:
            U = {"phase": top_basis(C[p], k), "global": top_basis(pooled, k), "balanced": top_basis(balanced, k), "half": top_basis(half, k)}
            T = per_ep.sum(0)
            row = {n: kept(u, T) for n, u in U.items()}
            row["other"] = float(np.mean([kept(top_basis(C[q], k), T) for q in present if q != p])) if len(present) > 1 else None
            num = {n: np.einsum("eij,ia,ja->e", per_ep, U[n], U[n]) for n in ("phase", "global", "balanced")}
            tr = np.einsum("eii->e", per_ep)
            b = {n: v[draws].sum(1) / tr[draws].sum(1) for n, v in num.items()}
            row["gain"] = row["phase"] - max(row["global"], row["balanced"])
            row["gain_ci95"] = np.quantile(b["phase"] - np.maximum(b["global"], b["balanced"]), [0.025, 0.975]).tolist()
            out[PHASES[p]]["k"][str(k)] = row
    return out


def gate_g1(res, threshold):
    """Cells (phase, k <= 8) whose gain reaches the threshold AND whose 95% interval lies above zero."""
    return [dict(phase=p, k=int(k), gain=r["gain"], ci95=r["gain_ci95"]) for p, v in res.items() for k, r in v["k"].items()
            if int(k) <= 8 and r["gain"] >= threshold and r["gain_ci95"][0] > 0]


def analyse(cfg, out):
    from reframe.experiments.adapt import code_state, versions
    from reframe.generators import load_generator
    files = [out / f"ep{e:04d}.npz" for e in range(cfg["episodes"])]
    missing = [f.name for f in files if not f.exists()]
    if missing:
        sys.exit(f"collect first: {len(missing)} episodes missing")
    data = [np.load(f) for f in files]
    obs = np.concatenate([d["obs"] for d in data])
    episode = np.concatenate([np.full(len(d["obs"]), e) for e, d in enumerate(data)])
    phase = phase_labels(obs, PhaseRule(**cfg["phase_rule"]))
    pick = []
    for p in range(len(PHASES)):                                  # same number of states per phase and split, at most
        for half in (0, 1):
            idx = np.flatnonzero((phase == p) & (episode % 2 == half))
            pick.append(rng_for(cfg["seed"], 2, p, half).permutation(idx)[:cfg["states_per_phase_and_split"]])
    pick = np.sort(np.concatenate(pick))
    count = lambda sel: np.bincount(phase[sel], minlength=len(PHASES)) / sel.sum()
    freq, fit_share = count(np.ones(len(phase), bool)), count(episode % 2 == 0)      # the bases may only use fit episodes
    gen = load_generator(cfg["ckpt"], ddim_steps=8)
    t0 = time.time()
    G = response_grams(gen, obs[pick], rng_for(cfg["seed"], 3).standard_normal((len(pick), gen.spec.noise_dim)))
    res = compare(G, phase[pick], episode[pick], cfg["k"], cfg["bootstrap"], rng_for(cfg["seed"], 4), fit_share)
    cells = gate_g1(res, cfg["gate_gain"])
    summary = dict(config=cfg, code=code_state(), versions=versions(), checkpoint_sha256=gen.checkpoint_sha256,
                   episodes=len(files), successes=int(sum(bool(d["success"]) for d in data)), environment_steps=int(sum(int(d["steps"]) for d in data)),
                   decisions=len(obs), phase_share=dict(zip(PHASES, freq.round(4).tolist())), response_seconds=round(time.time() - t0, 1),
                   results=res, gate_threshold=cfg["gate_gain"], gate_cells=cells, gate_passed=bool(cells))
    dst = REPO / "results" / cfg["name"]
    dst.mkdir(parents=True, exist_ok=True)
    if (dst / "result.json").exists():
        sys.exit(f"{dst}/result.json exists; register a new name instead of overwriting")
    (dst / "result.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: summary[k] for k in ("episodes", "successes", "phase_share", "gate_cells", "gate_passed")}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["collect", "analyse"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    run = RUNS_ROOT / "phase_response" / cfg["name"]
    collect(cfg, run, a.workers) if a.stage == "collect" else analyse(cfg, run)
