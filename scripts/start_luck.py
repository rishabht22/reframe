"""How much of a frozen policy's success is decided by the start alone: many noise draws from each of many starts.

    python scripts/start_luck.py configs/phase3/x3_start_luck.json --workers 4

Writes results/<name>/<policy>.json with the number of successes of every start.  Every state, noise vector and outcome is kept in artifacts/ for the
analysis of the noise (reframe/luck/energy.py); finished blocks are skipped.
"""
import argparse
import json
import os
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def block(job):
    from reframe.fastsim import rollout as ro
    policy, lo, hi, R, cfg = job
    f = ROOT / "artifacts" / "phase3" / cfg["name"] / policy / f"{lo:04d}.npz"
    if not f.exists():
        gen, sim = ro.make(policy, cfg["slots"])
        rows = ro.run_episodes(gen, sim, cfg["seed"], range(lo * R, hi * R), ro.scale(1.0), repeats=R, record=True)
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f"{f.stem}.{os.getpid()}.tmp.npz")
        np.savez(tmp, obs=np.concatenate([r["obs"] for r in rows]).astype(np.float32), noise=np.concatenate([r["noise"] for r in rows]),
                 episode=np.concatenate([[r["episode"]] * len(r["obs"]) for r in rows]), start=np.array([r["episode"] // R for r in rows]),
                 reward=np.concatenate([r["reward"] for r in rows]).astype(np.float32),
                 score=np.array([r["score"] for r in rows]), success=np.array([r["success"] for r in rows]), length=np.array([r["length"] for r in rows]), end=np.array([r["end"] for r in rows]))
        os.replace(tmp, f)
    d = np.load(f)
    return policy, d["score" if "score" in d else "success"].astype(float).reshape(hi - lo, R)


def split(y):
    """Average score, its total variance, and the unbiased variance of the start's own expected score.  For yes/no outcomes the total is p (1 - p)."""
    y = np.asarray(y, dtype=float)
    n, R = y.shape
    v, w = y.mean(1), y.var(1, ddof=1)

    def f(i):
        a = v[i].var(axis=-1, ddof=1) - w[i].mean(-1) / R
        return a, a / (a + w[i].mean(-1) + 1e-300)
    start, share = f(np.arange(n))
    boot = f(np.random.default_rng(0).integers(0, n, (4000, n)))[1]
    out = dict(score=float(v.mean()), total_variance=float(start + w.mean()), start_variance=float(start), start_share=float(share), start_share_ci=[float(q) for q in np.quantile(boot, [.025, .975])])
    if np.isin(y, (0, 1)).all():
        out |= dict(success=float(v.mean()), never=float(np.mean(v == 0)), always=float(np.mean(v == 1)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--policies", nargs="*")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    from reframe.generators.registry import task_of
    for policy in a.policies or cfg["policies"]:
        out = ROOT / "results" / cfg["name"] / f"{policy}.json"
        if out.exists():
            continue
        t, n = time.time(), cfg["starts"]
        R = cfg["repeats"].get(task_of(policy), cfg["repeats"]["default"])
        edges = np.linspace(0, n, cfg["blocks"] + 1).astype(int)
        with get_context("spawn").Pool(a.workers, maxtasksperchild=1) as pool:
            y = np.concatenate([b for _, b in pool.map(block, [(policy, int(l), int(h), R, cfg) for l, h in zip(edges, edges[1:])], chunksize=1)])
        s = split(y)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(dict(policy=policy, seed=cfg["seed"], starts=n, repeats=R, **s, scores=y.round(4).tolist())))
        print(f"{policy:26s} score {s['score']:.3f}  start share {s['start_share']:.2f} {np.round(s['start_share_ci'], 2)}  never {s.get('never', np.nan):.2f} always {s.get('always', np.nan):.2f}  {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
