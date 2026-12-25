"""How much of a frozen policy's success is decided by the start alone: many noise draws from each of many starts.

    python scripts/start_luck.py configs/phase3/x3_start_luck.json --workers 4

Writes results/<name>/<policy>.json with the number of successes of every start; finished blocks are kept in artifacts/ and skipped.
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
    f = ROOT / "artifacts" / "phase3" / cfg["name"] / policy / f"{lo:04d}.npy"
    if not f.exists():
        gen, sim = ro.make(policy, cfg["slots"])
        rows = ro.run_episodes(gen, sim, cfg["seed"], range(lo * R, hi * R), ro.scale(1.0), repeats=R)
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f"{f.stem}.{os.getpid()}.tmp.npy")
        np.save(tmp, np.array([r["success"] for r in rows]).reshape(hi - lo, R))
        os.replace(tmp, f)
    return policy, np.load(f)


def split(y):
    """Success rate, its total variance p (1 - p), and the unbiased variance of the start's own success probability."""
    y = np.asarray(y, dtype=float)
    n, R = y.shape
    v = y.mean(1)
    start = v.var(ddof=1) - np.mean(v * (1 - v)) / (R - 1)
    p = v.mean()
    boot = np.random.default_rng(0).integers(0, n, (4000, n))
    b = v[boot]
    bs = b.var(1, ddof=1) - (b * (1 - b)).mean(1) / (R - 1)
    share = bs / (b.mean(1) * (1 - b.mean(1)) + 1e-12)
    return dict(success=p, total_variance=p * (1 - p), start_variance=start, start_share=start / (p * (1 - p)), start_share_ci=[float(q) for q in np.quantile(share, [.025, .975])],
                never=float(np.mean(v == 0)), always=float(np.mean(v == 1)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    from reframe.generators.registry import task_of
    for policy in cfg["policies"]:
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
        out.write_text(json.dumps(dict(policy=policy, seed=cfg["seed"], starts=n, repeats=R, **s, successes=y.sum(1).tolist())))
        print(f"{policy:26s} success {s['success']:.3f}  start share {s['start_share']:.2f} {np.round(s['start_share_ci'], 2)}  never {s['never']:.2f} always {s['always']:.2f}  {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
