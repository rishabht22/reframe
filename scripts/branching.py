"""Branch from states of a frozen policy's own episodes (reframe/fastsim/branch.py).

    python scripts/branching.py configs/phase3/x2_branching.json --workers 4

States are drawn uniformly from all decisions the frozen policy made in the first ``pool_episodes`` episodes of this seed.  Raw outcomes go to
artifacts/phase3/<name>/<policy>/<state>.npz; analysis is separate.  Finished states are skipped.
"""
import argparse
import json
import os
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

LARGE = Path(__file__).resolve().parents[1] / "artifacts" / "phase3"
_W = {}


def lengths(gen, policy, cfg):
    """Number of decisions of every pool episode, from the frozen run of the noise treatments (same seed and episodes)."""
    f = LARGE.parents[1] / "results" / cfg["frozen"] / f"{policy}__scale1.0.json"
    d = json.loads(f.read_text())
    assert d["seed"] == cfg["seed"] and d["episodes"] >= cfg["pool_episodes"]
    return [int(np.ceil(n / gen.spec.execute)) for n in d["lengths"][: cfg["pool_episodes"]]]


def one(job):
    from reframe.fastsim.branch import branch
    from reframe.fastsim.rollout import make, rng
    policy, i, cfg = job
    f = LARGE / cfg["name"] / policy / f"{i:04d}.npz"
    if f.exists():
        return None
    if _W.get("policy") != policy:
        _W.update(policy=policy, objs=make(policy, cfg["slots"]))
        _W["len"] = lengths(_W["objs"][0], policy, cfg)
    gen, sim = _W["objs"]
    L = _W["len"]
    k = int(rng(cfg["seed"], "select", i).integers(sum(L)))                 # uniform over all decisions of the pool
    e = int(np.searchsorted(np.cumsum(L), k, side="right"))
    t = time.time()
    out = branch(gen, sim, cfg["seed"], i, e, k - int(np.sum(L[:e])), cfg["draws"], cfg["conts"])
    sim._start.clear()
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f"{f.stem}.{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, **out)
    os.replace(tmp, f)
    return f"{policy} {i} decision {out['decision']} value {out['y'].mean():.2f} steps {out['steps']} {time.time() - t:.0f} s"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--policies", nargs="*")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    for policy in a.policies or cfg["policies"]:
        jobs = [(policy, i, cfg) for i in range(cfg["states"])]
        t = time.time()
        with get_context("spawn").Pool(a.workers) as pool:
            for n, m in enumerate(pool.imap_unordered(one, jobs, chunksize=1)):
                if m and n % 32 == 0:
                    print(m, flush=True)
        print(f"{policy}: {cfg['states']} states done after {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
