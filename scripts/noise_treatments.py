"""Frozen policies under simple noise rules: scaled noise, no noise, one noise vector held for the whole episode.

    python scripts/noise_treatments.py configs/phase3/x1_noise_treatments.json --workers 4

One JSON file per (policy, rule) in results/<name>/; finished files are skipped, so the command can be repeated.
"""
import argparse
import json
import os
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "results"
LARGE = Path(__file__).resolve().parents[1] / "artifacts" / "phase3"


def one(job):
    from reframe.fastsim import rollout as ro
    policy, rule, val, cfg = job
    out = OUT / cfg["name"] / f"{policy}__{rule}{val}.json"
    if out.exists():
        return f"skip {out.name}"
    gen, sim = ro.make(policy, cfg["slots"])
    t = time.time()
    rec = rule == "scale" and val == 1.0
    n = cfg["episodes"].get(gen_task(policy), cfg["episodes"]["default"])
    rows = ro.run_episodes(gen, sim, cfg["seed"], range(n), {"scale": ro.scale, "held": ro.held}[rule](val), record=rec)
    if rec:
        f = LARGE / cfg["name"] / f"{policy}.npz"
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(f, obs=np.concatenate([r["obs"] for r in rows]).astype(np.float32), noise=np.concatenate([r["noise"] for r in rows]),
                            episode=np.concatenate([[r["episode"]] * len(r["obs"]) for r in rows]), success=[r["success"] for r in rows])
        for r in rows:
            del r["obs"], r["noise"]
    ok = [r["success"] for r in rows]
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(dict(policy=policy, rule=rule, value=val, seed=cfg["seed"], episodes=n, success=float(np.mean(ok)), checkpoint_sha256=gen.checkpoint_sha256,
                                   outcomes="".join("1" if x else "0" for x in ok), lengths=[r["length"] for r in rows], rise=[round(r["rise"], 4) for r in rows],
                                   seconds=round(time.time() - t, 1))))
    os.replace(tmp, out)
    return f"{policy:24s} {rule}{val}  success {np.mean(ok):.3f}  n {n}  {time.time() - t:.0f} s"


def gen_task(policy):
    from reframe.generators.registry import task_of
    return task_of(policy)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    jobs = [(p, r, float(v), cfg) for r, v in cfg["rules"] for p in cfg["policies"]]
    with get_context("spawn").Pool(a.workers, maxtasksperchild=1) as pool:
        for m in pool.imap_unordered(one, jobs, chunksize=1):
            print(m, flush=True)


if __name__ == "__main__":
    main()
