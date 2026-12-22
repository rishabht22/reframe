"""Evaluate finished runs with a constant error in the observed object position.

    python scripts/eval_robust.py --runs main/can_dppo_e5000/success/grasp/r1 ... --sd 0.005 0.01 0.02

Each episode draws one horizontal offset from N(0, sd^2) per axis. Resets, noise and offsets are the same for all methods of a replicate.
Writes offset_<sd>.jsonl into the run directory.
"""
import argparse
import json
import multiprocessing as mp
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")


def work(job):
    import numpy as np
    from reframe.steer.seeds import runs_root
    from reframe.steer.train import load_run
    run, sds, n = job
    out = runs_root() / run
    todo = [sd for sd in sds if not (out / f"offset_{sd}.jsonl").exists()]
    if not todo:
        return run
    r = load_run(out)
    for sd in todo:
        rows = []
        for s in r.eval_seeds[:n]:
            d = np.append(sd * np.random.default_rng([s, 12]).standard_normal(2), 0.0)
            rows.append(dict(sd=sd, offset=d[:2].round(5).tolist(), **r.episode(s, np.random.default_rng([s, 11]), offset=d)))
        tmp = out / f"offset_{sd}.tmp"
        tmp.write_text("".join(json.dumps(x) + "\n" for x in rows))
        tmp.rename(out / f"offset_{sd}.jsonl")
    return run


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--sd", type=float, nargs="+", required=True)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for r in pool.imap_unordered(work, [(r, a.sd, a.episodes) for r in a.runs]):
            print(r, flush=True)
