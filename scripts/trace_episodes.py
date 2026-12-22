"""Replay evaluation episodes of finished runs and store what the robot did at every decision.

    python scripts/trace_episodes.py --runs main/can_dppo_e5000/success/grasp/r1 ... [--episodes 100]

Writes trace.npz into the run directory: observation, step, phase and KL of every decision, the episode it belongs to, and the outcomes. The
replays use the same resets and noise as the evaluation, so the outcomes must agree with eval.jsonl. The script checks this.
"""
import argparse
import json
import multiprocessing as mp
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")


def work(job):
    import numpy as np
    from reframe.steer.seeds import runs_root
    from reframe.steer.train import load_run, replay
    run, n = job
    out = runs_root() / run
    if (out / "trace.npz").exists():
        return run, "exists"
    r, rows, res = load_run(out), [], []
    for j, s in enumerate(r.eval_seeds[:n]):
        res.append(replay(r, s, hook=lambda t, obs, ph, kl: rows.append((j, t, ph, kl, *obs))))
    want = [json.loads(l) for l in open(out / "eval.jsonl")][:n]
    same = sum(a["length"] == b["length"] and a["success"] == b["success"] for a, b in zip(res, want))
    x = np.array(rows, np.float32)
    np.savez_compressed(out / "trace.npz", episode=x[:, 0].astype(int), t=x[:, 1].astype(int), phase=x[:, 2].astype(int), kl=x[:, 3], obs=x[:, 4:],
                        success=[a["success"] for a in res], objective=[a["objective"] for a in res], seed=[a["seed"] for a in res])
    return run, f"{same}/{len(res)} episodes repeat the evaluation"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for r in pool.imap_unordered(work, [(r, a.episodes) for r in a.runs]):
            print(*r, flush=True)
