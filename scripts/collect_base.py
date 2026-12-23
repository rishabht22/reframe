"""Roll out a frozen policy with its own Gaussian noise and save every episode.

    python scripts/collect_base.py --ckpt can_dppo_e5000 --split source --episodes 400 --workers 4

Seeds are split by purpose (reframe/steer/seeds.py): source rollouts prepare interfaces, development rollouts are for pilots.
"""
import argparse
import multiprocessing as mp
import os
import pickle
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")


def work(job):
    import torch
    torch.set_num_threads(1)
    from reframe.steer.rollout import Policy, base_episode, make_env
    ckpt, seeds, extra = job
    pol = Policy(ckpt)
    env = make_env(pol)
    return [base_episode(env, pol, s, extra) for s in seeds]


def main():
    from reframe.steer.seeds import episode_seeds, runs_root
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--episodes", type=int, required=True)
    ap.add_argument("--run-seed", type=int, default=0, help="independent set of source episodes")
    ap.add_argument("--extra", type=int, default=8, help="further noise draws decoded and stored at every decision")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    tag = f"_r{a.run_seed}" if a.run_seed else ""
    out = runs_root() / "base" / f"{a.ckpt}_{a.split}{tag}_{a.episodes}.pkl"
    if out.exists():
        raise SystemExit(f"{out} exists")
    seeds = episode_seeds(a.split, a.episodes, a.run_seed)
    t = time.time()
    with mp.get_context("spawn").Pool(a.workers) as pool:
        eps = sum(pool.map(work, [(a.ckpt, seeds[i::a.workers], a.extra) for i in range(a.workers)]), [])
    eps.sort(key=lambda e: e["seed"])
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    pickle.dump(eps, open(tmp, "wb"))
    tmp.rename(out)
    steps = sum(e["length"] for e in eps)
    print(a.ckpt, a.split, "success", sum(e["success"] for e in eps), "/", len(eps), "steps", steps, f"{steps / (time.time() - t):.0f} steps/s")


if __name__ == "__main__":
    main()
