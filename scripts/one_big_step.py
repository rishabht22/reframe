#!/usr/bin/env python3
"""Is it worth recording again?  The first judge of scripts/path.py alone, at the dose of all rounds together.

    python scripts/one_big_step.py configs/phase3/<name>.json [--workers 4]

Takes the judge fitted to the frozen policy (round 1) and scales it to rounds x dose nats, instead of adding a new judge after every round.  It runs on the starts and noise of the last round.
Writes results/<name>_big/<policy>__s<seed>.json; finished files are skipped.
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import numpy as np  # noqa: E402
from rounds import run_block  # noqa: E402


def main():
    import torch
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config"); ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    R, E = cfg["rounds"], cfg["episodes"]
    with get_context("spawn").Pool(a.workers, maxtasksperchild=8) as pool:
        for seed in cfg["seeds"]:
            for p in cfg["policies"]:
                out = ROOT / "results" / f"{cfg['name']}_big" / f"{p}__s{seed}.json"
                base = ROOT / "artifacts" / "phase3" / cfg["name"] / f"{p}__s{seed}"
                if out.exists() or not Path(f"{base}__r1.pt").exists():
                    continue
                t, stack = time.time(), torch.load(f"{base}__r1.pt", weights_only=False)
                (m, lam), = stack.parts
                stack.parts = [(m, lam * R ** 0.5)]                 # the cost grows with the square of the strength
                state = f"{base}__big.pt"
                torch.save(stack, state)
                res = pool.map(run_block, [(p, seed * 100 + R, b, state, 1) for b in np.array_split(np.arange(E), 4 * a.workers)], chunksize=1)
                y = np.array([r["score"] for rows, _ in res for r in rows], float)
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps(dict(policy=p, seed=seed, planned=R * cfg["dose"], nats=sum(s for _, s in res) / E, episodes=E, score=float(y.mean()), se=float(y.std(ddof=1) / E ** 0.5)), indent=1))
                print(f"{p} s{seed}: one step of {R * cfg['dose']} nats: score {y.mean():.3f}, paid {sum(s for _, s in res) / E:.1f}  [{(time.time() - t) / 60:.0f} min]", flush=True)


if __name__ == "__main__":
    main()
