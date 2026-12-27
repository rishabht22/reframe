#!/usr/bin/env python3
"""Rounds with few episodes: run them, then test the last controller on many episodes.

    python scripts/test_rounds.py configs/phase3/x21_rounds_e512.json [--workers 4]

scripts/path.py measures every round on the episodes that it records, too few here to see the gain.  This runs the rounds of a configuration and then the last controller on the first ``test`` episodes of
the round 0 of another run (``reference``), whose frozen scores are known, so frozen and steered policy start from the same places.  Writes results/<name>_test/<policy>__s<seed>.json.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import numpy as np  # noqa: E402
from path import path, spread  # noqa: E402
from rounds import run_block  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config"); ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    ref, E = cfg["reference"], cfg["reference"]["episodes"]
    for seed in cfg["seeds"]:
        for p in cfg["policies"]:
            out = ROOT / "results" / f"{cfg['name']}_test" / f"{p}__s{seed}.json"
            if out.exists():
                continue
            path(cfg, p, seed, a.workers)
            t, frozen = time.time(), json.loads((ROOT / f"results/{ref['name']}/{p}__s{ref['seed']}.json").read_text())["rounds"][0]
            last = str(ROOT / "artifacts/phase3" / cfg["name"] / f"{p}__s{seed}__r{cfg['rounds']}.pt")
            res = spread(run_block, [(p, ref["seed"] * 100, b, last, 1) for b in np.array_split(np.arange(E), 4 * a.workers)], a.workers)
            y = np.array([r["score"] for rows, _ in res for r in rows], float)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(dict(policy=p, seed=seed, episodes_per_round=cfg["episodes"], test_episodes=E, frozen=frozen["score"], score=float(y.mean()), se=float(y.std(ddof=1) / E ** 0.5),
                                           gain=float((y.mean() - frozen["score"]) / frozen["sd"]), nats=sum(s for _, s in res) / E), indent=1))
            print(f"{p} s{seed}, {cfg['episodes']} episodes per round: {frozen['score']:.3f} to {y.mean():.3f}, {sum(s for _, s in res) / E:.1f} nats  [test {(time.time() - t) / 60:.0f} min]", flush=True)


if __name__ == "__main__":
    main()
