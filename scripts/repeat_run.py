#!/usr/bin/env python3
"""Repeat the first updates of a finished training run in a new folder and compare the two training logs.

  python scripts/repeat_run.py --config configs/redesign/d1_can_success.json --run balanced_k4_s200 --updates 6     # -> results/repeat/<config>_<run>.json

Needs the folder of the original run under artifacts/.  Timing entries are left out of the comparison; everything else, including the evaluation before training, must be equal to the last digit.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from run_matrix import jobs  # noqa: E402  (sets the number of threads)

from reframe.paths import REPO, ROOT, RUNS_ROOT  # noqa: E402

lines = lambda f: [json.loads(x) for x in Path(f).read_text().splitlines()]
timing = lambda k: k.startswith("t_") or "wall" in k or "time" in k
differences = lambda a, b: sorted({k for x, y in zip(a, b) for k in x.keys() | y.keys() if not timing(k) and x.get(k) != y.get(k)})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True); ap.add_argument("--run", required=True); ap.add_argument("--updates", type=int, default=6)
    a = ap.parse_args()
    import torch
    from reframe.phase.ppo_run import fixed_basis, run_ppo
    torch.set_num_threads(1)
    cfg = json.loads(Path(a.config).read_text())
    t = dict(jobs(cfg))[a.run]
    t.pop("learner"); folder, basis = t.pop("interfaces"), t.pop("basis")
    new, old = RUNS_ROOT / "repeat" / cfg["name"] / a.run, RUNS_ROOT / "steer" / cfg["name"] / a.run
    if not new.exists():                                       # a finished repeat is only compared again
        if basis:
            t["U_path"] = fixed_basis(ROOT / "interfaces" / folder / f"{basis}.npz", ROOT / "bases" / folder / f"{basis}.npy")
        run_ppo(t, new, max_updates=a.updates)
    res = {}
    for f in ("train_log.jsonl", "eval_episodes.jsonl"):
        x, y = lines(new / f), lines(old / f)
        res[f] = dict(rows_compared=min(len(x), len(y)), entries_that_differ=differences(x, y))
    dst = REPO / "results/repeat" / f"{cfg['name']}_{a.run}.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(dict(config=a.config, run=a.run, updates=a.updates, compared=res), indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
