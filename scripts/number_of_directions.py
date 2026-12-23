#!/usr/bin/env python3
"""E1: balanced minus raw for 2, 4 and 8 steered directions on setting D1, paired by training seed.

  python scripts/number_of_directions.py     # -> results/e1_number_of_directions/table.json

k = 4 comes from D1 with the same five seeds as k = 2 and 8, so the three sizes are compared on equal terms.
"""
import json
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from confirmatory import t_interval  # noqa: E402

from reframe.paths import REPO  # noqa: E402


def main():
    e1, d1 = (json.loads((REPO / f"configs/redesign/{f}.json").read_text())["name"] for f in ("e1_number_of_directions", "d1_can_success"))
    seeds = json.loads((REPO / "configs/redesign/e1_number_of_directions.json").read_text())["seeds"]
    auc = lambda name, m: {s: json.loads((REPO / "results" / name / f"{m}_s{s}.json").read_text())["summary"]["success_auc"] for s in seeds}
    out = {}
    for k, name in ((2, e1), (4, d1), (8, e1)):
        a, b = auc(name, f"balanced_k{k}"), auc(name, f"raw_k{k}")
        out[k] = dict(balanced=dict(per_seed=a, **t_interval(list(a.values()))), raw=dict(per_seed=b, **t_interval(list(b.values()))),
                      difference=dict(per_seed={s: a[s] - b[s] for s in seeds}, **t_interval([a[s] - b[s] for s in seeds])))
        d = out[k]["difference"]
        print(f"k={k}: balanced {out[k]['balanced']['mean']:.3f} raw {out[k]['raw']['mean']:.3f} difference {d['mean']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]")
    full = auc(d1, "full")
    start = {s: json.loads((REPO / "results" / d1 / f"balanced_k4_s{s}.json").read_text())["summary"]["start_success"] for s in seeds}
    (REPO / "results" / e1 / "table.json").write_text(json.dumps(dict(seeds=seeds, by_k=out, full=dict(per_seed=full, **t_interval(list(full.values()))), frozen=dict(per_seed=start, **t_interval(list(start.values())))), indent=1))


if __name__ == "__main__":
    main()
