#!/usr/bin/env python3
"""Registered judgement of iterative noise steering on policies that see through a camera (D-066: H14, H15).

    python scripts/camera.py configs/phase3/y13_camera.json

H14: the total gain, in standard deviations of the frozen outcome and averaged over the policies, is larger than two standard errors, and so is the gain of at least two policies.
H15: over all steps, predicted and measured gains correlate at 0.7 or more with a slope between 0.6 and 1.4.  Writes results/<name>.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]


def judge(runs):
    from law_table import summary
    from path import points
    from rounds_judge import gains
    P, G = points(runs), {}
    for r in runs:
        a, b = r["rounds"][0], r["rounds"][-1]
        G[r["policy"]] = gains(r) | dict(se=float(np.hypot(a["se"], b["se"]) / a["sd"]), end_se=b["se"])
    g, s = (np.array([v[k] for v in G.values()]) for k in ("all", "se"))
    law, mean, se = summary(P), float(g.mean()), float(np.sqrt((s ** 2).sum()) / len(g))
    return dict(gain=dict(value=mean, se=se), by_policy=G, law=law, points=P,
                passed=dict(H14=bool(mean > 2 * se and (g > 2 * s).sum() >= 2), H15=bool(law["correlation"] >= 0.7 and 0.6 <= law["slope"] <= 1.4)))


def main(path):
    cfg = json.loads(Path(path).read_text())
    out = judge([json.loads((ROOT / f"results/{cfg['name']}/{p}__s{s}.json").read_text()) for s in cfg["seeds"] for p in cfg["policies"]])
    (ROOT / f"results/{cfg['name']}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "points"}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
