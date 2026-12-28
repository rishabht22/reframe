#!/usr/bin/env python3
"""The registered rule of X45: does it help to draw the proposals of a finished controller with less noise?

    python scripts/judge_x45.py          # writes results/x45.json

For every policy the better scale among 1 and v is chosen on the first 200 initial states; its gain over scale 1 is measured on the other 200, in standard deviations of the frozen policy's outcome.
The final algorithm ends with this choice if the average over the three policies is above 0.05 for v = 0.7 or v = 0.5.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
POLICIES = ("hopper", "square_dsrl_td100_e3000", "can_dppo_e5000")


def main():
    out = {}
    for p in POLICIES:
        y, sd = {}, None
        for v in ("1.0", "0.7", "0.5"):
            r = json.loads((ROOT / f"results/x45_deploy_noise/{p}__noise{v}__s351.json").read_text())
            y[v] = np.array([float(o) for o in r["outcomes"]])
        frozen = json.loads((ROOT / f"artifacts/phase3/x43_fade/{p}__fade__s351/history.json").read_text())[0]
        sd = frozen["se"] * frozen["rollouts"] ** 0.5
        out[p] = dict(sd=sd, scores={v: float(a.mean()) for v, a in y.items()})
        for v in ("0.7", "0.5"):
            use = y[v][:200].mean() > y["1.0"][:200].mean()
            out[p][v] = dict(chosen=bool(use), gain=float((y[v][200:] - y["1.0"][200:]).mean() / sd) if use else 0.0)
        print(p, out[p])
    mean = {v: float(np.mean([out[p][v]["gain"] for p in POLICIES])) for v in ("0.7", "0.5")}
    (ROOT / "results/x45.json").write_text(json.dumps(dict(policies=out, average=mean, included=bool(max(mean.values()) > 0.05)), indent=1))
    print("average gain", mean, "included" if max(mean.values()) > 0.05 else "not included")


if __name__ == "__main__":
    main()
