#!/usr/bin/env python3
"""The registered choice of the final algorithm among the variants of iterative steering (EXPERIMENTS.md, X38, X43, X47, X48, X53, X56, X58).

    python scripts/choose.py          # writes results/choice.json

Criterion: average score over the first 1.0 million simulator steps (area under the learning curve), divided by the score of the frozen policy, averaged over Hopper, Square td100 and Can e5000, seed 351.
Stability: on every policy the mean of the last four iterations is within 5 points of success or 5% of return of the best four in a row.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import numpy as np  # noqa: E402
from curves import curve, summary  # noqa: E402

POLICIES = ("hopper", "square_dsrl_td100_e3000", "can_dppo_e5000")
VARIANTS = dict(pooled="x36_pooled", k2000="x39_knows", fade="x43_fade", along5="x46_one_percent", law="x47_newest", pull="x47_newest", same="x48_same", td="x53_td", x56="x56_final", x58="x58_final")


def stability(y, binary, n=4):
    m = np.convolve(y, np.ones(n) / n, "valid")
    return dict(last=float(m[-1]), best=float(m.max()), stable=bool(m[-1] >= m.max() - 0.05) if binary else bool(m[-1] >= 0.95 * m.max()))


def main():
    out = {}
    for v, stage in VARIANTS.items():
        q = {}
        for p in POLICIES:
            f = ROOT / f"results/{stage}/{p}__{'final' if v in ('x56', 'x58') else v}__s351.json"
            if f.exists():
                r = json.loads(f.read_text())
                x, y, _ = curve(r, "iterations")
                s = summary(x, y, 1e6)
                q[p] = dict(ratio=s["average"] / y[0], covered=s["covered"], **stability(y, r["history"][0]["binary"]))
        out[v] = dict(policies=q, complete=len(q) == len(POLICIES), criterion=float(np.mean([a["ratio"] for a in q.values()])) if len(q) == len(POLICIES) else None, stable=all(a["stable"] for a in q.values()) if len(q) == len(POLICIES) else None)
        print(f"{v:8s}", "criterion " + (f"{out[v]['criterion']:.3f}" if out[v]["complete"] else "  -  "), "stable" if out[v]["stable"] else "not stable" if out[v]["complete"] else "incomplete", " ".join(f"{p[:6]}: {a['ratio']:.3f}, last {a['last']:.4g}, best {a['best']:.4g}{'' if a['stable'] else ' (!)'};" for p, a in q.items()))
    (ROOT / "results/choice.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
