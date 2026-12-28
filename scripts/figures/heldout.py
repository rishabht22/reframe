#!/usr/bin/env python3
"""Two panels about predictions on held-out policies (results/y16.json): the efficiency of the frozen policy against the share of failures removed by training, and the predicted against the measured gain of every step.

    python scripts/figures/heldout.py [--results results/y16.json] [--out paper/figures/heldout.pdf] [--png]
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "scripts/figures")]
import numpy as np  # noqa: E402
from style import INK, MUTED, plt  # noqa: E402
from y14_table import NAMES  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"
WALK = ("walker2d", "halfcheetah", "hopper")
PLACE = {"lift_dppo_e5000": (2, -9, "center"), "lift_dppo_e8000": (-4, 3, "right"), "can_ph_h1": (4, -3, "left"), "can_mh_h1": (-4, -7, "right")}   # offset and alignment of a label, where the default would cover something


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results/y16.json"); ap.add_argument("--out", default="paper/figures/heldout.pdf"); ap.add_argument("--png", action="store_true"); ap.add_argument("--nats", type=float, default=30, help="larger steps are drawn as open markers"); ap.add_argument("--limit", type=float, default=2.0, help="end of the axis of predicted gains")
    a = ap.parse_args()
    d = json.loads((ROOT / a.results).read_text())
    fig, (l, r) = plt.subplots(1, 2, figsize=(3.25, 1.75), gridspec_kw=dict(wspace=0.5))
    for p, q in d["before_training"]["policies"].items():
        x, y = max(q["r2"], 1e-4), 100 * q["share"]
        l.plot(x, y, "o", color=BLUE, markeredgecolor="white", markeredgewidth=0.5)
        dx, dy, ha = PLACE.get(p, (4, -3, "left"))
        l.annotate(NAMES[p], (x, y), (dx, dy), textcoords="offset points", ha=ha, fontsize=5.5, color=INK)
    l.set_xscale("log"); l.set_xlim(8e-5, 1.2); l.set_xticks([1e-4, 1e-3, 1e-2, 1e-1]); l.set_ylim(-5, 105)
    l.set_xlabel("Efficiency of the frozen policy"); l.set_ylabel("Failures removed (%)")
    top = a.limit
    for walk, c, m in ((False, BLUE, "o"), (True, ORANGE, "s")):
        for large in (False, True):                                 # large steps are open markers; a prediction beyond the axis is drawn at its end, with its value
            P = [(s["predicted"], s["measured"]) for s in d["steps"] if (s["policy"] in WALK) == walk and (s["budget"] > a.nats) == large]
            if P:
                x, y = np.array(P).T
                r.plot(np.minimum(x, top), y, m, color=c, markersize=2.8 if large else 2.4, markerfacecolor="none" if large else c, markeredgecolor=c if large else "white", markeredgewidth=0.7 if large else 0.3, clip_on=False, label=None if large else "Locomotion" if walk else "Manipulation")
                for u, v in P:
                    if u > top:
                        r.annotate(f"{u:.1f}", (top, v), (-3, 2), textcoords="offset points", ha="right", fontsize=5, color=c)
    r.plot([0, top], [0, top], color=MUTED, linewidth=0.7, linestyle=(0, (4, 2)))
    r.set_xlim(-0.05 * top, top)
    r.set_xlabel("Predicted gain (s.d.)"); r.set_ylabel("Measured gain (s.d.)"); r.legend(frameon=False, fontsize=5.5, loc="upper left", handletextpad=0.1, borderaxespad=0.1)
    out = ROOT / a.out
    fig.savefig(out)
    if a.png:
        (ROOT / "artifacts/figures").mkdir(parents=True, exist_ok=True); fig.savefig(ROOT / "artifacts/figures" / (out.stem + ".png"), dpi=220)
    print(out)


if __name__ == "__main__":
    main()
