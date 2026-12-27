#!/usr/bin/env python3
"""How iterative noise steering works on a robot: measured and predicted score (top) and size of every step (bottom), against simulator steps.

    python scripts/figures/trace.py --runs "artifacts/phase3/x47_newest/{policy}__law__s351/history.json" [--out paper/figures/trace.pdf] [--png]

The open circle at an iteration is the score that the law predicts for it, written down in the iteration before.  A bar is the KL budget of the step that follows an iteration; no bar means that the controller did not change.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parent)]
import numpy as np  # noqa: E402
from style import MUTED, PAGE, plt  # noqa: E402

from reframe.paths import REPO  # noqa: E402

PANELS = [("can_dppo_e5000", "Can e5000"), ("square_dsrl_td100_e3000", "Square td100"), ("hopper", "Hopper")]
BLUE, ORANGE = "#257de0", "#f47230"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True); ap.add_argument("--out", default="paper/figures/trace.pdf"); ap.add_argument("--png", action="store_true")
    a = ap.parse_args()
    H = {p: REPO / a.runs.format(policy=p) for p, _ in PANELS}
    shown = [(p, t, json.loads(H[p].read_text())) for p, t in PANELS if H[p].exists()]
    fig, axes = plt.subplots(2, len(shown), figsize=(PAGE, 2.35), sharex="col", squeeze=False, gridspec_kw=dict(height_ratios=[2.2, 1], hspace=0.12, wspace=0.3))
    for (ax, bx), (p, title, h) in zip(axes.T, shown):
        h = h if isinstance(h, list) else h["history"]
        k = 100 if h[0]["binary"] else 1
        x = np.r_[0, np.cumsum([q["steps"] for q in h])[:-1]] / 1e6
        y, e = (np.array([q[v] for q in h]) * k for v in ("score", "se"))
        ax.errorbar(x, y, e, color=BLUE, marker="o", markersize=3, markeredgecolor="white", markeredgewidth=0.4, linewidth=1.2, elinewidth=0.7)
        told = [(b, q["predicted"] * k) for q, b in zip(h, x[1:]) if q.get("budget", 0) > 0]
        if told:
            ax.plot(*zip(*told), linestyle="", marker="o", markersize=4, markerfacecolor="none", markeredgecolor=ORANGE, markeredgewidth=0.9)
        c = np.array([q.get("budget", 0.0) for q in h])
        bx.bar(x[c > 0], np.log10(1 + c[c > 0]), width=0.028, color=MUTED)
        for q, u in zip(h, x):
            if q.get("undone"):
                ax.annotate("undone", (u, q["score"] * k), xytext=(0, -9), textcoords="offset points", ha="center", fontsize=6)
        ax.set_title(title); ax.set_xlim(-0.03, 1.05); bx.set_ylim(0, np.log10(1 + 400)); bx.set_yticks(np.log10(1 + np.array([0, 10, 100]))); bx.set_yticklabels(["0", "10", "100"])
        ax.set_ylim(*((0, 105) if k == 100 else (0, None)))
        ax.set_ylabel("Success (%)" if k == 100 else "Return"); bx.set_ylabel("Step (nats)"); bx.set_xlabel("Simulator steps (M)")
    fig.align_ylabels(axes)
    fig.legend([plt.Line2D([], [], color=BLUE, marker="o", markersize=3, linewidth=1.2), plt.Line2D([], [], linestyle="", marker="o", markersize=4, markerfacecolor="none", markeredgecolor=ORANGE), plt.Rectangle((0, 0), 1, 1, color=MUTED)],
               ["Measured", "Predicted before the step", "Step size"], loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.06))
    out = REPO / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    if a.png:
        fig.savefig(REPO / "artifacts/figures" / (out.stem + ".png"), dpi=200)
    print(out)


if __name__ == "__main__":
    main()
