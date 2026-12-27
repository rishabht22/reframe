#!/usr/bin/env python3
"""Gain of one step as a function of its size, measured and predicted by the law (results of scripts/step_response.py).

    python scripts/figures/step_response.py [--per-r2 5000] [--out paper/figures/step_response.pdf] [--png]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import numpy as np  # noqa: E402
from style import MUTED, PAGE, plt  # noqa: E402

from reframe.luck.law import predicted, predicted_score  # noqa: E402
from reframe.paths import REPO  # noqa: E402

PANELS = [("can_dppo_e5000", "Can e5000"), ("square_dsrl_td100_e3000", "Square td100"), ("hopper", "Hopper")]
COLOR = ["#257de0", "#f47230"]


def chosen(d, per_r2):
    """The budget of the step rule: proportional to the efficiency, and for success rates at most the budget at which the law predicts certain success."""
    c = per_r2 * d["efficiency"] * min((d["sd"] / d["first_sd"]) ** 2, 1.0)
    return min(c, d["certain"]) if d["certain"] is not None else c


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-r2", type=float, default=5000); ap.add_argument("--results", default="results/x40_step_response"); ap.add_argument("--out", default="paper/figures/step_response.pdf"); ap.add_argument("--png", action="store_true")
    a = ap.parse_args()
    fig, axes = plt.subplots(1, 3, figsize=(PAGE, 1.75), gridspec_kw=dict(wspace=0.36))
    pos = np.log1p
    for ax, (p, title) in zip(axes, PANELS):
        D = sorted((json.loads(f.read_text()) for f in (REPO / a.results).glob(f"{p}__q*.json")), key=lambda d: d["iteration"])
        for d, c in zip(D, COLOR):
            k = 100 if d["binary"] else 1
            x = np.array([float(v) for v in d["results"]])
            y, e = (np.array([d["results"][v][q] for v in d["results"]]) * k for q in ("score", "se"))
            grid = np.expm1(np.linspace(0, pos(200), 200))
            base = y[0] / k                                                     # both start at the measured score of the controller before the step
            law = [predicted(base, d["efficiency"], v) if d["binary"] else predicted_score(base, d["sd"] ** 2, d["efficiency"], v) for v in grid]
            ax.plot(pos(grid), np.array(law) * k, color=c, linewidth=1.0, linestyle=(0, (3, 2)))
            ax.errorbar(pos(x), y, e, color=c, marker="os"[d["iteration"] > 0], markeredgecolor="white", markeredgewidth=0.5, elinewidth=0.8)
            b = chosen(d, a.per_r2)
            ax.annotate("", (pos(b), np.interp(pos(b), pos(x), y)), xytext=(0, -13), textcoords="offset points", arrowprops=dict(arrowstyle="-|>", color=c, linewidth=0.9, shrinkA=0, shrinkB=3, mutation_scale=6))
        ax.legend([plt.Line2D([], [], color=c, marker="os"[d["iteration"] > 0], markeredgecolor="white", markeredgewidth=0.5) for d, c in zip(D, COLOR)][::-1], [f"iteration {d['iteration'] + 1}" for d in D][::-1],
                  loc="lower left" if p != "hopper" else "upper left", frameon=False, fontsize=6.5, borderaxespad=0.2)
        ax.set_title(title); ax.set_xticks(pos(np.array([0, 3, 12, 50, 200]))); ax.set_xticklabels(["0", "3", "12", "50", "200"]); ax.set_xlabel("Step size (nats)")
        ax.set_ylabel("Success (%)" if p != "hopper" else "Return")
        if p != "hopper":
            ax.set_ylim(0, 105)
        else:
            ax.set_ylim(800, 3400)
    fig.legend([plt.Line2D([], [], color=MUTED, marker="o", markeredgecolor="white"), plt.Line2D([], [], color=MUTED, linewidth=1.0, linestyle=(0, (3, 2))), plt.Line2D([], [], color=MUTED, marker=r"$\uparrow$", linestyle="", markersize=6)],
               ["Measured", "Predicted by the efficiency", "Step size of our rule"], loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.13))
    out = REPO / a.out
    fig.savefig(out)
    if a.png:
        (REPO / "artifacts/figures").mkdir(parents=True, exist_ok=True); fig.savefig(REPO / "artifacts/figures" / (out.stem + ".png"), dpi=200)
    print(out)


if __name__ == "__main__":
    main()
