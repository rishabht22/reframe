#!/usr/bin/env python3
"""What PPO gains on a policy against the efficiency measured before training, from results/stage_y.json.

  python scripts/figures/training.py --spec configs/phase3/figures.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from style import COLUMN, INK, MUTED, plt  # noqa: E402

from reframe.paths import REPO  # noqa: E402

LOOK = {"full": ("All directions", "#257de0", "o"), "balanced4": ("Four balanced directions", "#c2347a", "D")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--analysis", default="results/stage_y.json")
    a = ap.parse_args()
    spec, h = json.loads(Path(a.spec).read_text()), json.loads((REPO / a.analysis).read_text())["H3"]
    fig, ax = plt.subplots(figsize=(COLUMN, 2.1))
    ax.axhline(0, color=MUTED, linewidth=0.6)
    for q in h["points"]:
        _, c, m = LOOK[q["method"]]
        x = np.sqrt(max(q["r2"], 0))
        ax.plot([x] * len(q["gains"]), q["gains"], ".", color=c, alpha=0.45, markersize=3.5, markeredgewidth=0)
        ax.plot(x, q["gain"], m, color=c, markeredgecolor="white", markeredgewidth=0.5, markersize=5)
    for p in {q["policy"] for q in h["points"]}:
        z = [(np.sqrt(max(q["r2"], 0)), q["gain"]) for q in h["points"] if q["policy"] == p]
        z.sort()
        ax.plot(*zip(*z), color=MUTED, linewidth=0.5, zorder=1)
        ax.annotate(spec["names"][p], z[-1], xytext=(4, 2), textcoords="offset points", fontsize=6, color=INK)
    ax.set_xlabel("Correlation of judge and outcome, measured before training"); ax.set_ylabel("Gain after training (s.d.)")
    ax.text(0.98, 0.04, f"rank correlation over policies {h['spearman']:.2f}", transform=ax.transAxes, ha="right", fontsize=6.5, color=INK)
    ax.margins(x=0.14)
    fig.legend([plt.Line2D([], [], color=c, marker=m, linestyle="", markeredgecolor="white") for _, c, m in LOOK.values()], [n for n, _, _ in LOOK.values()],
               loc="upper center", ncol=2, frameon=False, handletextpad=0.2, bbox_to_anchor=(0.5, 1.04), fontsize=6.5)
    out = REPO / spec["out"] / "training.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out); fig.savefig(out.with_suffix(".png"), dpi=200) if spec.get("png") else None
    print(out)


if __name__ == "__main__":
    main()
