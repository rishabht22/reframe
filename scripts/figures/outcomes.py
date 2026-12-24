#!/usr/bin/env python3
"""How the evaluation episodes end, from the table of scripts/failure_analysis.py.

  python scripts/figures/outcomes.py --spec configs/redesign/figure_outcomes.json

One bar per method and setting, 100 episodes for each of five training seeds.  The outcomes are ordered by how far the robot got, so one hue from light to dark is enough.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import COLUMN, INK, plt  # noqa: E402

from reframe.paths import REPO  # noqa: E402

PARTS = [("not lifted", "not lifted", "#aab7c9"), ("dropped", "dropped", "#8396ae"), ("held", "still held", "#5d7492"), ("missed", "objective missed", "#3b5474"), ("met", "objective met", "#1a2f4c")]
ROWS = [("frozen", "Frozen policy"), ("raw_k4", "Raw, 4"), ("gripper_k4", "Gripper-only, 4"), ("balanced_k4", "Balanced, 4 (ours)"), ("full", "All 28")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True)
    spec = json.loads(Path(ap.parse_args().spec).read_text())
    t = json.loads((REPO / spec["table"]).read_text())["table"]
    fig, axes = plt.subplots(len(t), 1, figsize=(COLUMN, 2.75), sharex=True)
    for ax, (s, d) in zip(axes, t.items()):
        for i, (m, _) in enumerate(ROWS):
            left = 0
            for j, (key, _, c) in enumerate(PARTS[::-1]):                         # the objective comes first, so its bars share a baseline
                v = 100 * d[m][key]["mean"]
                ax.barh(i, v, left=left, height=0.78, color=c, edgecolor="white", linewidth=0.7)
                if v >= 5:
                    ax.text(left + v / 2, i, f"{v:.0f}", ha="center", va="center_baseline", fontsize=5.5, color="white" if j < 3 else INK)
                left += v
        ax.set_xlim(0, 100); ax.set_ylim(len(ROWS) - 0.5, -0.5); ax.set_yticks(range(len(ROWS)), [x[1] for x in ROWS])
        ax.tick_params(axis="y", length=0, labelcolor=INK); ax.grid(False); ax.spines[["left", "bottom"]].set_visible(False); ax.tick_params(axis="x", length=0)
        ax.set_title(spec["titles"][s], loc="left", pad=2.5)
    axes[-1].set_xlabel("Share of the evaluation episodes (%)")
    fig.tight_layout(h_pad=0.4, rect=(0, 0, 1, 0.95))
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in PARTS[::-1]], [n for _, n, _ in PARTS[::-1]], loc="upper center", ncol=5, frameon=False, fontsize=5.8,
               handlelength=0.9, handleheight=0.9, handletextpad=0.35, columnspacing=0.8, borderaxespad=0.1)
    fig.savefig(REPO / spec["out"]); fig.savefig(REPO / "artifacts/figures" / (Path(spec["out"]).stem + ".png"), dpi=200)


if __name__ == "__main__":
    main()
