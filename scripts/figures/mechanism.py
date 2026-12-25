#!/usr/bin/env python3
"""Two ablations.  a: AUC against the number of steered directions (E1).  b: success of the frozen policy when only a part of its noise is kept (C3).

  python scripts/figures/mechanism.py [--only a|b]     # -> paper/phase_two/figures/mechanism.pdf

a: means over five training seeds, bars are 95% t intervals.  b: 200 episodes per point, bars are 95% Wilson intervals; hollow marks give the
share of episodes in which the can was lifted.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parent)]
import numpy as np  # noqa: E402
from style import COLOR, INK, MARK, MUTED, PAGE, plt  # noqa: E402

from reframe.paths import REPO  # noqa: E402

ROWS = [("all", "All 28 directions"), ("none", "No noise"), ("only_gripper", "Only gripper-only, 4"), ("only_raw", "Only raw, 4"), ("only_balanced", "Only balanced, 4"),
        ("only_random", "Only random, 4"), ("without_gripper", "All but gripper-only, 4"), ("without_balanced", "All but balanced, 4")]
POLICIES = [("can_e5000", "Can (5000)"), ("can_e8000", "Can (8000)"), ("square", "Square")]


def directions(ax):
    t = json.loads((REPO / "results/e1_number_of_directions/table.json").read_text())
    x = np.arange(3)
    for name, shift, end in (("raw", -0.05, "Raw"), ("balanced", 0.05, "Balanced")):
        d = [t["by_k"][k][name] for k in ("2", "4", "8")]
        y = 100 * np.array([v["mean"] for v in d])
        ax.vlines(x + shift, *(100 * np.array([v["ci95"] for v in d]).T), color=COLOR[name], linewidth=1.2)
        ax.plot(x + shift, y, color=COLOR[name], marker=MARK[name], markeredgecolor="white", markeredgewidth=0.6, label=end)
    ax.vlines(3, *(100 * np.array(t["full"]["ci95"])), color=COLOR["full"], linewidth=1.2)
    ax.plot(3, 100 * t["full"]["mean"], MARK["full"], color=COLOR["full"], markeredgecolor="white", markeredgewidth=0.6, label="All")
    ax.axhline(100 * t["frozen"]["mean"], color=MUTED, linewidth=0.8, linestyle=(0, (3, 2)))
    ax.text(3.3, 100 * t["frozen"]["mean"] - 0.5, "frozen policy", ha="right", va="top", color=MUTED, fontsize=6)
    ax.set_xticks([0, 1, 2, 3], ["2", "4", "8", "28"]); ax.set_xlim(-0.3, 3.35); ax.grid(axis="x", visible=False)
    ax.set_xlabel("Steered directions"); ax.set_ylabel("Area under the curve (%)"); ax.set_title("a  Number of directions", loc="left")
    lo, hi = min(ax.get_ylim()[0], 100 * t["frozen"]["mean"] - 4), ax.get_ylim()[1]
    ax.set_ylim(lo, hi + 0.2 * (hi - lo))                                        # room for the legend
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(-0.02, 1.02), ncols=3, handlelength=1.2, handletextpad=0.4, columnspacing=0.8, borderpad=0)


def noise(axes, table):
    for ax, (p, title) in zip(axes, POLICIES):
        for i, (c, _) in enumerate(ROWS):
            r = table[p][c]
            ax.plot(100 * np.array(r["success_ci95"]), [i, i], color=INK, linewidth=1.3, solid_capstyle="round")
            if p != "square":                                                    # C3 counted the falling nut as lifted (EXPERIMENTS.md, C3 outcome)
                ax.plot(100 * r["lifted"], i, "o", color=MUTED, markerfacecolor="white", markersize=4, markeredgewidth=0.8)
            ax.plot(100 * r["success"], i, "o", color=INK, markeredgecolor="white", markeredgewidth=0.6, markersize=5)
        ax.axvline(100 * table[p]["all"]["success"], color=MUTED, linewidth=0.8, linestyle=(0, (3, 2)), zorder=0)
        ax.set_ylim(len(ROWS) - 0.5, -0.5); ax.set_xlim(0, 100); ax.set_yticks(range(len(ROWS)), [r[1] for r in ROWS] if ax is axes[0] else [])
        ax.tick_params(axis="y", length=0, labelcolor=INK); ax.grid(axis="y", visible=False)
        ax.set_title(("b  " if ax is axes[0] else "") + title, loc="left"); ax.set_xlabel("Episodes (%)")
    h = [axes[0].plot([], [], "o", color=INK, markersize=5)[0], axes[0].plot([], [], "o", color=MUTED, markerfacecolor="white", markersize=4)[0]]
    axes[0].figure.legend(h, ["success", "lifted"], frameon=False, loc="lower right", bbox_to_anchor=(0.452, 0.015), ncols=2, handletextpad=0.1, columnspacing=0.8, borderpad=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices="ab"); ap.add_argument("--out", default=str(REPO / "paper/phase_two/figures/mechanism.pdf"))
    a = ap.parse_args()
    fig = plt.figure(figsize=(PAGE, 1.95))
    axes = [fig.add_axes((x, 0.21, w, 0.68)) for x, w in ((0.055, 0.215), (0.462, 0.16), (0.647, 0.16), (0.832, 0.16))]
    if a.only != "b":
        directions(axes[0])
    if a.only != "a":
        noise(axes[1:], json.loads((REPO / "results/c3_noise_parts/table.json").read_text())["table"])
    fig.savefig(a.out); fig.savefig(REPO / "artifacts/figures" / (Path(a.out).stem + ".png"), dpi=200)


if __name__ == "__main__":
    main()
