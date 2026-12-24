#!/usr/bin/env python3
"""Final performance of every method, and the paired difference between the two rankings, from results/confirmatory/analysis.json.

  python scripts/figures/performance.py --spec configs/redesign/figure_performance.json

Left, one panel per setting: final score of each method minus the score of the frozen policy on the same episodes, mean over training
seeds with a 95% t interval, one small dot per seed.  Differences are shown because methods with fewer seeds saw fewer episodes.  Right: AUC of balanced minus raw, one dot per training seed, for each setting and for
the registered average over settings.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from style import COLOR, GRID, INK, MARK, MUTED, NAME, PAGE, plt  # noqa: E402

from reframe.paths import REPO  # noqa: E402

ROWS = [("balanced_k4", "Balanced, 4 (ours)"), ("raw_k4", "Raw, 4 (PSS-style)"), ("gripper_k4", "Gripper-only, 4"), ("random_k4", "Random, 4"),
        ("full", "All 28 directions"), ("residual", "Residual actions"), ("constant_noise", "Constant noise")]
LOOK = {"balanced_k4": "balanced", "raw_k4": "raw", "full": "full"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True)
    spec = json.loads(Path(ap.parse_args().spec).read_text())
    r = json.loads((REPO / spec["analysis"]).read_text())
    names = [s["name"] for s in r["spec"]["settings"]]
    n = len(names)
    fig, axes = plt.subplots(1, n + 1, figsize=(PAGE, 2.0), gridspec_kw=dict(width_ratios=[1] * n + [1.25]))
    for ax, s in zip(axes, names):
        d = r["settings"][s]
        for i, (m, _) in enumerate(ROWS):
            if m not in d["methods"]:
                ax.text(0.14, i, "not run", transform=ax.get_yaxis_transform(), va="center", color=MUTED, fontsize=6)
                continue
            f = d["methods"][m]["gain"]
            c, mk = (COLOR[LOOK[m]], MARK[LOOK[m]]) if m in LOOK else (MUTED, "o")
            v = 100 * np.array(list(f["per_seed"].values()))
            ax.plot(v, np.full(len(v), i) + 0.28, ".", color=c, alpha=0.45, markersize=3, markeredgewidth=0)
            ax.plot(100 * np.array(f["ci95"]), [i, i], color=c, linewidth=1.5, solid_capstyle="round")
            ax.plot(100 * f["mean"], i, mk, color=c, markeredgecolor="white", markeredgewidth=0.6, markersize=5.5)
        ax.axvline(0, color=INK, linewidth=0.8)
        ax.set_title(spec["titles"][s], loc="left"); ax.set_xlabel(spec["xlabels"][s])
        ax.set_ylim(len(ROWS) - 0.5, -0.6); ax.set_yticks(range(len(ROWS)), [x[1] for x in ROWS] if ax is axes[0] else [])
        ax.tick_params(axis="y", length=0, labelcolor=INK); ax.grid(axis="y", visible=False)
    ax = axes[-1]
    rows = [(spec["short"][s], r["settings"][s]["difference"]) for s in names] + [("Average", r["primary"])]
    for i, (_, d) in enumerate(rows):
        last = i == len(rows) - 1
        v, c = 100 * np.array(list(d["per_seed"].values())), INK if last else MUTED
        ax.plot(v, np.full(len(v), i) + 0.26, ".", color=c, alpha=0.5, markersize=4, markeredgewidth=0)
        ax.plot(100 * np.array(d["ci95"]), [i, i], color=c, linewidth=2 if last else 1.5, solid_capstyle="round")
        ax.plot(100 * d["mean"], i, "o", color=c, markeredgecolor="white", markeredgewidth=0.6, markersize=6 if last else 5)
    ax.axvline(0, color=INK, linewidth=0.8)
    lim = 108 * max(abs(x) for _, d in rows for x in [*d["per_seed"].values(), *d["ci95"]])
    ax.set_xlim(-lim, lim); ax.set_ylim(len(rows) - 0.45, -0.6); ax.set_yticks(range(len(rows)), [x[0] for x in rows])
    ax.tick_params(axis="y", length=0, labelcolor=INK); ax.grid(axis="y", visible=False)
    ax.set_title("Paired difference per seed", loc="left"); ax.set_xlabel("AUC, balanced minus raw (points)")
    fig.tight_layout(w_pad=0.9)
    fig.savefig(REPO / spec["out"])
    fig.savefig(REPO / "artifacts/figures" / (Path(spec["out"]).stem + ".png"), dpi=200)


if __name__ == "__main__":
    main()
