#!/usr/bin/env python3
"""Where the can lies when the task first succeeds, seen from above, before and after training for precise placement.

  python scripts/figures/placement.py --spec configs/redesign/figure_placement.json

Reads the object positions that every run keeps for its first and last evaluation (results/<setting D2>/*.json).  One panel per controller;
all evaluation episodes of the listed seeds are drawn, nothing is selected.  The frozen policy is the evaluation before training.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from style import COLOR, INK, MUTED, PAGE, plt  # noqa: E402

from reframe.paths import REPO  # noqa: E402

HALF = np.array([0.0975, 0.1225])                 # half the bin compartment in metres (reframe/envs/rewards.py: region_half)


def episodes(spec, method, seeds, when):
    """Offsets of the can from the centre of its compartment in cm, successful episodes only, and how many episodes there were."""
    off, met, n = [], [], 0
    for s in seeds:
        e = json.loads((REPO / "results" / spec["experiment"] / f"{method}_s{s}.json").read_text())["summary"]["evals"][when]
        ok = np.array(list(e["outcomes"])) == "1"
        off.append(np.array(e["object_end"])[ok, :2] - spec["target_xy"]); met.append((np.array(list(e["objective_outcomes"])) == "1")[ok])
        n += e["n"]
    return 100 * np.concatenate(off), np.concatenate(met), n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True)
    spec = json.loads(Path(ap.parse_args().spec).read_text())
    fig, axes = plt.subplots(1, len(spec["panels"]), figsize=(PAGE * len(spec["panels"]) / 4, 1.75), sharey=True)
    h = 100 * HALF
    for ax, p in zip(np.atleast_1d(axes), spec["panels"]):
        o, met, n = episodes(spec, p["method"], spec["seeds"], p["when"])
        inside = (np.abs(o) < h / 2).all(1)
        if not np.array_equal(inside, met):       # the drawn square must be the rule the simulator applied
            sys.exit(f"{p['title']}: {np.sum(inside != met)} episodes disagree with the recorded objective")
        c = COLOR.get(p.get("color"), MUTED)
        ax.add_patch(plt.Rectangle((-h[1], -h[0]), 2 * h[1], 2 * h[0], fill=False, edgecolor=INK, linewidth=0.9))
        ax.add_patch(plt.Rectangle((-h[1] / 2, -h[0] / 2), h[1], h[0], facecolor="#efefef", edgecolor=MUTED, linewidth=0.6, linestyle=(0, (3, 2))))
        ax.plot(o[~met, 1], o[~met, 0], "x", color=c, markersize=2.4, markeredgewidth=0.5, alpha=0.55)
        ax.plot(o[met, 1], o[met, 0], "o", color=c, markersize=2.4, markeredgewidth=0, alpha=0.6)
        ax.set_title(p["title"], loc="left"); ax.set_aspect("equal"); ax.grid(False)
        ax.set_xlim(-h[1] - 1, h[1] + 1); ax.set_ylim(-h[0] - 1, h[0] + 1)
        ax.set_xlabel(f"cm from the centre\n{100 * met.sum() / n:.0f}% middle, {100 * len(met) / n:.0f}% bin")
        ax.spines[:].set_visible(False); ax.set_xticks([-10, -5, 0, 5, 10]); ax.set_yticks([-5, 0, 5])
    fig.tight_layout(w_pad=0.8)
    fig.savefig(REPO / spec["out"])
    fig.savefig(REPO / "artifacts/figures" / (Path(spec["out"]).stem + ".png"), dpi=200)


if __name__ == "__main__":
    main()
