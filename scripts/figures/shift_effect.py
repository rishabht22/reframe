#!/usr/bin/env python3
"""Figure: what a one-unit shift of the noise does, for each set of k = 4 directions (experiment C2).

  python scripts/figures/shift_effect.py    # results/c2_shift_effect/result.json -> paper/phase_two/figures/shift_effect.pdf
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from reframe.paths import REPO  # noqa: E402
from style import COLOR, INK, MARK, MUTED, PAGE, plt  # noqa: E402

PANELS = (("c1_can", "Can (5000)"), ("c1_can_e8000", "Can (8000)"), ("c1_square", "Square"))
# interface -> (colour key, label, label offset in points, horizontal alignment)
POINTS = {"raw_k4": ("raw", "raw", (-6, -2), "right"), "balanced_k4": ("balanced", "balanced", (0, 12), "center"),
          "full_k28": ("full", "all 28", (7, -2), "left"), "gripper_k4": (None, "gripper-only", (7, -2), "left"), "random_k4": (None, "random", (0, -14), "center")}
SQUARE = {"raw_k4": ((7, -2), "left"), "gripper_k4": ((-8, 14), "left"), "balanced_k4": ((7, -2), "left"), "random_k4": ((1, 6), "center")}

d = json.loads((REPO / "results/c2_shift_effect/result.json").read_text())["policies"]
fig, axes = plt.subplots(1, 3, figsize=(PAGE, 1.95), sharey=True, sharex=True, gridspec_kw=dict(wspace=0.08))
for ax, (key, title) in zip(axes, PANELS):
    for name, (c, label, off, ha) in POINTS.items():
        if key == "c1_square":
            off, ha = SQUARE.get(name, (off, ha))
        r = d[key]["interfaces"][name]
        x, y = r["arm_mm"]["mean"], 100 * r["flip"]["mean"]
        ex = [[x - r["arm_mm"]["ci95"][0]], [r["arm_mm"]["ci95"][1] - x]]
        ey = [[y - 100 * r["flip"]["ci95"][0]], [100 * r["flip"]["ci95"][1] - y]]
        ax.errorbar(x, y, xerr=ex, yerr=ey, color=COLOR.get(c, MUTED), marker=MARK.get(c, "^" if name == "gripper_k4" else "v"), ms=5, lw=1,
                    mec="white", mew=0.5, zorder=3)
        ax.annotate(label, (x, y), xytext=off, textcoords="offset points", ha=ha, color=INK, fontsize=6.5)
    ax.set_title(title, loc="left"); ax.set_xlim(0, 25); ax.set_ylim(0, 18)
axes[1].set_xlabel("change of the commanded hand motion (mm)")
axes[0].set_ylabel("decisions in which\nthe gripper flips (%)")
out = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "paper/phase_two/figures/shift_effect.pdf"
fig.savefig(out); print(out)
