"""Closed-loop tracker curves from the registered run. Measured returns only."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC = Path("/ICONAS/users/rishabh/reframe/runs/phase2/p2seq_track_v1/result.json")
SERIES = (
    ("step_full", "Step map", "#E45756"),
    ("identity_ridge", "Best linear axis", "#4C78A8"),
    ("identity_full", "Identity, full space", "#54A24B"),
    ("learned", "Learned map", "#F58518"),
)


def mean_curve(rows):
    cols = list(zip(*(r["J"] for r in rows)))
    return [sum(c) / len(c) for c in cols]


def main():
    data = json.loads(SRC.read_text())
    plt.rcParams.update({
        "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.55), sharey=True)
    x = list(range(41))
    for ax, plant, title in zip(axes, ("feature", "linear"), ("Feature thrust", "Linear thrust")):
        for name, label, color in SERIES:
            rows = [r for r in data["rows"] if r["plant"] == plant and r["interface"] == name]
            ax.plot(x, mean_curve(rows), color=color, lw=1.5, label=label)
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("Update (latent KL 0.01 when the gradient is nonzero)")
        ax.set_xlim(0, 40)
    axes[0].set_ylabel("Expected return")
    axes[0].legend(frameon=False, loc="lower right")
    fig.tight_layout()
    destinations = [
        Path("paper/figures/phase2_tracker.pdf"),
        Path("/ICONAS/users/rishabh/reframe/runs/phase2/figures/phase2_tracker.pdf"),
    ]
    for dest in destinations:
        dest.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(dest)
    print("wrote", destinations[0], destinations[0].stat().st_size)


if __name__ == "__main__":
    main()
