"""Square matched-KL curves from the raw evaluation summaries. No test states."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/ICONAS/users/rishabh/reframe/runs/adapt")
METHODS = (
    ("full_mean", "Full mean", "#4C78A8"),
    ("pss", "PSS-style", "#F58518"),
    ("reward_linear", "Reward-linear", "#54A24B"),
    ("random", "Random", "#E45756"),
)
SEEDS = (30, 31, 32)


def curve(method, seed):
    path = ROOT / f"lg_square_e3000_{method}_s{seed}_100k" / "eval_summary.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [r["train_steps"] for r in rows], [r["rate"] for r in rows]


def main():
    plt.rcParams.update({
        "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, ax = plt.subplots(figsize=(3.25, 2.45))
    for method, label, color in METHODS:
        for i, seed in enumerate(SEEDS):
            x, y = curve(method, seed)
            ax.plot(x, y, color=color, lw=1.0, alpha=0.9, label=label if i == 0 else None)
    ax.set_xlim(0, 110000)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Training steps")
    ax.set_ylabel("Success rate")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    destinations = [
        Path("paper/figures/square_matched_kl.pdf"),
        Path("/ICONAS/users/rishabh/reframe/runs/generality/square_e3000/square_matched_kl.pdf"),
    ]
    for dest in destinations:
        dest.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(dest)
    print("wrote", destinations[0], destinations[0].stat().st_size)


if __name__ == "__main__":
    main()
