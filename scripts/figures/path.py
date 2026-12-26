#!/usr/bin/env python3
"""Steering in rounds: score after every round with the prediction written down before it, and predicted against measured gain of every round.

  python scripts/figures/path.py --spec configs/phase3/figures.json --config configs/phase3/<name>.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import numpy as np  # noqa: E402
from style import INK, MUTED, PAGE, plt  # noqa: E402

from reframe.paths import REPO  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True); ap.add_argument("--config", required=True)
    a = ap.parse_args()
    spec, cfg = json.loads(Path(a.spec).read_text()), json.loads(Path(a.config).read_text())
    runs = {json.loads(f.read_text())["policy"]: json.loads(f.read_text()) for f in sorted((REPO / "results" / cfg["name"]).glob(f"*__s{cfg['seeds'][0]}.json"))}
    runs = [runs[p] for p in cfg["policies"] if p in runs]
    cols = {4: 4, 5: 5, 9: 5, 10: 5}.get(len(runs), min(len(runs), 4))
    lines = -(-len(runs) // cols)
    H = 0.55 + 1.15 * lines                                         # inches: legend on top, axis label below
    fig, axes = plt.subplots(lines, cols, figsize=(PAGE, H), sharex=True, squeeze=False)
    for ax, r in zip(axes.flat, runs):
        R = r["rounds"]
        base, sd = R[0]["score"], R[0]["sd"]
        y = np.array([(q["score"] - base) / sd for q in R])
        ax.axhline(0, color=MUTED, linewidth=0.6)
        ax.errorbar(range(len(R)), y, yerr=[q["se"] / sd for q in R], fmt="o-", color="#257de0", markersize=3.5, linewidth=1.2, elinewidth=0.7)
        ax.plot([i + 1 for i in range(len(R) - 1)], [(q["predicted"] - base) / sd for q in R[:-1]], "o", color=INK, markerfacecolor="white", markeredgewidth=0.8, markersize=4.5, zorder=1)
        f = (lambda v: f"{100 * v:.0f}%") if R[0]["binary"] else (lambda v: f"{v:,.0f}")
        ax.set_title(f"{spec['names'][r['policy']]}: {f(R[0]['score'])} to {f(R[-1]['score'])}", loc="left"); ax.set_xticks(range(len(R)))
        ax.set_ylim(min(-0.25, y.min() - 0.1), max(0.5, y.max() + 0.25))
    for ax in axes.flat[len(runs):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Gain (s.d.)")
    for c in range(cols):
        low = [axes[i, c] for i in range(lines) if axes[i, c].get_visible()][-1]
        low.set_xlabel("Round"); low.tick_params(labelbottom=True)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.2 / H))
    fig.legend([plt.Line2D([], [], color="#257de0", marker="o", markersize=3.5), plt.Line2D([], [], color=INK, marker="o", markerfacecolor="white", linestyle="", markersize=4.5)], ["Measured", "Predicted before the round"],
               loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0), borderaxespad=0.1)
    out = REPO / spec["out"] / "path.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out); fig.savefig(out.with_suffix(".png"), dpi=200) if spec.get("png") else None
    print(out, sum(len(r["rounds"]) - 1 for r in runs), "steps")


if __name__ == "__main__":
    main()
