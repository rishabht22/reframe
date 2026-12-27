#!/usr/bin/env python3
"""Efficiency on new starts against the number of recorded episodes, from results/x9_data (policies used for development).

  python scripts/figures/data.py --spec configs/phase3/figures.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from style import INK, MUTED, PAGE, plt  # noqa: E402

from reframe.paths import REPO  # noqa: E402

LOOK = {"all": ("All directions", "#257de0", "o"), "raw4": ("Strongest four", "#e0a100", "s"), "balanced4": ("Balanced four", "#c2347a", "D"), "random4": ("Random four", MUTED, "^")}
SHOWN = ("can_dppo_e5000", "hopper", "square_dsrl_td100_e3000")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True)
    spec = json.loads(Path(ap.parse_args().spec).read_text())
    fig, axes = plt.subplots(1, 3, figsize=(PAGE, 1.75), sharey=True)
    for ax, p in zip(axes, SHOWN):
        d = json.loads((REPO / f"results/x9_data/{p}.json").read_text())
        for k, (_, c, m) in LOOK.items():
            N = sorted({r["N"] for r in d["rows"] if r["family"] == k})
            if not N:
                continue
            v = [[r["r2"] for r in d["rows"] if r["family"] == k and r["N"] == n] for n in N]
            ax.errorbar(N, [np.mean(q) for q in v], [np.std(q, ddof=1) / len(q) ** 0.5 for q in v], color=c, marker=m, markersize=4, linewidth=1.2, elinewidth=0.8, markeredgecolor="white", markeredgewidth=0.4)
        ax.axhline(0, color=MUTED, linewidth=0.6)
        ax.set_xscale("log"); ax.set_xticks([100, 300, 1000]); ax.set_xticklabels(["100", "300", "1,000"]); ax.minorticks_off()
        ax.set_title(spec["names"][p], loc="left", color=INK); ax.set_xlabel("Rollouts used for fitting")
    axes[0].set_ylabel(r"Efficiency $R^2$")
    fig.legend([plt.Line2D([], [], color=c, marker=m, markeredgecolor="white", linewidth=1.2) for _, c, m in LOOK.values()], [n for n, _, _ in LOOK.values()], loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.13))
    out = REPO / spec["out"] / "data.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out); fig.savefig(out.with_suffix(".png"), dpi=200) if spec.get("png") else None
    print(out)


if __name__ == "__main__":
    main()
