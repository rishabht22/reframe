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

from path import points  # noqa: E402  (scripts/path.py)

from reframe.paths import REPO  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True); ap.add_argument("--config", required=True)
    a = ap.parse_args()
    spec, cfg = json.loads(Path(a.spec).read_text()), json.loads(Path(a.config).read_text())
    runs = {json.loads(f.read_text())["policy"]: json.loads(f.read_text()) for f in sorted((REPO / "results" / cfg["name"]).glob(f"*__s{cfg['seeds'][0]}.json"))}
    runs = [runs[p] for p in cfg["policies"] if p in runs]
    group = lambda p: ORANGE if p in cfg.get("leave", []) else BLUE  # noqa: E731
    cols = 5 if len(runs) > 5 else len(runs) + 1                    # the last cell holds all steps together
    lines = -(-(len(runs) + 1) // cols)
    H = 0.62 + 1.2 * lines                                          # inches: legend on top, axis label below
    fig, axes = plt.subplots(lines, cols, figsize=(PAGE, H), squeeze=False)
    cells, top = list(axes.flat), 0.0
    for ax, r in zip(cells, runs):
        R = r["rounds"]
        base, sd = R[0]["score"], R[0]["sd"]
        y = np.array([(q["score"] - base) / sd for q in R])
        told = np.array([(q["predicted"] - base) / sd for q in R[:-1]])
        top = max(top, y.max(), told.max())
        ax.axhline(0, color=MUTED, linewidth=0.6)
        ax.errorbar(range(len(R)), y, yerr=[q["se"] / sd for q in R], fmt="o-", color=group(r["policy"]), markersize=3, linewidth=1.2, elinewidth=0.7)
        ax.plot(range(1, len(R)), told, "o", color=INK, markerfacecolor="white", markeredgewidth=0.7, markersize=4.5, zorder=1)
        f = (lambda v: f"{100 * v:.{int(v >= 0.995)}f}%") if R[0]["binary"] else (lambda v: f"{v:,.0f}")
        ax.set_title(f"{spec['names'][r['policy']]}\n{f(R[0]['score'])} to {f(R[-1]['score'])}", loc="left"); ax.set_xticks(range(len(R)))
    for n, ax in enumerate(cells[:len(runs)]):
        ax.set_ylim(-0.1, top + 0.1); ax.set_yticks(np.arange(0, top + 0.1, 0.5))
        ax.tick_params(labelleft=n % cols == 0, labelbottom=n + cols >= len(runs))
        ax.set_ylabel("Gain (s.d.)" if n % cols == 0 else ""); ax.set_xlabel("Round" if n + cols >= len(runs) else "")
    ax, P = cells[-1], points(runs)
    ends = np.array([-0.08, 1.05 * max(max(q["predicted_gain"], q["gain"]) for q in P)])
    ax.plot(ends, ends, color=MUTED, linewidth=0.8); ax.axhline(0, color=MUTED, linewidth=0.6)
    for q in P:
        ax.errorbar(q["predicted_gain"], q["gain"], yerr=q["se"], fmt="o", color=group(q["policy"]), markersize=2.6, elinewidth=0.6, alpha=0.85)
    ax.set_title(f"All {len(P)} steps\nr = {np.corrcoef([q['predicted_gain'] for q in P], [q['gain'] for q in P])[0, 1]:.2f}", loc="left")
    ax.set_xlabel("Predicted gain (s.d.)"); ax.set_ylabel("Measured", labelpad=0); ax.set_yticks([0, 0.5]); ax.set_xticks([0, 0.5])
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.2 / H), w_pad=0.6, h_pad=0.6)
    mark = lambda c, **k: plt.Line2D([], [], color=c, marker="o", markersize=3.5, **k)  # noqa: E731
    L = [("Measured", mark(BLUE))] if not cfg.get("leave") else [("Measured, efficiency was above zero", mark(BLUE)), ("Measured, efficiency was not above zero", mark(ORANGE))]
    L.append(("Predicted before the round", mark(INK, markerfacecolor="white", linestyle="")))
    fig.legend([h for _, h in L], [t for t, _ in L], loc="upper center", ncol=len(L), frameon=False, bbox_to_anchor=(0.5, 1.0), borderaxespad=0.1)
    out = REPO / spec["out"] / "path.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out); fig.savefig(out.with_suffix(".png"), dpi=200) if spec.get("png") else None
    print(out, sum(len(r["rounds"]) - 1 for r in runs), "steps")


if __name__ == "__main__":
    main()
