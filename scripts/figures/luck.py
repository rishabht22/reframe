#!/usr/bin/env python3
"""Where the luck of a frozen policy lies: start, noise that a judge predicts, rest of the noise.  One bar per policy.

  python scripts/figures/luck.py --spec configs/phase3/figures.json

Every part is a share of the variance of the outcome: the start share and the highest cross-fitted efficiency among the controller families, from results/<measurement>/.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from style import COLUMN, INK, MUTED, plt  # noqa: E402

from reframe.paths import REPO  # noqa: E402

START, FOUND, REST = "#257de0", "#f47230", "#e3e3e3"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True)
    spec = json.loads(Path(ap.parse_args().spec).read_text())
    M = []
    for src in spec["measurements"]:
        cfg = json.loads((REPO / src["config"]).read_text())
        for p in cfg["policies"]:
            f = REPO / "results" / cfg["name"] / f"{p}.json"
            if f.exists():
                M.append((p, src["opened"], json.loads(f.read_text())))
    order = list(spec["names"])
    M.sort(key=lambda q: order.index(q[0]))
    fig, ax = plt.subplots(figsize=(COLUMN, 0.125 * len(M) + 0.7))
    for i, (p, opened, m) in enumerate(M):
        s, b = max(m["start_share"], 0), max(max(v["r2"] for v in m["families"].values()), 0)
        ax.barh(i, s, 0.62, color=START); ax.barh(i, b, 0.62, left=s + 0.004, color=FOUND)
        ax.barh(i, max(1 - s - b - 0.008, 0), 0.62, left=s + b + 0.008, color=REST)
        ax.text(1.02, i, f"{b:.3f}", va="center", color=INK, fontsize=6.5)
        ax.text(1.25, i, f"{m['score']:.2f}" if m["binary"] else f"{m['score']:,.0f}", va="center", ha="center", color=INK, fontsize=6.5)
    ax.text(1.02, -1.0, "$R^2$", fontsize=6.5, color=MUTED); ax.text(1.25, -1.0, "score", fontsize=6.5, color=MUTED, ha="center")
    ax.set_yticks(range(len(M)), [spec["names"][p] + ("*" if o else "") for p, o, _ in M]); ax.set_ylim(len(M) - 0.5, -0.6)
    ax.set_xlim(0, 1); ax.set_xticks([0, .25, .5, .75, 1]); ax.set_xlabel("Share of the outcome variance")
    ax.tick_params(axis="y", length=0, labelcolor=INK); ax.grid(axis="y", visible=False); ax.spines["left"].set_visible(False)
    h = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (START, FOUND, REST)]
    fig.legend(h, ["initial state", "noise, explained by critic", "noise, unexplained"], loc="upper center", ncol=3, frameon=False, handlelength=1, columnspacing=1.2, bbox_to_anchor=(0.5, 1.0 + 0.02 / fig.get_figheight()), fontsize=6.5)
    out = REPO / spec["out"] / "variance.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out); fig.savefig(out.with_suffix(".png"), dpi=200) if spec.get("png") else None
    print(out, len(M), "policies")


if __name__ == "__main__":
    main()
