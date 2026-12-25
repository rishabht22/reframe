#!/usr/bin/env python3
"""Gain predicted from recordings against the gain measured when the same controller was run, at 1 and 3 nats.

  python scripts/figures/law.py --spec configs/phase3/figures.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from law_table import rows, summary  # noqa: E402
from style import COLUMN, INK, MUTED, plt  # noqa: E402

from reframe.paths import REPO  # noqa: E402

KIND = {"action": ("Choosing actions", "#f47230", "s"), "shift": ("Learned shift", "#257de0", "o"), "constant": ("Constant shift", "#00b894", "D")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True)
    spec = json.loads(Path(ap.parse_args().spec).read_text())
    held, opened = [], []
    for s in spec["measurements"]:
        (opened if s["opened"] else held).extend(rows(json.loads((REPO / s["config"]).read_text())))
    fig, axes = plt.subplots(1, 2, figsize=(COLUMN, 1.95), sharey=True)
    v = [r[k] for r in held + opened if r["dose"] in (1, 3) for k in ("predicted_gain", "gain")]
    lo, hi = min(v) - 0.06, max(v) + 0.08
    for ax, dose in zip(axes, (1, 3)):
        ax.plot([lo, hi], [lo, hi], color=MUTED, linewidth=0.8, zorder=1); ax.axhline(0, color=MUTED, linewidth=0.5); ax.axvline(0, color=MUTED, linewidth=0.5)
        for R, solid in ((opened, False), (held, True)):
            for r in (q for q in R if q["dose"] == dose):
                _, c, m = KIND[r["family"].split("_")[0]]
                ax.errorbar(r["predicted_gain"], r["gain"], yerr=r["se"], color=c, linewidth=0.6, alpha=0.6, zorder=2)
                ax.plot(r["predicted_gain"], r["gain"], m, color=c if solid else "white", markeredgecolor="white" if solid else c, markeredgewidth=0.5 if solid else 0.8, markersize=4, zorder=3)
        q = [r for r in (held or opened) if r["dose"] == dose]
        if len(q) > 2:
            z = summary(q)
            ax.text(0.04, 0.97, f"r = {z['correlation']:.2f}\nslope {z['slope']:.2f}", transform=ax.transAxes, va="top", color=INK, fontsize=6.5)
        ax.set_title("1 nat" if dose == 1 else f"{dose} nats", loc="left"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
    axes[0].set_ylabel("Measured gain (s.d.)"); fig.supxlabel("Predicted gain (standard deviations of the score)", fontsize=7, y=0.02)
    h = [plt.Line2D([], [], color=c, marker=m, linestyle="", markeredgecolor="white") for _, c, m in KIND.values()]
    fig.legend(h, [n for n, _, _ in KIND.values()], loc="upper center", ncol=3, frameon=False, handletextpad=0.2, columnspacing=1.0, bbox_to_anchor=(0.5, 1.06), fontsize=6.5)
    out = REPO / spec["out"] / "law.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out); fig.savefig(out.with_suffix(".png"), dpi=200) if spec.get("png") else None
    print(out, len(held), "held-back and", len(opened), "opened cells")


if __name__ == "__main__":
    main()
