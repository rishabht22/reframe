#!/usr/bin/env python3
"""Gain predicted from recordings against the gain measured when the same controller was run: fitted judges at 1 and 3 nats, controllers trained by PPO at 1 nat.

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
from style import INK, MUTED, PAGE, plt  # noqa: E402

from reframe.paths import REPO  # noqa: E402

KIND = {"action": ("Choosing actions", "#f47230", "s"), "shift": ("Learned shift", "#257de0", "o"), "constant": ("Constant shift", "#00b894", "D")}
TRAINED = {"full": ("PPO, all directions", "#257de0", "^"), "balanced4": ("PPO, balanced four", "#c2347a", "v")}


def trained():
    """[(row, held back)] of the controllers trained by PPO: the registered ones and the rehearsal on opened policies (runs without a price on the noise only)."""
    out = []
    for name, held in (("x16_trained", False), ("y4_trained", True)):
        f = REPO / f"results/{name}.json"
        if f.exists():
            out += [(r | {"method": r["run"].split("__")[1]}, held) for r in json.loads(f.read_text())["points"] if r["run"].split("__")[1] in TRAINED]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True)
    spec = json.loads(Path(ap.parse_args().spec).read_text())
    held, opened = [], []
    for s in spec["measurements"]:
        (opened if s["opened"] else held).extend(rows(json.loads((REPO / s["config"]).read_text())))
    T = trained()
    fig, axes = plt.subplots(1, 3 if T else 2, figsize=(PAGE, 2.15), sharey=True)
    v = [r[k] for r in held + opened + [q for q, _ in T] if r.get("dose", 1) in (1, 3) for k in ("predicted_gain", "gain")]
    lo, hi = min(v) - 0.06, max(v) + 0.08
    for ax, dose in zip(axes, (1, 3, "ppo")):
        ax.plot([lo, hi], [lo, hi], color=MUTED, linewidth=0.8, zorder=1); ax.axhline(0, color=MUTED, linewidth=0.5); ax.axvline(0, color=MUTED, linewidth=0.5)
        if dose == "ppo":
            P = [(r, TRAINED[r["method"]], h) for r, h in T]
        else:
            P = [(r, KIND[r["family"].split("_")[0]], h) for R, h in ((opened, False), (held, True)) for r in R if r["dose"] == dose]
        for solid in (False, True):
            for r, (_, c, m), h in P:
                if h is not solid:
                    continue
                ax.errorbar(r["predicted_gain"], r["gain"], yerr=r["se"], color=c, linewidth=0.6, alpha=0.6, zorder=2)
                ax.plot(r["predicted_gain"], r["gain"], m, color=c if solid else "white", markeredgecolor="white" if solid else c, markeredgewidth=0.5 if solid else 0.8, markersize=4, zorder=3)
        q = [r for r, _, h in P if h] or [r for r, _, _ in P]
        if len(q) > 2:
            z = summary(q)
            ax.text(0.97, 0.05, f"r = {z['correlation']:.2f}\nslope {z['slope']:.2f}", transform=ax.transAxes, va="bottom", ha="right", color=INK, fontsize=6.5)
        ax.set_title({1: "Fitted to recordings, 1 nat", 3: "Fitted to recordings, 3 nats"}.get(dose, "Trained by PPO, 1 nat"), loc="left"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
    axes[0].set_ylabel("Measured gain (s.d.)"); fig.supxlabel("Predicted gain (standard deviations of the score)", fontsize=7, y=-0.04)
    h = [plt.Line2D([], [], color=c, marker=m, linestyle="", markeredgecolor="white") for _, c, m in [*KIND.values(), *(TRAINED.values() if T else ())]]
    fig.legend(h, [n for n, _, _ in [*KIND.values(), *(TRAINED.values() if T else ())]], loc="upper center", ncol=5, frameon=False, handletextpad=0.2, columnspacing=1.4, bbox_to_anchor=(0.5, 1.05))
    out = REPO / spec["out"] / "law.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out); fig.savefig(out.with_suffix(".png"), dpi=200) if spec.get("png") else None
    print(out, len(held), "held-back and", len(opened), "opened cells")


if __name__ == "__main__":
    main()
