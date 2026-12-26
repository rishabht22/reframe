#!/usr/bin/env python3
"""How PPO moves away from the frozen noise, and its cost against updates x limit x decisions.

  python scripts/figures/walk.py --spec configs/phase3/figures.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import numpy as np  # noqa: E402
from style import COLUMN, INK, MUTED, plt  # noqa: E402
from walk import forecast  # noqa: E402

from reframe.paths import REPO  # noqa: E402

LIFT, REST = "#f47230", "#257de0"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True)
    spec = json.loads(Path(ap.parse_args().spec).read_text())
    train = json.loads((REPO / "configs/phase3/y3_training.json").read_text())
    runs = [[f.stem.split("__")[0], f.stem.split("__")[1], int(f.stem.split("__s")[1])] for f in sorted((REPO / "results/y3_training").glob("*.json"))]
    F = forecast(dict(training="configs/phase3/y3_training.json", measurement="y2_law", runs=runs))
    fig, (a, b) = plt.subplots(1, 2, figsize=(COLUMN, 1.75), gridspec_kw=dict(wspace=0.52))
    n = np.array([1, 200])
    a.plot(n, n, color=MUTED, linewidth=0.9); a.plot([1, 25], [1, 625], color=MUTED, linewidth=0.9, linestyle=(0, (3, 2)))
    a.text(230, 1.6, "random walk\n(solid)", fontsize=6, color=INK, ha="right"); a.text(1.1, 180, "straight line\n(dashed)", fontsize=6, color=INK)
    for q in F:
        d = json.loads((REPO / f"results/{train['name']}/{q['setting']}__{q['method']}__s{q['seed']}.json").read_text())
        c = LIFT if q["policy"] == "lift_dppo_e5000" else REST
        k = np.array([u["prior_kl"] for u in d["log"]]) / q["limit"]
        i = np.unique(np.geomspace(1, len(k), 24).round().astype(int))
        a.plot(i, k[i - 1], color=c, linewidth=0.8, alpha=0.9 if c == LIFT else 0.45, zorder=3 if c == LIFT else 2)
        b.plot(q["nats"], d["evals"][-1]["cost"], "s" if c == LIFT else "o", color=c, markeredgecolor="white", markeredgewidth=0.4, markersize=4, zorder=3)
    b.plot([15, 1200], [15, 1200], color=MUTED, linewidth=0.9)
    for ax in (a, b):
        ax.set_xscale("log"); ax.set_yscale("log")
        for k in (ax.xaxis, ax.yaxis):
            k.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}")); k.set_minor_formatter(plt.NullFormatter())
    a.set_ylim(0.5, 700); a.set_xlabel("Update"); a.set_ylabel("KL per decision / limit"); b.set_xlabel("Updates × limit × decisions"); b.set_ylabel("Nats per episode", labelpad=1)
    b.set_xlim(15, 1200); b.set_ylim(15, 1200)
    fig.legend([plt.Line2D([], [], color=LIFT, marker="s", markersize=4, markeredgecolor="white"), plt.Line2D([], [], color=REST, marker="o", markersize=4, markeredgecolor="white")], ["Lift e5000", "Seven other policies"],
               loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.06), fontsize=6.5)
    out = REPO / spec["out"] / "walk.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out); fig.savefig(out.with_suffix(".png"), dpi=200) if spec.get("png") else None
    print(out, len(F), "runs")


if __name__ == "__main__":
    main()
