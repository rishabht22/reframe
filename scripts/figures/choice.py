#!/usr/bin/env python3
"""Gain over the frozen policy of the judge with the highest measured efficiency (3 nats) and of half the noise, for every policy, ordered by that efficiency.

  python scripts/figures/choice.py --spec configs/phase3/figures.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import numpy as np  # noqa: E402
from style import COLUMN, INK, MUTED, plt  # noqa: E402

from reframe.paths import REPO  # noqa: E402

DOSE = 3


def gain(x, z, sd):
    """Mean paired gain in standard deviations of the frozen score, with its standard error; the episodes have the same starts."""
    d = np.array(x["scores"], float) - np.array(z["scores"], float)
    return d.mean() / sd, d.std(ddof=1) / len(d) ** 0.5 / sd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True)
    spec, R = json.loads(Path(ap.parse_args().spec).read_text()), []
    read = lambda p: json.loads((REPO / p).read_text()) if (REPO / p).exists() else None  # noqa: E731
    for s in spec["measurements"]:
        cfg = read(s["config"])
        dep, folder = cfg["deployment"], f"results/{cfg['deployment']['name']}"
        for p in cfg["policies"]:
            m = read(f"results/{cfg['name']}/{p}.json")
            if not m:
                continue
            b = max((f for f in m["families"] if f in dep["families"]), key=lambda f: m["families"][f]["r2"])
            z, c, h = read(f"{folder}/{p}__frozen.json"), read(f"{folder}/{p}__{b}__c{DOSE}.json"), read(f"{folder}/{p}__half_noise.json")
            if z and c and h:
                sd = m["variance"] ** 0.5
                R.append((spec["names"][p] + ("*" if s["opened"] else ""), gain(c, z, sd), gain(h, z, sd), m["families"][b]["r2"]))
    R.sort(key=lambda q: q[3])
    y = np.arange(len(R))
    fig, ax = plt.subplots(figsize=(COLUMN, 0.55 + 0.135 * len(R)))
    ax.axvline(0, color=MUTED, linewidth=0.8)
    for i, (_, c, h, e) in enumerate(R):
        ax.plot([c[0], h[0]], [i, i], color="#d0d0d0", linewidth=0.8, zorder=1)
        ax.text(1.02, i, f"{100 * max(e, 0):.1f}", transform=ax.get_yaxis_transform(), va="center", color=INK, fontsize=6.5)
    ax.text(1.0, len(R) - 0.45, "$R^2$ (%)", transform=ax.get_yaxis_transform(), va="bottom", color=INK, fontsize=6.5)
    for j, face in ((1, INK), (2, "white")):
        v = np.array([q[j] for q in R])
        ax.errorbar(v[:, 0], y, xerr=v[:, 1], fmt="o", color=INK if j == 1 else MUTED, markerfacecolor=face, markeredgewidth=0.8, markersize=4, elinewidth=0.7, zorder=3)
    ax.set_yticks(y); ax.set_yticklabels([q[0] for q in R], color=INK); ax.tick_params(axis="y", length=0); ax.grid(axis="y", visible=False)
    ax.set_ylim(-0.7, len(R) - 0.3); ax.set_xlabel("Gain over the frozen policy (standard deviations of its score)")
    fig.legend([plt.Line2D([], [], color=INK, marker="o", linestyle="", markersize=4), plt.Line2D([], [], color=MUTED, marker="o", markerfacecolor="white", linestyle="", markersize=4)],
               ["Judge with the highest efficiency", "Half noise"], loc="upper center", ncol=2, frameon=False, handletextpad=0.1, bbox_to_anchor=(0.46, 0.975))
    out = REPO / spec["out"] / "choice.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out); fig.savefig(out.with_suffix(".png"), dpi=200) if spec.get("png") else None
    print(out, len(R), "policies")


if __name__ == "__main__":
    main()
