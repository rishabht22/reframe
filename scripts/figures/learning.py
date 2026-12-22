#!/usr/bin/env python3
"""Learning curves, from the committed per-run files in results/<experiment>/.

  python scripts/figures/learning.py --spec configs/redesign/figure_<name>.json

The spec lists panels: {"title", "config" (experiment config), "metric" ("success" or "objective"), "methods" {curve name: method key}}.
Left to right one panel per setting.  Lines are means over training seeds, bands one standard error over seeds.  Runs are evaluated at
slightly different step counts, so every run is first interpolated to the planned evaluation steps.  Missing runs are an error.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from style import COLOR, GRID, MARK, MUTED, NAME, PAGE, plt  # noqa: E402

from reframe.paths import REPO  # noqa: E402

STYLE = {m: dict(color=COLOR[m], marker=MARK[m]) for m in COLOR} | {"random": dict(color=MUTED, marker="", linestyle=(0, (3, 2)))}
LABEL = NAME | {"random": "Random directions"}


def curves(panel):
    """{method: (steps in thousands, [seeds, points] in percent)}"""
    cfg = json.loads((REPO / panel["config"]).read_text())
    grid = np.arange(0, cfg["train"]["budget_steps"] + 1, cfg["train"]["eval_every"])
    out = {}
    for name, method in panel["methods"].items():
        rows = []
        for s in cfg["methods"][method].get("seeds", cfg["seeds"]):
            ev = json.loads((REPO / "results" / cfg["name"] / f"{method}_s{s}.json").read_text())["summary"]["evals"]
            rows.append(np.interp(grid, [e["steps"] for e in ev], [100 * e[panel["metric"]] for e in ev]))
        out[name] = (grid / 1000, np.array(rows))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True)
    spec = json.loads(Path(ap.parse_args().spec).read_text())
    n = len(spec["panels"])
    fig, axes = plt.subplots(1, n, figsize=(min(PAGE, 2.4 * n), 1.75), squeeze=False)
    for ax, panel in zip(axes[0], spec["panels"]):
        for name, (x, y) in curves(panel).items():
            m, se = y.mean(0), y.std(0, ddof=1) / np.sqrt(len(y))
            ax.fill_between(x, m - se, m + se, color=STYLE[name]["color"], alpha=0.15, linewidth=0)
            ax.plot(x, m, label=LABEL[name], markeredgecolor="white", markeredgewidth=0.6, clip_on=False, zorder=3, **STYLE[name])
        ax.set_title(panel["title"], loc="left"); ax.set_xlabel("Robot steps (thousands)"); ax.set_xlim(0, x[-1])
        ax.grid(axis="x", visible=False); ax.grid(axis="y", color=GRID)
    axes[0][0].set_ylabel(spec["ylabel"])
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=len(lab), frameon=False, bbox_to_anchor=(0.5, 1.0), handlelength=1.8)
    fig.tight_layout(rect=(0, 0, 1, 0.91), w_pad=1.2)
    fig.savefig(REPO / spec["out"])
    fig.savefig(REPO / "artifacts/figures" / (Path(spec["out"]).stem + ".png"), dpi=200)


if __name__ == "__main__":
    main()
