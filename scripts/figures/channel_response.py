#!/usr/bin/env python3
"""Figure: what the ranked noise directions control (experiment C1).  Reads results/c1_*/result.json only.

  python scripts/figures/channel_response.py        # writes paper/phase_two/figures/channel_response.pdf
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import COLOR, COLUMN, MARK, NAME, plt  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
RUNS = (("c1_can", "Can (5000)"), ("c1_can_e8000", "Can (8000)"), ("c1_square", "Square"))
ROWS = (("arm", "Arm response\nkept"), ("gripper", "Gripper response\nkept"))


def main(out=REPO / "paper/phase_two/figures/channel_response.pdf"):
    fig, ax = plt.subplots(2, 3, figsize=(COLUMN, 2.35), sharex=True, sharey=True)
    for j, (run, title) in enumerate(RUNS):
        table = json.loads((REPO / "results" / run / "result.json").read_text())["table"]
        for i, (channel, label) in enumerate(ROWS):
            a = ax[i, j]
            for kind in ("raw", "balanced"):
                k = sorted(table[kind], key=int)
                c = [table[kind][x][channel] for x in k]
                a.fill_between(range(len(k)), [v["min"] for v in c], [v["max"] for v in c], color=COLOR[kind], alpha=0.12, lw=0)
                a.plot(range(len(k)), [v["mean"] for v in c], color=COLOR[kind], marker=MARK[kind], mec="white", mew=0.7, label=NAME[kind])
            a.set_xticks(range(len(k)), k)
            a.set_ylim(0, 1); a.set_yticks([0, 0.5, 1]); a.margins(x=0.08)
            if i == 0:
                a.set_title(title)
            if j == 0:
                a.set_ylabel(label)
    fig.supxlabel("Number of steered directions k", fontsize=7, y=0.015)
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.52, 1.045), handlelength=1.8, columnspacing=1.5)
    fig.subplots_adjust(left=0.15, right=0.99, top=0.86, bottom=0.165, wspace=0.12, hspace=0.18)
    fig.savefig(out)
    return fig


if __name__ == "__main__":
    f = main()
    if len(sys.argv) > 1:
        f.savefig(sys.argv[1], dpi=250)
