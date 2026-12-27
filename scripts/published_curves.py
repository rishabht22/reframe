#!/usr/bin/env python3
"""Learning curves that the authors of DSRL published for six pretrained policies that we use as well, read from the vector graphics in the arXiv source of their paper (Wagenmaker et al., arXiv 2506.15799, Figures 3 and 4).

    python scripts/published_curves.py <folder "im" of the unpacked arXiv source>      # needs pymupdf; writes results/published/dsrl.json

Every curve is a line in the PDF.  Its points are turned into data with the grid lines and their labels.  The methods are identified by the colours of the legend.  The error band of the figure is kept as well.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pymupdf  # not needed by anything else, therefore not in the requirements

ROOT = Path(__file__).resolve().parents[1]
FIGURES = {"lift_dppo_e5000": "robomimic_lift", "can_dppo_e5000": "robomimic_can", "square_dsrl_td100_e3000": "robomimic_square", "hopper": "mujoco_hopper", "walker2d": "mujoco_walker", "halfcheetah": "mujoco_halfcheetah"}
SUP = {"×106": 1e6, "×105": 1e5, "×103": 1e3}
key = lambda c: tuple(round(v, 2) for v in c)  # noqa: E731


def axis(lines, labels, across):
    """Data = a * position + b, from the grid lines and the labels next to them."""
    pos = sorted({round(v, 2) for v in lines}, reverse=across)
    val = [float(t) for t, _ in sorted(labels, key=lambda q: q[1], reverse=across)]
    assert len(pos) == len(val) >= 2, (pos, val)
    a, b = np.polyfit(pos, val, 1)
    assert np.abs(np.polyval((a, b), pos) - val).max() < 1e-3 * (max(val) - min(val)), "the grid is not linear"
    return a, b


def read(folder, name, legend):
    page = pymupdf.open(f"{folder}/{name}.pdf")[0]
    words = [(w[4], (w[0] + w[2]) / 2, (w[1] + w[3]) / 2) for w in page.get_text("words")]
    D = page.get_drawings()
    one = [d["items"][0][1:] for d in D if len(d["items"]) == 1 and d["items"][0][0] == "l" and d["color"] and 0.6 < d["color"][0] < 0.8]           # grey grid
    down, across = [p.x for p, q in one if abs(p.x - q.x) < 1e-3], [p.y for p, q in one if abs(p.y - q.y) < 1e-3]
    number = [w for w in words if w[0].replace(".", "").isdigit()]
    left = min(down) - 1
    bottom = max(d["items"][0][1].y for d in D if len(d["items"]) == 1 and d["items"][0][0] == "l")
    ax = axis(down, [(t, x) for t, x, y in number if y > bottom], False)
    ay = axis(across, [(t, y) for t, x, y in number if y < bottom and x < left], True)
    scale = {("x" if y > bottom else "y"): SUP[t] for t, x, y in words if t in SUP}
    out = {}
    for d in D:
        if len(d["items"]) < 8 or key(d["color"]) not in legend:
            continue
        P = np.array([[*d["items"][0][1]]] + [[*i[2]] for i in d["items"] if i[0] == "l"])
        X, Y = np.polyval(ax, P[:, 0]) * scale.get("x", 1), np.polyval(ay, P[:, 1]) * scale.get("y", 1)
        m = out.setdefault(legend[key(d["color"])], {})
        if d.get("fill"):
            m["band"] = [[round(float(x)), round(float(y), 4)] for x, y in zip(X, Y)]
        else:
            m["steps"], m["score"] = [round(float(x)) for x in X], [round(float(y), 4) for y in Y]
    return out


def main(folder):
    page = pymupdf.open(f"{folder}/robomimic_legend.pdf")[0]
    text = [w[4].upper() for w in sorted(page.get_text("words"), key=lambda w: w[1])]
    assert text == ["DSRL", "DPPO", "IDQL", "DQL", "DIPO", "QSM"], text
    # the short horizontal lines of the legend, from top to bottom
    marks = sorted(((d["rect"].y0, key(d["color"])) for d in page.get_drawings() if d["type"] == "s" and d["color"] and d["rect"].height < 1 and 10 < d["rect"].width < 200 and max(d["color"]) - min(d["color"]) > 0.05))
    legend = {}
    for _, c in marks:
        if c not in legend:
            legend[c] = text[len(legend)]
    assert len(legend) == 6, marks
    out = {p: read(folder, f, legend) for p, f in FIGURES.items()}
    (ROOT / "results/published").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/published/dsrl.json").write_text(json.dumps(dict(source="arXiv 2506.15799, Figures 3 and 4, vector graphics of the arXiv source; the same pretrained checkpoints as ours", curves=out)))
    for p, v in out.items():
        for m, c in v.items():
            print(f"{p:26s}{m:6s} {len(c['steps']):3d} points, start {c['score'][0]:.3f}, " + ", ".join(f"{t / 1e6:.1f} M: {np.interp(t, c['steps'], c['score']):.3f}" for t in (1e5, 2e5, 3e5, 5e5, 1e6) if t <= c["steps"][-1]) + f", last {c['score'][-1]:.3f} at {c['steps'][-1] / 1e6:.2f} M")


if __name__ == "__main__":
    main(sys.argv[1])
