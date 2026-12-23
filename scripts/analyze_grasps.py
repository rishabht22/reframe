"""Compare where the gripper closes on the object with and without steering. Needs trace.npz (scripts/trace_episodes.py) of the runs.

    python scripts/analyze_grasps.py --methods frozen everywhere reach grasp

Writes results/grasps.json: for every task, method and replicate the closing point of each traced episode in the object's frame [m], whether the
object was lifted, and success. The object's x axis points along the handle of the nut. ``source`` relates the closing point to success in the
source episodes of the frozen policy. results/paths.json holds the gripper paths of the first 60 episodes of replicate 1, for a figure.
"""
import argparse
import itertools
import json
import pickle
from pathlib import Path

import numpy as np

from reframe.steer.analysis import CAN, SQUARE
from reframe.steer.grasps import approach, closings
from reframe.steer.phases import RULES
from reframe.steer.seeds import runs_root


def traced(path):
    d = np.load(path)
    for j in range(len(d["success"])):
        m = d["episode"] == j
        yield d["obs"][m], d["phase"][m], d["success"][j]


def source(ckpt, r):
    rule = RULES[ckpt.split("_")[0]]
    with open(runs_root() / "base" / f"{ckpt}_source_r{10 + r}_1200.pkl", "rb") as f:
        for e in pickle.load(f):
            o = e["obs"][np.r_[e["start"], len(e["obs"]) - 1]]
            yield o, rule(o), e["success"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--mixed", nargs="*", default=[], help="actors of scripts/eval_mixed.py, without paths")
    a = ap.parse_args()
    out = {}
    for name, ckpt in dict(can=CAN, square=SQUARE).items():
        out[name] = {}
        for r in range(1, 6):
            if not (runs_root() / "base" / f"{ckpt}_source_r{10 + r}_1200.pkl").exists():
                continue
            P, L, S = closings(source(ckpt, r))
            ok = np.isfinite(P[:, 0])
            value = dict(along=P[ok, 0], across=P[ok, 1], height=P[ok, 2], horizontal=np.hypot(P[ok, 0], P[ok, 1]))
            fifth = {}
            for c, v in value.items():                     # success of the source episodes in five equal groups along every coordinate
                q = np.quantile(v, np.linspace(0, 1, 6))
                g = np.clip(np.searchsorted(q, v, side="right") - 1, 0, 4)
                fifth[c] = dict(edges=q.round(4).tolist(), centre=[round(float(np.median(v[g == i])), 4) for i in range(5)],
                                success=[round(float(S[ok][g == i].mean()), 4) for i in range(5)], lifted=[round(float(L[ok][g == i].mean()), 4) for i in range(5)])
            out[name][str(r)] = dict(source=fifth, never_closed=round(float(1 - ok.mean()), 4), methods={})
            for m in (*a.methods, *a.mixed):
                f = runs_root() / ("mixed" if m in a.mixed else "main") / ckpt / "success" / m / f"r{r}" / "trace.npz"
                if f.exists():
                    P, L, S = closings(traced(f))
                    out[name][str(r)]["methods"][m] = dict(point=[None if np.isnan(p[0]) else p.round(4).tolist() for p in P], lifted=L.astype(int).tolist(), success=S.astype(int).tolist())
    paths = {}
    for name, (ckpt, axes) in dict(can=(CAN, (0, 2)), square=(SQUARE, (0, 1))).items():                    # side view of the can, top view of the nut
        for m in a.methods:
            f = runs_root() / "main" / ckpt / "success" / m / "r1" / "trace.npz"
            if f.exists():
                paths.setdefault(name, {})[m] = [dict(path=(1000 * q[:, axes]).round().astype(int).tolist(), closed=c, success=bool(s))
                                                 for q, c, s in ((*approach(o, ph), s) for o, ph, s in itertools.islice(traced(f), 60))]
    for n, d in (("grasps", out), ("paths", paths)):
        p = Path(__file__).resolve().parents[1] / "results" / f"{n}.json"
        p.write_text(json.dumps(d, separators=(",", ":")) + "\n")
        print(p, f"{p.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
