"""Compare where the gripper closes on the object with and without steering. Needs trace.npz (scripts/trace_episodes.py) of the runs.

    python scripts/analyze_grasps.py --methods frozen everywhere reach grasp

Writes results/grasps.json: for every task, method and replicate the closing point of each traced episode in the object's frame [m], whether the
object was lifted, and success. ``target`` is the mean closing point of the successful source episodes of the same replicate.
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from reframe.steer.analysis import CAN, SQUARE
from reframe.steer.grasps import closings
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
    a = ap.parse_args()
    out = {}
    for name, ckpt in dict(can=CAN, square=SQUARE).items():
        out[name] = {}
        for r in range(1, 6):
            P, L, S = closings(source(ckpt, r))
            ok = np.isfinite(P[:, 0])
            t = P[ok & S].mean(0)
            d = np.linalg.norm(P[ok] - t, axis=1)
            q = np.quantile(d, np.linspace(0, 1, 6))
            out[name][str(r)] = dict(target=t.round(4).tolist(), source=dict(
                distance_bins=q.round(4).tolist(), success=[round(float(S[ok][(d >= x) & (d <= y)].mean()), 4) for x, y in zip(q[:-1], q[1:])],
                lifted=[round(float(L[ok][(d >= x) & (d <= y)].mean()), 4) for x, y in zip(q[:-1], q[1:])]), methods={})
            for m in a.methods:
                f = runs_root() / "main" / ckpt / "success" / m / f"r{r}" / "trace.npz"
                if f.exists():
                    P, L, S = closings(traced(f))
                    out[name][str(r)]["methods"][m] = dict(point=[None if np.isnan(p[0]) else p.round(4).tolist() for p in P], lifted=L.astype(int).tolist(), success=S.astype(int).tolist())
    p = Path(__file__).resolve().parents[1] / "results" / "grasps.json"
    p.write_text(json.dumps(out, separators=(",", ":")) + "\n")
    print(p, f"{p.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
