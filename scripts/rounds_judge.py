#!/usr/bin/env python3
"""Registered judgement of steering in rounds on held-back policies.

    python scripts/rounds_judge.py configs/phase3/<name>.json

"steer": policies on which the efficiency of the learned shift was above zero in the recordings of the frozen policy, "leave": policies on which it was not.  Gains are in standard deviations of
the frozen score.  A policy's gain "at the stop" is the one after the last round before the efficiency interval first includes zero: what a user gets who stops when the judge no longer predicts.
Writes results/<name>.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]


def stop(rounds):
    """Number of rounds a user takes who goes on only while the interval of the efficiency lies above zero."""
    for q in rounds:
        if q.get("ci") is None or q["ci"][0] <= 0:
            return q["round"]
    return rounds[-1]["round"]


def gains(run):
    R = run["rounds"]
    g = lambda q: (R[q]["score"] - R[0]["score"]) / R[0]["sd"]  # noqa: E731
    return dict(first=g(1), all=g(len(R) - 1), stop=stop(R), at_stop=g(stop(R)), frozen=R[0]["score"], end=R[-1]["score"], end_at_stop=R[stop(R)]["score"], nats=R[-1]["nats"], steps=int(sum(q["steps"] for q in R[:-1])))


def interval(v, draws=10000):
    v = np.array(v, float)
    i = np.random.default_rng(0).integers(len(v), size=(draws, len(v)))
    return dict(value=float(v.mean()), ci=[float(q) for q in np.percentile(v[i].mean(1), [2.5, 97.5])])


def judge(runs, steer, leave):
    from law_table import summary
    from path import points
    P, G = points(runs), {r["policy"]: gains(r) for r in runs}
    law, all_, more = summary(P), interval([G[p]["all"] for p in steer]), interval([G[p]["all"] - G[p]["first"] for p in steer])
    out = dict(law=law, later_steps=summary([p for p in P if p["step"] > 1]), steer=all_, beyond_first=more, at_stop=interval([G[p]["at_stop"] for p in G]), leave=interval([G[p]["all"] for p in leave]) if leave else None, by_policy=G, points=P)
    out["passed"] = dict(law=bool(law["correlation"] >= 0.7 and 0.6 <= law["slope"] <= 1.4), gain=bool(all_["ci"][0] > 0 and more["ci"][0] > 0))
    return out


def main(path):
    cfg = json.loads(Path(path).read_text())
    runs = [json.loads((ROOT / f"results/{cfg['name']}/{p}__s{s}.json").read_text()) for s in cfg["seeds"] for p in cfg["policies"]]
    out = judge(runs, cfg["steer"], cfg["leave"])
    (ROOT / f"results/{cfg['name']}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "points"}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
