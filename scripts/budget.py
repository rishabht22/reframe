#!/usr/bin/env python3
"""H8 (D-059): PPO with a KL limit per episode against the same PPO with the usual limit per decision.

    python scripts/budget.py configs/phase3/y6_budget.json configs/phase3/y3_training.json

Runs are paired by policy, directions and seed; the pairs share their training starts and their evaluation episodes.  The interval resamples the pairs.  Writes results/<name>.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def compare(new, old, draws=10000):
    """``new`` and ``old``: {(setting, method, seed): result of a run}."""
    P = [dict(setting=k[0], method=k[1], seed=k[2], frozen=new[k]["start"], usual=old[k]["final"], limited=new[k]["final"], nats_usual=old[k]["evals"][-1]["cost"], nats_limited=new[k]["evals"][-1]["cost"]) for k in sorted(new)]
    i = np.random.default_rng(0).integers(len(P), size=(draws, len(P)))

    def mean(v):
        v = np.array(v)
        return dict(value=float(v.mean()), ci=[float(q) for q in np.percentile(v[i].mean(1), [2.5, 97.5])])
    d, f, u = (mean([p[a] - p[b] for p in P]) for a, b in (("limited", "usual"), ("limited", "frozen"), ("usual", "frozen")))
    return dict(pairs=len(P), limited_minus_usual=d, limited_minus_frozen=f, usual_minus_frozen=u, median_nats_limited=float(np.median([p["nats_limited"] for p in P])),
                median_nats_usual=float(np.median([p["nats_usual"] for p in P])), passed=bool(d["ci"][0] > 0),
                by_policy={s: {k: float(np.mean([p[k] for p in P if p["setting"] == s])) for k in ("frozen", "usual", "limited", "nats_usual", "nats_limited")} for s in sorted({p["setting"] for p in P})}, points=P)


def main(new, old):
    a, b = (json.loads(Path(q).read_text()) for q in (new, old))
    read = lambda c, k: json.loads((ROOT / f"results/{c['name']}/{k[0]}__{k[1]}__s{k[2]}.json").read_text())  # noqa: E731
    K = [(s, m, seed) for s in a["settings"] for m in a["methods"] for seed in range(*a["seeds"])]
    r = compare({k: read(a, k) for k in K}, {k: read(b, k) for k in K})
    (ROOT / f"results/{a['name']}.json").write_text(json.dumps(r, indent=1))
    print(json.dumps({k: v for k, v in r.items() if k != "points"}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
