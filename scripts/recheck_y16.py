#!/usr/bin/env python3
"""Second computation of the registered judgement of Y16, with code that shares nothing with scripts/judge_y14.py.

    python scripts/recheck_y16.py          # compares with results/y16.json and writes results/y16_recheck.json

Everything is computed from the outcome of every single rollout (results/y16_final) and from the recorded iterations (results/y16_ours), with plain Python instead of numpy.  Resampling uses other random numbers, so the ends of the intervals may differ in the
second decimal place; everything else has to agree.
"""
import json
import math
import random
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(folder, policy, method):
    """Outcomes per rollout, averaged over the seeds of a method."""
    files = sorted(f for f in (ROOT / folder).glob(f"{policy}__{method}*.json") if f.stem.split("__")[1] == method)
    runs = [[float(v) for v in json.loads(f.read_text())["outcomes"]] for f in files]
    assert runs and len({len(r) for r in runs}) == 1, (policy, method)
    return [sum(v) / len(v) for v in zip(*runs)], len(runs)


def paired(a, b):
    d = [u - v for u, v in zip(a, b)]
    return st.fmean(d), st.stdev(d) / math.sqrt(len(d))


def pearson(x, y):
    a, b = st.fmean(x), st.fmean(y)
    return sum((u - a) * (v - b) for u, v in zip(x, y)) / math.sqrt(sum((u - a) ** 2 for u in x) * sum((v - b) ** 2 for v in y))


def rank(v):
    s = sorted(v)
    return [s.index(u) + (s.count(u) - 1) / 2 for u in v]


def ends(v, seed=7, n=20000):
    g = random.Random(seed)
    m = sorted(st.fmean(g.choices(v, k=len(v))) for _ in range(n))
    return m[int(0.025 * n)], m[int(0.975 * n)]


def steps(history):
    """Budget, predicted and measured gain of every step, in standard deviations of the first iteration in which not all rollouts ended the same way."""
    unit = [h["sd"] for h in history if h["sd"] > 0][0]
    return [(a["budget"], (a["predicted"] - a["score"]) / unit, (b["score"] - a["score"]) / unit) for a, b in zip(history[:-1], history[1:]) if a["budget"] > 0]


def slope(P):
    return sum(x * y for _, x, y in P) / sum(x * x for _, x, _ in P)


def compute(folder="results/y16_final", runs="results/y16_ours", policies=None):
    policies = policies or json.loads((ROOT / "configs/phase3/y16_ours.json").read_text())["policies"]
    R, all_steps, few = {}, [], []
    for p in policies:
        frozen, ours = read(folder, p, "frozen")[0], read(folder, p, "ours")[0]
        ppo = max((read(folder, p, m)[0] for m in ("usual", "large")), key=st.fmean)
        sd = st.pstdev(frozen)
        gain, beyond = paired(ours, frozen), paired(ours, ppo)
        H = {json.loads(f.read_text())["seed"]: json.loads(f.read_text())["history"] for f in (ROOT / runs).glob(f"{p}__ours__s*.json")}
        for s, h in H.items():
            q = steps(h); all_steps += q
            few += [v for v in q if s in (451, 452) and v[0] <= 30]
        n = min(map(len, H.values()))
        curve = [st.fmean(h[len(h) - n + i]["score"] for h in H.values()) for i in range(n)]
        four = [st.fmean(curve[i:i + 4]) for i in range(n - 3)]
        binary = next(iter(H.values()))[0]["binary"]
        R[p] = dict(gain=gain[0] / sd, gain_se=gain[1] / sd, beyond_ppo=beyond[0] / sd, stable=four[-1] >= max(four) - 0.05 if binary else four[-1] >= 0.95 * max(four), binary=binary, frozen=st.fmean(frozen), ours=st.fmean(ours))
    G, B = [r["gain"] for r in R.values()], [r["beyond_ppo"] for r in R.values()]
    known = []
    for p, r in R.items():
        if r["binary"]:
            F = json.loads((ROOT / f"results/y2_law/{p}.json").read_text())["families"]
            known.append((max(F["action"]["r2"], F["shift"]["r2"]), (r["ours"] - r["frozen"]) / (1 - r["frozen"])))
    up, down = [p for p, r in R.items() if r["gain"] > 2 * r["gain_se"]], [p for p, r in R.items() if r["gain"] < -2 * r["gain_se"]]
    out = dict(gain=st.fmean(G), gain_ci=ends(G), beyond_ppo=st.fmean(B), beyond_ppo_ci=ends(B), improved=len(up), worse=len(down), steps=len(all_steps), correlation=pearson(*[[q[i] for q in all_steps] for i in (1, 2)]), slope=slope(all_steps),
               stable=sum(r["stable"] for r in R.values()), known=pearson(rank([k[0] for k in known]), rank([k[1] for k in known])))
    if few:
        out |= dict(small=len(few), small_correlation=pearson(*[[q[i] for q in few] for i in (1, 2)]), small_slope=slope(few))
    out["passed"] = dict(H23=out["beyond_ppo_ci"][0] > 0, H24=not down and len(up) >= 10, H25=out["correlation"] >= 0.6 and 0.6 <= out["slope"] <= 1.4, H26=out["stable"] >= 12, H27=out["known"] >= 0.503)
    if few:
        out["passed"]["H28"] = out["small_correlation"] >= 0.6 and 0.6 <= out["small_slope"] <= 1.4
    return out


def disagree(a, J):
    """Names of the values that differ from the first computation ``J`` (results/y16.json)."""
    b = dict(gain=J["gain"]["value"], beyond_ppo=J["beyond_ppo"]["value"], improved=len(J["improved"]), worse=len(J["worse"]), steps=J["law"]["n"], correlation=J["law"]["correlation"], slope=J["law"]["slope"], stable=sum(J["stable"].values()), known=J["before_training"]["correlation"])
    if "small" in a:
        b |= dict(small=J["small_steps"]["n"], small_correlation=J["small_steps"]["correlation"], small_slope=J["small_steps"]["slope"])
    bad = [k for k, v in b.items() if abs(a[k] - v) > 1e-9]
    bad += [k for k in ("gain", "beyond_ppo") if max(abs(u - v) for u, v in zip(a[k + "_ci"], J[k]["ci"])) > 0.03]
    return bad + [k for k, v in J["passed"].items() if a["passed"].get(k) != v]


if __name__ == "__main__":
    A = compute()
    bad = disagree(A, json.loads((ROOT / "results/y16.json").read_text()))
    (ROOT / "results/y16_recheck.json").write_text(json.dumps(A | dict(disagreements=bad), indent=1))
    print(json.dumps(A, indent=1), "\nDISAGREE:" if bad else "\nBoth computations agree.", bad or "")
    sys.exit(bool(bad))
