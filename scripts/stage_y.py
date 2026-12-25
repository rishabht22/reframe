"""Analysis of the confirmatory stage (RESEARCH_PLAN.md, section 10).  Applies the registered rules and nothing else.

    python scripts/stage_y.py [--measure configs/phase3/y2_law.json] [--train configs/phase3/y3_training.json] [--out results/stage_y.json]

Runs on whatever is finished; a hypothesis is only judged when all of its runs exist.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from law_table import rows, summary
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]


def load(p):
    return json.loads(p.read_text()) if p.exists() else None


def by_policy(R, f, boots=10000, seed=0):
    """Statistic of all rows with an interval that resamples policies."""
    P = sorted({r["policy"] for r in R})
    g, r = {p: [q for q in R if q["policy"] == p] for p in P}, np.random.default_rng(seed)
    b = [f(sum((g[P[i]] for i in r.integers(len(P), size=len(P))), [])) for _ in range(boots)]
    return dict(value=float(f(R)), ci=[float(q) for q in np.nanpercentile(b, [2.5, 97.5])])


def slope(R):
    p, g = (np.array([r[k] for r in R]) for k in ("predicted_gain", "gain"))
    return float(p @ g / (p @ p))


def h1(M):
    """Start luck is the smaller part: on at least 10 of the 12 success policies the start explains less than half of the variance."""
    s = {p: m["start_share"] for p, m in M.items() if m["binary"]}
    return dict(shares=s, below_half=sum(v < 0.5 for v in s.values()), of=len(s), median=float(np.median(list(s.values()))), passed=sum(v < 0.5 for v in s.values()) >= 10)


def h2(R):
    """The law: at 1 nat, over all policies and families, correlation at least 0.7 and slope between 0.6 and 1.4."""
    out = {}
    for c in sorted({r["dose"] for r in R}):
        q = [r for r in R if r["dose"] == c]
        out[f"dose_{c:g}"] = summary(q) | dict(slope_by_policy=by_policy(q, slope), success_only=summary([r for r in q if r["unit"] < 1]))
    a = out["dose_1"]
    return out | dict(passed=a["correlation"] >= 0.7 and 0.6 <= a["slope"] <= 1.4)


def h3(M, T, cfg):
    """Measured before training, efficiency ranks the policies by what PPO gains: Spearman at least 0.643 (one-sided 5% for 8 policies)."""
    fam = {"full": "shift", "balanced4": "shift_balanced4"}
    P = [s["policy"] for s in cfg["settings"].values()]
    pts = []
    for p in P:
        sd = np.sqrt(M[p]["variance"])
        for m, f in fam.items():
            g = [(t["final"] - t["start"]) / sd for t in T if t["config"]["policy"] == p and t["method"] == m]
            pts.append(dict(policy=p, method=m, r2=M[p]["families"][f]["r2"], gains=g, gain=float(np.mean(g))))
    x = [np.mean([np.sqrt(max(q["r2"], 0)) for q in pts if q["policy"] == p]) for p in P]
    y = [np.mean([q["gain"] for q in pts if q["policy"] == p]) for p in P]
    rho = spearmanr(x, y).statistic
    rivals = {"frozen success": [M[p]["score"] for p in P], "room for improvement": [np.sqrt(1 / M[p]["score"] - 1) for p in P], "start share": [M[p]["start_share"] for p in P]}
    return dict(points=pts, spearman=float(rho), rivals={k: float(spearmanr(v, y).statistic) for k, v in rivals.items()}, passed=bool(rho >= 0.643))


def h4(M, R, dose=3):
    """Choosing the family with the highest measured efficiency, from recordings alone, improves the frozen policy at 3 nats, on average over policies."""
    pick = {p: max((f for f in m["families"] if any(r["policy"] == p and r["family"] == f and r["dose"] == dose for r in R)), key=lambda f: m["families"][f]["r2"]) for p, m in M.items()}
    q = [r for r in R if r["dose"] == dose and r["family"] == pick[r["policy"]]]
    g = np.array([r["gain"] for r in q])
    t = by_policy(q, lambda z: np.mean([r["gain"] for r in z]))
    every = {f: float(np.mean([r["gain"] for r in R if r["dose"] == dose and r["family"] == f])) for f in sorted({r["family"] for r in R})}
    return dict(pick=pick, gains={r["policy"]: r["gain"] for r in q}, mean=t, worst=float(g.min()), always_the_same_family=every, passed=t["ci"][0] > 0)


def h5(M, cfg):
    """The sign of the correlation between noise energy and outcome gives the sign of the effect of half noise, where the latter is clear."""
    out = {}
    for p, m in M.items():
        a, b = (load(ROOT / "results" / cfg["deployment"]["name"] / f"{p}__{k}.json") for k in ("half_noise", "frozen"))
        d = np.array(a["scores"]) - np.array(b["scores"])
        se = d.std(ddof=1) / np.sqrt(len(d))
        out[p] = dict(correlation=m["noise_energy"]["correlation"], effect=float(d.mean()), se=float(se), clear=bool(abs(d.mean()) > 2 * se), agree=bool(-m["noise_energy"]["correlation"] * d.mean() > 0))
    c = [q for q in out.values() if q["clear"]]
    return dict(policies=out, clear=len(c), agree=sum(q["agree"] for q in c))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--measure", default="configs/phase3/y2_law.json")
    ap.add_argument("--train", default="configs/phase3/y3_training.json")
    ap.add_argument("--out", default="results/stage_y.json")
    a = ap.parse_args()
    cfg, tc, out = load(ROOT / a.measure), load(ROOT / a.train), {}
    M = {p: m for p in cfg["policies"] if (m := load(ROOT / "results" / cfg["name"] / f"{p}.json"))}
    if len(M) == len(cfg["policies"]):
        out["H1"] = h1(M)
        R, d = rows(cfg), cfg["deployment"]
        from reframe.luck.families import available
        if len(R) == sum(len(available(p, d["families"])) * len(d["doses"]) for p in M):
            out["H2"], out["H4"] = h2(R), h4(M, R)
            if all((ROOT / "results" / d["name"] / f"{p}__half_noise.json").exists() for p in M):
                out["H5"] = h5(M, cfg)
    T = [load(f) for f in sorted((ROOT / "results" / tc["name"]).glob("*.json"))] if tc else []
    if tc and out.get("H1") and len(T) == len(tc["settings"]) * len(tc["methods"]) * (tc["seeds"][1] - tc["seeds"][0]):
        out["H3"] = h3(M, T, tc)
    (ROOT / a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
