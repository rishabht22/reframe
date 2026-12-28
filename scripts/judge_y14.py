#!/usr/bin/env python3
"""Registered judgement of stages Y14 and Y16: our algorithm against PPO on the nine held-out policies, with the same number of simulator steps for training.

    python scripts/judge_y14.py          # version 4: writes results/y14.json
    python scripts/judge_y14.py y16      # version 5 (D-075): writes results/y16.json, from results/y16_final and results/y16_ours; its hypotheses H23 to H27 are H16 to H20 in this order, with the numbers for 14 policies in RULES; H28 in ``small``

Reads results/y14_final (scripts/final.py: every final controller on the same new initial states with the same fresh noise) and results/y14_ours (the runs of the algorithm).
All gains are in standard deviations of the frozen policy's outcome, so that success rates and returns can be averaged.  The unit of the averages is the robot policy: seeds are averaged first, and the 95% intervals resample the policies.

H16  the final score of our algorithm minus that of the better PPO variant (better on average over its seeds, chosen per policy, in favor of PPO), averaged over the policies: interval above zero
H17  no policy ends below the frozen policy by more than two standard errors, and at least seven of nine end above it by more than two
H18  over all steps of all runs (iterations after which the controller changed), predicted and measured gains correlate at 0.6 or more, with a slope (through the origin, as in the rest of the paper) between 0.3 and 1.0
H20  (D-070) known before training: over the seven manipulation policies, the efficiency of the frozen policy (Y2, 3,072 rollouts; the larger one of the critic on actions and the mean shift, because the final controller uses both) and
     the share of the failures that our algorithm removes, (final - frozen) / (1 - frozen), have a rank correlation of at least 0.7
H19  stable: on at least eight of nine policies the mean of the last four iterations is within 5 points of success or 5% of return of the best four in a row (seeds averaged)
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from rounds_judge import interval  # noqa: E402

PPO = ("usual", "large")
NAMES = dict(y14={}, y16=dict(H16="H23", H17="H24", H18="H25", H19="H26", H20="H27"))
RULES = dict(y14=dict(improved=7, slope=(0.3, 1.0), stable=8, known=0.7), y16=dict(improved=10, slope=(0.6, 1.4), stable=12, known=0.503))


def difference(a, b):
    """Mean and standard error of a - b for outcomes on the same initial states and the same fresh noise."""
    d = np.asarray(a, float) - np.asarray(b, float)
    return float(d.mean()), float(d.std(ddof=1) / len(d) ** 0.5)


def compare(final):
    """``final``: {policy: {"frozen": outcomes, "ours": outcomes averaged over seeds, "usual": ..., "large": ...}}"""
    out = {}
    for p, r in final.items():
        sd = float(np.std(r["frozen"]))
        best = max((m for m in PPO if m in r), key=lambda m: np.mean(r[m]))
        gain, against = difference(r["ours"], r["frozen"]), difference(r["ours"], r[best])
        out[p] = dict(frozen=float(np.mean(r["frozen"])), ours=float(np.mean(r["ours"])), ppo=float(np.mean(r[best])), variant=best, sd=sd, gain=gain[0] / sd, gain_se=gain[1] / sd, beyond_ppo=against[0] / sd, beyond_ppo_se=against[1] / sd)
    return out


def steps(runs):
    """Predicted and measured gain of every step, in standard deviations of the frozen policy's outcome."""
    unit = lambda r: next(h["sd"] for h in r["history"] if h["sd"] > 0)  # noqa: E731      # of the first iteration; the next one if all of its rollouts ended the same way (D-076)
    return [dict(policy=r["policy"], seed=r["seed"], step=a["iteration"] + 1, budget=a["budget"], predicted=(a["predicted"] - a["score"]) / unit(r), measured=(b["score"] - a["score"]) / unit(r))
            for r in runs for a, b in zip(r["history"], r["history"][1:]) if a["budget"] > 0]


def fit(P):
    """Correlation and slope through the origin of the predicted and measured gains."""
    x, y = np.array([(q["predicted"], q["measured"]) for q in P]).T
    return dict(n=len(P), correlation=float(np.corrcoef(x, y)[0, 1]), slope=float(x @ y / (x @ x)))


def small(P, seeds=(451, 452), nats=30):
    """H28 (D-077): the steps of at most ``nats`` in the runs with ``seeds``."""
    law = fit([q for q in P if q["seed"] in seeds and q["budget"] <= nats])
    return law | dict(passed=bool(law["correlation"] >= 0.6 and 0.6 <= law["slope"] <= 1.4))


def stable(scores, binary, n=4):
    """Whether the mean of the last n iterations is within 5 points of success or 5% of return of the best n in a row."""
    m = np.convolve(scores, np.ones(n) / n, "valid")
    return bool(m[-1] >= m.max() - 0.05) if binary else bool(m[-1] >= 0.95 * m.max())


def ranks(v):
    """1 for the smallest value; equal values share the average rank."""
    v = np.asarray(v, float)
    return np.array([(v < q).sum() + ((v == q).sum() + 1) / 2 for q in v])


def before_training(C, r2):
    """H20.  ``C``: from ``compare``; ``r2``: {policy: efficiency of the frozen policy} of the policies with a success rate."""
    x, y = zip(*[(r2[p], (C[p]["ours"] - C[p]["frozen"]) / (1 - C[p]["frozen"])) for p in r2])
    return dict(policies={p: dict(r2=a, share=b) for p, a, b in zip(r2, x, y)}, correlation=float(np.corrcoef(ranks(x), ranks(y))[0, 1]))


def judge(final, runs, r2=None, rules=RULES["y14"]):
    C, P = compare(final), steps(runs)
    law, S = fit(P), {}
    for p in C:
        H = [r["history"] for r in runs if r["policy"] == p]
        n = min(len(h) for h in H)                                   # the runs of a policy may differ by an iteration
        S[p] = stable(np.mean([[q["score"] for q in h[-n:]] for h in H], 0), H[0][0]["binary"])
    ppo, gain = interval([c["beyond_ppo"] for c in C.values()]), interval([c["gain"] for c in C.values()])
    up, down = [[p for p, c in C.items() if s * c["gain"] > 2 * c["gain_se"]] for s in (1, -1)]
    passed = dict(H16=bool(ppo["ci"][0] > 0), H17=bool(not down and len(up) >= rules["improved"]), H18=bool(law["correlation"] >= 0.6 and rules["slope"][0] <= law["slope"] <= rules["slope"][1]), H19=bool(sum(S.values()) >= rules["stable"]))
    known = before_training(C, r2) if r2 else None
    if known:
        passed["H20"] = bool(known["correlation"] >= rules["known"])
    return dict(passed=passed, before_training=known, beyond_ppo=ppo, gain=gain, improved=up, worse=down, law=law, stable=S, by_policy=C, steps=P)


def outcomes(r):
    return np.array([float(v) for v in r["outcomes"]])


def main(stage="y14"):
    folder, final, runs = ROOT / f"results/{stage}_final", {}, [json.loads(f.read_text()) for f in sorted((ROOT / f"results/{stage}_ours").glob("*.json"))]
    for p in json.loads((ROOT / f"configs/phase3/{stage}_ours.json").read_text())["policies"]:
        final[p] = {}
        for m in ("frozen", "ours", *PPO):
            files = sorted(folder.glob(f"{p}__{m}.json")) + sorted(folder.glob(f"{p}__{m}__s*.json"))
            if files:
                final[p][m] = np.mean([outcomes(json.loads(f.read_text())) for f in files], 0)
    law = {p: json.loads((ROOT / f"results/y2_law/{p}.json").read_text()) for p in final}
    out = judge(final, runs, {p: max(d["families"][f]["r2"] for f in ("action", "shift")) for p, d in law.items() if d["binary"]}, RULES[stage])
    out["passed"] = {NAMES[stage].get(k, k): v for k, v in out["passed"].items()}
    if stage == "y16":
        out["small_steps"] = small(out["steps"])
        out["passed"]["H28"] = out["small_steps"]["passed"]
    (ROOT / f"results/{stage}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "steps"}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:2])
