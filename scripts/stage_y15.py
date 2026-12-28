#!/usr/bin/env python3
"""Stage Y15: the final algorithm and PPO on the released policies that see through a camera (D-071).

    python scripts/stage_y15.py lengths  # results/y15_lengths.json: decisions per episode of the frozen policies, 64 rollouts each; the KL limit of the PPO variant "large" needs them
    python scripts/stage_y15.py ours     # configs/phase3/y15_ours.json: exactly the settings of configs/phase3/y16_ours.json (version 5, D-075; run with scripts/steer.py)
    python scripts/stage_y15.py ppo      # configs/phase3/y15_ppo.json: both variants of Y14
    python scripts/stage_y15.py final    # configs/phase3/y15_final.json: all final controllers on the same 1,024 new initial states (scripts/final.py)
    python scripts/stage_y15.py judge    # results/y15.json

H21  our final score minus the frozen one, in standard deviations of the frozen outcome and averaged over the three policies, is larger than two standard errors, and so is the gain of at least two of the three
H22  over all steps, predicted and measured gains correlate at 0.6 or more with a slope between 0.3 and 1.0 (the rule of H18)
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from judge_y14 import PPO, compare, outcomes, steps  # noqa: E402
from long_ppo import setting  # noqa: E402

POLICIES, SEEDS, LENGTH_SEED = ("lift_img", "can_img", "square_img"), (440, 441, 442), 357
A = "artifacts/phase3/"
read = lambda f: json.loads((ROOT / f).read_text())  # noqa: E731


def lengths():
    from reframe.fastsim import rollout as ro
    out = {}
    for p in POLICIES:
        gen, sim = ro.make(p, 8)
        rows = ro.run_episodes(gen, sim, LENGTH_SEED, range(64), lambda obs, eps, first: eps, record=True)
        out[p] = dict(rollouts=len(rows), decisions=float(np.mean([len(r["obs"]) for r in rows])), execute=gen.spec.execute, score=float(np.mean([r["score"] for r in rows])))
        print(p, out[p], flush=True)
    (ROOT / "results/y15_lengths.json").write_text(json.dumps(out, indent=1))


def ours():
    return read("configs/phase3/y16_ours.json") | dict(name="y15_ours", seeds=list(SEEDS), policies=list(POLICIES), reference=dict(seed=45000, rollouts=1024))


def ppo():
    S, L = {}, read("results/y15_lengths.json")
    for p in POLICIES:
        for k, v in setting(p, [dict(steps=1_000_000), dict(steps=0)], L[p]["decisions"], L[p]["execute"]).items():
            v["train"]["eval_every"] = 100_000
            S[k] = v
    return read("configs/phase3/y14_ppo.json") | dict(name="y15_ppo", seeds=[SEEDS[0], SEEDS[-1] + 1], settings=S)


def final():
    M = dict(frozen=dict(kind="frozen"), ours=dict(kind="steering", file=A + "y15_ours/{policy}__ours__s{seed}", within=1_000_000, seeds=list(SEEDS)),
             ours_end=dict(kind="steering", file=A + "y15_ours/{policy}__ours__s{seed}/controller_final.pt", seeds=list(SEEDS)))
    M |= {k: dict(kind="ppo", file=A + "y15_ppo/{policy}__" + k + "__full__s{seed}.pt", seeds=list(SEEDS)) for k in PPO}
    return dict(name="y15_final", stage="confirmatory", reference=dict(seed=45000, rollouts=1024), policies=list(POLICIES), methods=M | {f"noise{v}": dict(kind="scaled", scale=v) for v in (0.7, 0.5)})


def verdict(final, runs):
    C, P = compare(final), steps(runs)
    g, e = (np.array([c[k] for c in C.values()]) for k in ("gain", "gain_se"))
    x, y = np.array([(q["predicted"], q["measured"]) for q in P]).T
    law = dict(n=len(P), correlation=float(np.corrcoef(x, y)[0, 1]), slope=float(x @ y / (x @ x)))
    gain = dict(value=float(g.mean()), se=float((e ** 2).sum() ** 0.5 / len(e)))
    return dict(passed=dict(H21=bool(gain["value"] > 2 * gain["se"] and (g > 2 * e).sum() >= 2), H22=bool(law["correlation"] >= 0.6 and 0.3 <= law["slope"] <= 1.0)), gain=gain, law=law, by_policy=C, steps=P)


def judge():
    F = {}
    for p in POLICIES:
        F[p] = {}
        for m in ("frozen", "ours", *PPO):
            files = sorted((ROOT / "results/y15_final").glob(f"{p}__{m}.json")) + sorted((ROOT / "results/y15_final").glob(f"{p}__{m}__s*.json"))
            if files:
                F[p][m] = np.mean([outcomes(json.loads(f.read_text())) for f in files], 0)
    out = verdict(F, [json.loads(f.read_text()) for f in sorted((ROOT / "results/y15_ours").glob("*.json"))])
    (ROOT / "results/y15.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "steps"}, indent=1))


if __name__ == "__main__":
    part = sys.argv[1]
    if part in ("lengths", "judge"):
        dict(lengths=lengths, judge=judge)[part]()
    else:
        c = dict(ours=ours, ppo=ppo, final=final)[part]()
        (ROOT / f"configs/phase3/{c['name']}.json").write_text(json.dumps(c, indent=1) + "\n")
