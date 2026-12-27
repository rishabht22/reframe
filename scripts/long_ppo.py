#!/usr/bin/env python3
"""H11 (D-060): PPO with as many simulator steps as steering in rounds.

    python scripts/long_ppo.py config configs/phase3/y7_rounds.json     # after the rounds: writes configs/phase3/y9_long_ppo.json, to be committed before training
    python scripts/train_matrix.py configs/phase3/y9_long_ppo.json --workers 4
    python scripts/long_ppo.py judge configs/phase3/y7_rounds.json      # writes results/y9_long_ppo.json
    python scripts/long_ppo.py judge configs/phase3/y10_repeat.json configs/phase3/y11_long_ppo_repeat.json      # the same for the second seed (D-061)
    python scripts/long_ppo.py more     # H13 (D-065): writes configs/phase3/y12_ppo_more.json for the three policies of the first group that H11 leaves out
    python scripts/long_ppo.py judge_more     # differences in standard deviations of the frozen score, results/y12_ppo_more.json
    python scripts/long_ppo.py both     # the rule on the averages of both seeds, results/y11_both_seeds.json

The budget of a policy is what its rounds recorded before the last evaluation; evaluations count for neither side.  "usual" is PPO as before, trained for longer.  "large" makes 200 updates with
larger batches (four minibatches per batch, as in the usual setting) and a limit of 30 / (updates x decisions per episode).
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MORE = ("lift_dppo_e8000", "walker2d", "halfcheetah")
POLICIES, UPDATES, NATS, SEED, ENVS = ("lift_dppo_e5000", "can_ph_h1", "can_mh_h1"), 200, 30, 412, 8


def setting(policy, rounds, decisions, steps_per_decision):
    budget = int(sum(r["steps"] for r in rounds[:-1]))
    mb = round(budget / steps_per_decision / UPDATES / (4 * ENVS)) * ENVS   # a quarter of the decisions of one update, a multiple of the number of simulators
    limit = float(f"{NATS / (UPDATES * decisions):.3g}")
    return {f"{policy}__{k}": dict(policy=policy, train=dict(budget=budget, eval_every=-(-budget // 6), **t)) for k, t in (("usual", {}), ("large", dict(decisions_per_update=4 * mb, minibatch=mb, target_kl=limit)))}


def compare(pairs):
    """``pairs``: {policy: dict(rounds=(score, se), usual=..., large=...)}.  PPO is represented by its better setting."""
    by = {p: dict(v, best=max(("usual", "large"), key=lambda k: v[k][0])) for p, v in pairs.items()}
    d = [v["rounds"][0] - v[v["best"]][0] for v in by.values()]
    se = float(np.sqrt(sum(v["rounds"][1] ** 2 + v[v["best"]][1] ** 2 for v in by.values())) / len(by))
    return dict(value=float(np.mean(d)), se=se, passed=bool(np.mean(d) > 2 * se), by_policy=by)


def average(runs):
    """Scores of several seeds of the same comparison, averaged for every policy and method; the better PPO setting is the one that is better on average."""
    return {p: {k: (float(np.mean([r[p][k][0] for r in runs])), float(np.sqrt(sum(r[p][k][1] ** 2 for r in runs)) / len(runs))) for k in ("rounds", "usual", "large")} for p in runs[0]}


def standardised(by, sd):
    """The same table with every score and error divided by the standard deviation of the outcome of the frozen policy."""
    return {p: v | {k: (v[k][0] / sd[p], v[k][1] / sd[p]) for k in ("rounds", "usual", "large")} for p, v in by.items()}


def final(r):
    """(last score, standard error) of a PPO run on success rates or on returns."""
    y = r["evals"][-1]["outcomes"]
    y = np.array([float(q) for q in y])
    return r["final"], float(y.std(ddof=1) / len(y) ** 0.5)


def more(stage):
    c, name = json.loads((ROOT / "configs/phase3/y7_rounds.json").read_text()), "y12_ppo_more"
    R = {p: json.loads((ROOT / f"results/{c['name']}/{p}__s{c['seeds'][0]}.json").read_text())["rounds"] for p in MORE}
    if stage == "more":
        from reframe.fastsim.rollout import make
        S = {}
        for p in MORE:
            s = setting(p, R[p], json.loads((ROOT / f"results/y2_law/{p}.json").read_text())["decisions_per_episode"], make(p, 1)[0].spec.execute)
            S |= {k: v if R[p][0]["binary"] else v | dict(objective="return") for k, v in s.items()}
        out = dict(name=name, stage="confirmatory", seeds=[SEED, SEED + 1], frozen="x1_noise_treatments", resume=True, train=dict(eval_episodes=400), settings=S, methods=dict(full=dict(basis="full")))
        (ROOT / f"configs/phase3/{name}.json").write_text(json.dumps(out, indent=1) + "\n")
        return print(json.dumps(S, indent=1))
    P = {}
    for p in MORE:
        P[p] = dict(rounds=(R[p][-1]["score"], R[p][-1]["se"]))
        for k in ("usual", "large"):
            r = json.loads((ROOT / f"results/{name}/{p}__{k}__full__s{SEED}.json").read_text())
            P[p] |= {k: final(r), f"{k}_nats": r["evals"][-1]["cost"], f"{k}_updates": r["updates"], f"{k}_steps": r["steps"], f"{k}_start": r["start"], f"{k}_curve": [[e["steps"], e["score"]] for e in r["evals"]]}
    out = compare(standardised(P, {p: R[p][0]["sd"] for p in MORE})) | dict(raw=compare(P)["by_policy"])
    (ROOT / f"results/{name}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main(stage, rounds=None, ppo="configs/phase3/y9_long_ppo.json"):
    if stage in ("more", "judge_more"):
        return more(stage)
    if stage == "both":
        out = compare(average([json.loads((ROOT / f"results/{n}.json").read_text())["by_policy"] for n in ("y9_long_ppo", "y11_long_ppo_repeat")]))
        (ROOT / "results/y11_both_seeds.json").write_text(json.dumps(out, indent=1))
        return print(json.dumps(out, indent=1))
    c = json.loads(Path(rounds).read_text())
    R = {p: json.loads((ROOT / f"results/{c['name']}/{p}__s{c['seeds'][0]}.json").read_text())["rounds"] for p in POLICIES}
    if stage == "config":
        from reframe.fastsim.rollout import make
        S = {}
        for p in POLICIES:
            S |= setting(p, R[p], json.loads((ROOT / f"results/y2_law/{p}.json").read_text())["decisions_per_episode"], make(p, 1)[0].spec.execute)
        out = dict(name="y9_long_ppo", stage="confirmatory", seeds=[SEED, SEED + 1], frozen="x1_noise_treatments", resume=True, train=dict(eval_episodes=400), settings=S, methods=dict(full=dict(basis="full")))
        (ROOT / "configs/phase3/y9_long_ppo.json").write_text(json.dumps(out, indent=1) + "\n")
        return print(json.dumps(S, indent=1))
    P, q = {}, json.loads(Path(ppo).read_text())
    for p in POLICIES:
        P[p] = dict(rounds=(R[p][-1]["score"], R[p][-1]["se"]))
        for k in ("usual", "large"):
            r = json.loads((ROOT / f"results/{q['name']}/{p}__{k}__full__s{q['seeds'][0]}.json").read_text())
            n = r["config"]["eval_episodes"]
            P[p] |= {k: (r["final"], float((r["final"] * (1 - r["final"]) / (n - 1)) ** 0.5)), f"{k}_nats": r["evals"][-1]["cost"], f"{k}_updates": r["updates"], f"{k}_steps": r["steps"], f"{k}_start": r["start"],
                     f"{k}_curve": [[e["steps"], e["score"]] for e in r["evals"]]}
    out = compare(P)
    (ROOT / f"results/{q['name']}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main(*sys.argv[1:])
