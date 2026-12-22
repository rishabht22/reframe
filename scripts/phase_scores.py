"""Predict where steering will pay off, from source rollouts of the frozen policy only.

    python scripts/phase_scores.py --ckpt can_dppo_e5000 --objective success --source source_r11_400

For every phase it reports the steering score, the decision share and four simple alternatives: the share of decisions, the action
response to noise, where failed episodes end, and how far the mean actions of successful and failed episodes differ (the phase signal of
Probabilistic Chunk Masking, arXiv 2605.16154). Writes $REFRAME_RUNS/scores/<ckpt>_<objective>_<source>.json. No simulation, and no
adaptation run is read.
"""
import argparse
import json
import pickle
from dataclasses import replace

import numpy as np


def outcome(e, obj, task):
    return obj.reward(task, e["obs"][-1], bool(e["success"] and e["length"] <= obj.max_steps))


def table(eps, pol, obj, rule):
    """Decision features, phases and outcomes of the source episodes under one objective."""
    from reframe.steer.phases import N_PHASES
    X, P = [], []
    for e in eps:
        st = np.array([t for t in e["start"] if t < obj.max_steps])
        o = e["obs"][st]
        ph = rule(o)
        y, n = outcome(e, obj, pol.task), len(st)
        x = np.concatenate([pol.normalize(o), (st / obj.max_steps)[:, None], np.eye(N_PHASES)[ph]], 1).astype(np.float32)
        X.append(dict(x=x, y=y, s=x, a=e["a"][:n], ax=e["ax"][:n], g=(y * 0.99 ** (n - 1 - np.arange(n))).astype(np.float32), phase=ph))
        P.append(ph)
    return X, P


def share(X, P, seeds=3, boot=0):
    from reframe.steer.decision import bootstrap, decision_share, value_changes
    y = np.array([e["y"] for e in X])
    ch, v0 = value_changes(X, seeds=seeds)
    s = decision_share(P, ch, y, v0)
    ci = np.quantile(bootstrap(P, ch, y, v0, boot), [0.025, 0.975], axis=0).round(4).tolist() if boot else None
    v = np.concatenate([t - np.cumsum(c[::-1])[::-1] for t, c in zip(y, ch)])      # V before every decision
    Y = np.concatenate([np.full(len(c), t) for t, c in zip(y, ch)])
    return dict(share=s.round(4).tolist(), ci=ci, brier=float(((v - Y) ** 2).mean()), brier_constant=float(((Y.mean() - Y) ** 2).mean()))


def main():
    import torch
    torch.set_num_threads(1)
    from reframe.steer.objectives import OBJECTIVES
    from reframe.steer.phases import N_PHASES, PHASES, RULES
    from reframe.steer.rollout import Policy
    from reframe.steer.score import steering_score
    from reframe.steer.seeds import runs_root
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--objective", required=True)
    ap.add_argument("--source", required=True, help="which source file, e.g. source_r11_400 (needs its interfaces)")
    ap.add_argument("--quick", action="store_true", help="skip the sensitivity checks")
    a = ap.parse_args()
    pol = Policy(a.ckpt)
    obj, rule = OBJECTIVES[pol.task][a.objective], RULES[pol.task]
    with open(runs_root() / "base" / f"{a.ckpt}_{a.source}.pkl", "rb") as f:
        eps = pickle.load(f)
    X, P = table(eps, pol, obj, rule)
    allp = np.concatenate(P)
    time_share = np.bincount(allp, minlength=N_PHASES) / len(allp)
    fail = np.bincount([p[-1] for p, e in zip(P, X) if not e["y"]], minlength=N_PHASES)          # where failed episodes end
    resp = json.loads((runs_root() / "itf" / a.ckpt / a.source / "report_k8.json").read_text())["response"]
    r = time_share * np.sqrt(resp)
    act, won = np.concatenate([e["a"] for e in X]), np.concatenate([np.full(len(e["a"]), bool(e["y"])) for e in X])
    div = [float(np.linalg.norm(act[(allp == p) & won].mean(0) - act[(allp == p) & ~won].mean(0))) for p in range(N_PHASES)]
    out = dict(ckpt=a.ckpt, objective=a.objective, phases=PHASES, episodes=len(eps), rate=float(np.mean([e["y"] for e in X])),
               main=share(X, P, boot=1000), time=time_share.round(4).tolist(), response=(r / r.sum()).round(4).tolist(),
               failure=(fail / fail.sum()).round(4).tolist(), divergence=np.round(div, 4).tolist())
    if not a.quick:
        def both(X, P):
            return dict(steering=steering_score(X, repeats=1, boot=2)["score"].round(4).tolist(), share=share(X, P, seeds=1)["share"])
        out["first_episodes"] = {n: both(X[:n], P[:n]) for n in (100, 300, 600) if n < len(X)}
        out["rule"] = {}
        for name, kw in dict(near_08=dict(near=0.08), near_12=dict(near=0.12), lift_10=dict(lift=0.010), lift_25=dict(lift=0.025),
                             goal_small=dict(goal_radius=rule.goal_radius - 0.03), goal_large=dict(goal_radius=rule.goal_radius + 0.03)).items():
            out["rule"][name] = both(*table(eps, pol, obj, replace(rule, **kw)))
    r = steering_score(X)
    out["steering"] = {k: v.round(4).tolist() for k, v in r.items()}
    d = runs_root() / "scores"
    d.mkdir(exist_ok=True)
    (d / f"{a.ckpt}_{a.objective}_{a.source}.json").write_text(json.dumps(out, indent=1))
    m = out["main"]
    print(f"{a.ckpt} {a.objective}: rate {out['rate']:.3f}, Brier {m['brier']:.3f} (constant {m['brier_constant']:.3f})")
    for p in range(N_PHASES):
        print(f"  {PHASES[p]:10s} steering score {r['score'][p]:+.2f} (se {r['se'][p]:.2f})  decision share {m['share'][p]:.2f} [{m['ci'][0][p]:.2f}, {m['ci'][1][p]:.2f}]  time {time_share[p]:.2f}  response {out['response'][p]:.2f}  failures end here {out['failure'][p]:.2f}  divergence {div[p]:.2f}")


if __name__ == "__main__":
    main()
