#!/usr/bin/env python3
"""Stage Y17: is the step size of the efficiency rule better than a fixed one, on the held-out policies? (D-078, H29 and H30)

    python scripts/stage_y17.py configs    # configs/phase3/y17_fixed.json and y17_final.json
    python scripts/steer.py configs/phase3/y17_fixed.json, then python scripts/final.py configs/phase3/y17_final.json
    python scripts/stage_y17.py judge      # results/y17.json

`fixed` is the algorithm of Y16 with one change: every step has 12 nats (as in X59; the best of the tested sizes for the first step on Can e5000, X60).  It runs once on each of the 14 policies with seed 450, so its first iteration has the same rollouts as the run of Y16.

H29  Steps that make the robot worse: on at least eight of the 14 policies the run with fixed steps has more undone iterations than the run with the rule, and on no policy fewer.
     (The run with the rule is known: none of its 241 iterations was undone.  Eight policies in one direction and none in the other have a probability of 0.008 if both directions are equally likely.)
H30  The score averaged over the whole run (weighted with the simulator steps, in standard deviations of the frozen policy's outcome) is higher with the rule: the 95% interval of the mean difference over the policies is above zero.
Reported without a hypothesis: the difference of the final controllers on the 1,024 initial states of Y16.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from judge_y14 import difference, outcomes  # noqa: E402
from rounds_judge import interval  # noqa: E402

read = lambda f: json.loads((ROOT / f).read_text())  # noqa: E731


def configs():
    a, b = read("configs/phase3/y16_ours.json"), read("configs/phase3/y16_final.json")
    a |= dict(name="y17_fixed", seeds=[450], settings=dict(fixed=a["settings"]["ours"] | dict(fixed=12)))
    b |= dict(name="y17_final", methods=dict(fixed=b["methods"]["ours"] | dict(file="artifacts/phase3/y17_fixed/{policy}__fixed__s{seed}", seeds=[450])))
    for c in (a, b):
        (ROOT / f"configs/phase3/{c['name']}.json").write_text(json.dumps(c, indent=1) + "\n")


def run(history):
    """Undone iterations, their number of all, and the score averaged over the run."""
    return dict(undone=sum(bool(h.get("undone")) for h in history), iterations=len(history), average=float(np.average([h["score"] for h in history], weights=[h["steps"] for h in history])))


def judge(rule, fixed):
    """``rule`` and ``fixed``: {policy: history}"""
    out = {}
    for p in fixed:
        a, b, sd = run(rule[p]), run(fixed[p]), next(h["sd"] for h in rule[p] if h["sd"] > 0)
        out[p] = dict(rule=a, fixed=b, average=(a["average"] - b["average"]) / sd)
    more, fewer = (sum(s * (q["fixed"]["undone"] - q["rule"]["undone"]) > 0 for q in out.values()) for s in (1, -1))
    average = interval([q["average"] for q in out.values()])
    return dict(passed=dict(H29=bool(more >= 8 and not fewer), H30=bool(average["ci"][0] > 0)), more=more, fewer=fewer, average=average, by_policy=out)


def main():
    policies = read("configs/phase3/y17_fixed.json")["policies"]
    out = judge(*({p: read(f"results/{f.format(p)}__s450.json")["history"] for p in policies} for f in ("y16_ours/{}__ours", "y17_fixed/{}__fixed")))
    for p, q in out["by_policy"].items():
        d = difference(*(outcomes(read(f"results/{f}__s450.json")) for f in (f"y16_final/{p}__ours", f"y17_final/{p}__fixed")))
        sd = float(np.std(outcomes(read(f"results/y16_final/{p}__frozen.json"))))
        q |= dict(final=d[0] / sd, final_se=d[1] / sd)
    out["final"] = interval([q["final"] for q in out["by_policy"].values()])
    (ROOT / "results/y17.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    dict(configs=configs, judge=main)[sys.argv[1]]()
