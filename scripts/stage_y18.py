#!/usr/bin/env python3
"""Stage Y18: does the efficiency rule do more than take smaller steps? (D-079, H31 and H32)

    python scripts/stage_y18.py configs    # configs/phase3/y18_small.json and y18_final.json
    python scripts/steer.py configs/phase3/y18_small.json, then python scripts/final.py configs/phase3/y18_final.json
    python scripts/stage_y18.py judge      # results/y18.json
    python scripts/stage_y18.py paper      # paper/small_numbers.tex, paper/tables/fixed.tex (replaces the table of Y17, adds the steps of 5 nats) and the entries of claim_manifest.json

The fixed steps of Y17 have 12 nats, more than twice the average of the rule.  `small` is the algorithm of Y16 with one change: every step has 5 nats, the average step of the rule over all iterations of its 42 runs in Y16 (5.1, counting iterations without a step as zero).
It runs once on each of the 14 policies with seed 450, so its first iteration has the same rollouts as the run of Y16.

H31  The efficiency makes training safer than small steps alone: on at least five of the 14 policies the run with steps of 5 nats has more undone iterations than the run with the rule, and on no policy fewer.
     (None of the 241 iterations of the rule with this seed was undone.  Five policies in one direction and none in the other have a probability of 0.03 if both directions are equally likely.)
H32  The score averaged over the whole run is higher with the rule: the 95% interval of the mean difference over the policies is above zero (as H30).
Reported without a hypothesis: the difference of the final controllers on the 1,024 initial states of Y16, and ``informative``: among the steps of the two runs with fixed sizes (Y17, Y18), the gain and the share of undone iterations
for steps in iterations in which the rule would have moved and in which it would not.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from claims import register  # noqa: E402
from iterate import budget  # noqa: E402
from judge_y14 import difference, outcomes  # noqa: E402
from rounds_judge import interval  # noqa: E402
from stage_y17 import judge as compare  # noqa: E402

read = lambda f: json.loads((ROOT / f).read_text())  # noqa: E731
NATS = 5


def configs():
    a, b = read("configs/phase3/y17_fixed.json"), read("configs/phase3/y17_final.json")
    a |= dict(name="y18_small", settings=dict(small=a["settings"]["fixed"] | dict(fixed=NATS)))
    b |= dict(name="y18_final", methods=dict(small=b["methods"]["fixed"] | dict(file="artifacts/phase3/y18_small/{policy}__small__s{seed}")))
    for c in (a, b):
        (ROOT / f"configs/phase3/{c['name']}.json").write_text(json.dumps(c, indent=1) + "\n")


def judge(rule, small):
    """``rule`` and ``small``: {policy: history}"""
    out = compare(rule, small)
    return out | dict(passed=dict(H31=bool(out["more"] >= 5 and not out["fewer"]), H32=out["passed"]["H30"]))


def steps(history, common):
    """Every step of a run with fixed steps: what the rule would have done, the measured gain in standard deviations of the frozen policy's outcome, and whether the step was undone."""
    sd = next(h["sd"] for h in history if h["sd"] > 0)
    return [dict(rule=float(budget(common, a["used"], a["rollouts"], (a["sd"] / sd) ** 2, a["noise"], a["score"] if a["binary"] else None)), gain=(b["score"] - a["score"]) / sd, undone=bool(b.get("undone")))
            for a, b in zip(history, history[1:]) if a["budget"]]


def informative(runs, common):
    """``runs``: {policy: history}.  Steps in iterations in which the rule would have moved (``moves``) and in which it would not (``stays``); ``difference``: of their mean gains, per policy, then averaged over the policies that have both."""
    S = {p: steps(h, common) for p, h in runs.items()}
    out = {}
    for name, want in (("moves", True), ("stays", False)):
        q = [s for v in S.values() for s in v if (s["rule"] > 0) == want]
        g = np.array([s["gain"] for s in q])
        out[name] = dict(n=len(q), undone=sum(s["undone"] for s in q), gain=float(g.mean()), gain_se=float(g.std(ddof=1) / len(g) ** 0.5))
    both = [[np.mean([s["gain"] for s in v if (s["rule"] > 0) == want]) for want in (True, False)] for v in S.values() if 0 < sum(s["rule"] > 0 for s in v) < len(v)]
    return out | dict(difference=interval([a - b for a, b in both]), policies=len(both))


def main():
    c = read("configs/phase3/y18_small.json")
    histories = lambda f: {p: read(f"results/{f.format(p)}__s450.json")["history"] for p in c["policies"]}  # noqa: E731
    small, fixed = histories("y18_small/{}__small"), histories("y17_fixed/{}__fixed")
    out = judge(histories("y16_ours/{}__ours"), small)
    for p, q in out["by_policy"].items():
        d = difference(*(outcomes(read(f"results/{f}__s450.json")) for f in (f"y16_final/{p}__ours", f"y18_final/{p}__small")))
        sd = float(np.std(outcomes(read(f"results/y16_final/{p}__frozen.json"))))
        q |= dict(final=d[0] / sd, final_se=d[1] / sd)
    out["final"] = interval([q["final"] for q in out["by_policy"].values()])
    out["informative"] = {"12": informative(fixed, c["common"]), str(NATS): informative(small, c["common"])}
    (ROOT / "results/y18.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def numbers(out):
    """{macro: (value, description)}"""
    P, t = out["by_policy"].values(), f"steps of {NATS} nats on the 14 held-out policies, seed 450"
    N = dict(SmallUndone=(str(sum(q["fixed"]["undone"] for q in P)), f"{t}: undone iterations"), SmallOf=(str(sum(q["fixed"]["iterations"] for q in P)), f"{t}: all iterations"),
             SmallMore=(str(out["more"]), f"policies with more undone iterations when every step has {NATS} nats"), SmallFewer=(str(out["fewer"]), f"policies with fewer undone iterations when every step has {NATS} nats"))
    for k, a, u in (("average", "Average", "score averaged over the run"), ("final", "Final", "score of the final controller on the same 1,024 initial states")):
        N |= {f"Small{a}{b}": (f"{v:.2f}", f"{u}, step size from the efficiency minus steps of {NATS} nats, in standard deviations, mean over the policies: {w}") for b, v, w in (("Gain", out[k]["value"], "value"), ("Low", out[k]["ci"][0], "lower end of the 95% interval"), ("High", out[k]["ci"][1], "upper end of the 95% interval"))}
    for n, a in (("12", "Twelve"), (str(NATS), "Five")):
        q = out["informative"][n]
        for k, b, w in (("moves", "Moves", "would have moved"), ("stays", "Stays", "would not have moved")):
            x = f"fixed steps of {n} nats in iterations in which the rule {w}"
            N |= {f"Split{a}{b}N": (str(q[k]["n"]), f"{x}: number"), f"Split{a}{b}Undone": (f"{100 * q[k]['undone'] / q[k]['n']:.0f}", f"{x}: undone, percent"), f"Split{a}{b}Gain": (f"{q[k]['gain']:.2f}".replace("-0.00", "0.00"), f"{x}: mean gain, standard deviations"), f"Split{a}{b}Se": (f"{q[k]['gain_se']:.2f}", f"{x}: standard error of the mean gain")}
        N |= {f"Split{a}{b}": (f"{v:.2f}", f"difference of these mean gains with steps of {n} nats, mean over the policies: {w}") for b, v, w in (("Difference", q["difference"]["value"], "value"), ("Low", q["difference"]["ci"][0], "lower end of the 95% interval"), ("High", q["difference"]["ci"][1], "upper end of the 95% interval"))}
    return N


def table(fixed, small, titles):
    """``fixed`` and ``small``: the results of Y17 and Y18."""
    signed = lambda v: f"${v:+.2f}$".replace("$-0.00$", "$0.00$").replace("$+0.00$", "$0.00$")  # noqa: E731
    rows = []
    for p, a in fixed["by_policy"].items():
        b = small["by_policy"][p]
        rows.append(" & ".join([titles[p], *(f"{q['undone']} of {q['iterations']}" for q in (a["rule"], b["fixed"], a["fixed"])), signed(b["average"]), signed(a["average"]), *(rf"${q['final']:+.2f} \pm {q['final_se']:.2f}$" for q in (b, a))]) + r" \\")
    head = [r"\begin{tabular}{lrrrrrrr}", r"\toprule", r" & \multicolumn{3}{c}{Undone iterations} & \multicolumn{2}{c}{Our rule minus fixed, run average} & \multicolumn{2}{c}{Our rule minus fixed, final controller} \\", r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
            rf"Policy & Our rule & {NATS} nats & 12 nats & {NATS} nats & 12 nats & {NATS} nats & 12 nats \\", r"\midrule"]
    return "\n".join([*head, *rows, r"\bottomrule", r"\end{tabular}"]) + "\n"


def paper():
    from y14_table import NAMES
    out = read("results/y18.json")
    (ROOT / "paper/tables/fixed.tex").write_text(table(read("results/y17.json"), out, NAMES))
    N = numbers(out)
    (ROOT / "paper/small_numbers.tex").write_text("% written by scripts/stage_y18.py\n" + "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, (v, _) in N.items()) + "\n")
    register("python scripts/stage_y18.py paper", [(k, v, t, "results/y18.json") for k, (v, t) in N.items()])
    print((ROOT / "paper/tables/fixed.tex").read_text(), (ROOT / "paper/small_numbers.tex").read_text())


if __name__ == "__main__":
    dict(configs=configs, judge=main, paper=paper)[sys.argv[1]]()
