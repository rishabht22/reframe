#!/usr/bin/env python3
"""Tables and numbers of the critic benchmark (X54, X55, X57) for the paper.

    python scripts/critic_table.py       # paper/tables/critics.tex, paper/critic_numbers.tex from results/x54_critics

Every entry is the correlation of the critic's summed score with the outcome on new rollouts (the unbiased estimate, scripts/critic_bench.py).
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from claims import register  # noqa: E402
from curves import curve, summary  # noqa: E402

RUN = "results/x54_critics/x47_newest__{}__pull__s351__q{}.json"
CONTROLLERS = dict(can1=("Can", "can_dppo_e5000", 1), hopper2=("Hopper", "hopper", 2), hopper6=("Hopper", "hopper", 6), square3=("Square", "square_dsrl_td100_e3000", 3), square9=("Square", "square_dsrl_td100_e3000", 9))
FAST = dict(steps=40000, rate=0.01)
# (name of the design, its options); the first one is the critic without bootstrapping
DESIGNS = [("Advantage regression", None), ("Temporal differences, 10k updates", dict(steps=10000)), ("\\quad 20k updates", {}), ("\\quad 40k updates", dict(steps=40000)), ("\\quad 20k, 128 units", dict(hidden=128)), ("\\quad 20k, 3-step targets", dict(reach=[3])),
           ("\\quad 20k, 1-, 3- and 10-step targets", dict(reach=[1, 3, 10])), ("\\quad 20k, first 4k on returns", dict(returns=4000)), ("\\quad 20k, target rate 0.01", dict(rate=0.01)), ("40k updates, target rate 0.01", FAST), ("\\quad first 4k on returns", FAST | dict(returns=4000)),
           ("\\quad 3-step targets", FAST | dict(reach=[3])), ("\\quad lowest of three networks as target", FAST | dict(lowest=True)), ("\\quad 128 units", FAST | dict(hidden=128)), ("\\quad 80k updates", FAST | dict(steps=80000)), ("\\quad layer norm.", FAST | dict(norm=True)),
           ("\\quad layer norm., lowest network", FAST | dict(norm=True, lowest=True)), ("\\quad layer norm., 128 units", FAST | dict(norm=True, hidden=128)), ("\\quad layer norm., batch 128", FAST | dict(norm=True, batch=128)), ("\\quad layer norm., 128 units, 80k updates", FAST | dict(norm=True, hidden=128, steps=80000)),
           ("\\quad layer norm., batch 128, 80k updates", FAST | dict(norm=True, batch=128, steps=80000))]
MACROS = dict(CriticOld=0, CriticShort=1, CriticFirst=2, CriticLonger=3, CriticFast=9, CriticNorm=15, CriticBest=20, CriticOurs=17)
RUNS = dict(RunsOld="x47_newest/{}__pull__s351", RunsShort="x53_td/{}__td__s351", RunsOurs="x56_final/{}__final__s351", RunsBest="x58_final/{}__final__s351")          # complete runs with four of these critics



def results():
    """{controller: [entries of the benchmark]}"""
    return {k: json.loads((ROOT / RUN.format(p, q)).read_text()) for k, (_, p, q) in CONTROLLERS.items()}


def find(entries, options):
    e = [d for d in entries if (d["critic"] == "gae" if options is None else d["critic"] == "td" and d["options"] == options) and not d["before"]]
    assert len(e) == 1, (options, len(e))
    return e[0]


def table(R, chosen):
    lines = []
    for name, options in DESIGNS:
        name = name.replace("\\quad ", "\\quad \\textbf{") + "}" if options == chosen else name
        e = [find(R[k], options) for k in CONTROLLERS]
        r = [d["r"]["full"][0] for d in e]
        lines.append(" & ".join([name, *(f"{v:.2f}".replace("-", "$-$") for v in r), f"{np.mean(r):.3f}"]) + r" \\")
    head = [r"\begin{tabular}{lrrrrrr}", r"\toprule", " & " + " & ".join(n for n, _, _ in CONTROLLERS.values()) + r" & \\", "Critic & " + " & ".join(f"step {q}" for _, _, q in CONTROLLERS.values()) + r" & Mean \\", r"\midrule"]
    return "\n".join([*head, lines[0], r"\midrule", *lines[1:9], r"\midrule", *lines[9:], r"\bottomrule", r"\end{tabular}"]) + "\n"


def main():
    R = results()
    chosen = json.loads((ROOT / "configs/phase3/y16_ours.json").read_text())["settings"]["ours"]["learner"]
    (ROOT / "paper/tables/critics.tex").write_text(table(R, {k: v for k, v in chosen.items() if v != dict(hidden=256, batch=256).get(k)}))
    mean = lambda i: float(np.mean([find(R[k], DESIGNS[i][1])["r"]["full"][0] for k in CONTROLLERS]))  # noqa: E731
    N = {k: f"{mean(i):.2f}" for k, i in MACROS.items()} | dict(CriticRatio=f"{mean(17) / mean(0):.1f}", CriticDesigns=str(len(DESIGNS)), CriticError=f"{np.mean([find(R[k], DESIGNS[20][1])['r']['full'][1] for k in CONTROLLERS]):.2f}")
    text = {k: "critic benchmark: mean correlation with the outcome over five controllers, " + DESIGNS[i][0].replace("\\quad ", "").replace("\\textbf{", "").replace("}", "") for k, i in MACROS.items()}
    text |= dict(CriticRatio="ratio of CriticOurs and CriticOld", CriticDesigns="number of critic designs compared", CriticError="average standard error of a single entry")
    assert dict(DESIGNS)["\\quad layer norm., 128 units"] == {k: v for k, v in chosen.items() if v != dict(hidden=256, batch=256).get(k)}
    for k, f in RUNS.items():                                      # score averaged over the first million steps, divided by that of the frozen policy
        F = [ROOT / "results" / (f.format(p) + ".json") for p in ("can_dppo_e5000", "square_dsrl_td100_e3000", "hopper")]
        if all(q.exists() for q in F):
            C = [curve(json.loads(q.read_text()), "iterations") for q in F]
            N[k] = f"{np.mean([summary(x, y, 1e6)['average'] / y[0] for x, y, _ in C]):.2f}"
            text[k] = "score averaged over a complete run, divided by the score of the frozen policy, mean over Can e5000, Square td100 and Hopper"
    S = dict(hidden=256, batch=256) | chosen
    N |= dict(SetHidden=str(S["hidden"]), SetBatch=str(S["batch"]), SetSteps=f"{S['steps']:,}".replace(",", "{,}"))
    text |= dict(SetHidden="units per layer of the critic", SetBatch="batch size of the critic", SetSteps="gradient steps of the critic per iteration")
    (ROOT / "paper/critic_numbers.tex").write_text("% written by scripts/critic_table.py\n" + "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in N.items()) + "\n")
    register("python scripts/critic_table.py", [(k, v, text[k], "configs/phase3/y16_ours.json" if k.startswith("Set") else ", ".join(f"results/{RUNS[k].format(p)}.json" for p in ("can_dppo_e5000", "square_dsrl_td100_e3000", "hopper")) if k in RUNS else "results/x54_critics/") for k, v in N.items()])


if __name__ == "__main__":
    main()
