#!/usr/bin/env python3
"""Table and numbers of the comparison with the published curves of DSRL and DPPO.

    python scripts/curve_numbers.py        # after scripts/curves.py configs/phase3/fig_curves.json; writes paper/tables/published.tex, paper/curve_numbers.tex and the entries of claim_manifest.json

Reads results/curves.json: for every policy and method the score averaged over the first million simulator steps and the score at its end, both counted like the published curves.
"""
import json
from pathlib import Path

import numpy as np
from claims import register

ROOT = Path(__file__).resolve().parents[1]
SHORT = dict(lift_dppo_e5000="Lift", walker2d="Walker", halfcheetah="Cheetah", can_dppo_e5000="Can", square_dsrl_td100_e3000="Square", hopper="Hopper")
METHODS = {"Ours": "Ours", "DSRL (published)": "Dsrl", "DPPO (published)": "Dppo"}
RETURNS = ("walker2d", "halfcheetah", "hopper")


def means(d):
    """{policy: {method: {average, final, runs}}}, averaged over the runs."""
    return {p: {s: dict(average=float(np.mean([r["average"] for r in v[m]])), final=float(np.mean([r["final"] for r in v[m]])), runs=len(v[m])) for m, s in METHODS.items() if m in v} for p, v in d["policies"].items()}


def text(p, v):
    return f"{v:,.0f}".replace(",", "{,}") if p in RETURNS else f"{100 * v:.1f}"


def numbers(M):
    """{macro: (value, description)}"""
    N = {}
    for p, v in M.items():
        for s, q in v.items():
            for k, name, words in (("average", "Mean", "mean over the first 1.0M simulator steps"), ("final", "End", "after 1.0M simulator steps")):
                N[f"Curve{SHORT[p]}{s}{name}"] = (text(p, q[k]), f"{p}, {s}: score, {words}, steps counted with the full time limit")
    for s in ("Dsrl", "Dppo"):
        for k, name in (("average", "Mean"), ("final", "End")):
            N[f"Curve{s}{name}Wins"] = (str(sum(v["Ours"][k] > v[s][k] for v in M.values() if s in v)), f"number of the policies on which our {k} score is above that of {s}")
    return N


def table(M, titles):
    head = r" & \multicolumn{3}{c}{Mean over 1.0M steps} & \multicolumn{3}{c}{After 1.0M steps} \\"
    rows = []
    for p in sorted(M, key=lambda q: q in RETURNS):
        cells = []
        for k in ("average", "final"):
            best = max(q[k] for q in M[p].values())
            cells += [(rf"\textbf{{{text(p, M[p][s][k])}}}" if M[p][s][k] == best else text(p, M[p][s][k])) if s in M[p] else "--" for s in METHODS.values()]
        rows.append(" & ".join([titles[p], *cells]) + r" \\")
    return "\n".join([r"\begin{tabular}{lrrrrrr}", r"\toprule", head, r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}", r"Policy & Ours & DSRL & DPPO & Ours & DSRL & DPPO \\", r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"]) + "\n"


def main():
    M = means(json.loads((ROOT / "results/curves.json").read_text()))
    N = numbers(M)
    (ROOT / "paper/tables/published.tex").write_text(table(M, json.loads((ROOT / "configs/phase3/fig_curves.json").read_text())["policies"]))
    (ROOT / "paper/curve_numbers.tex").write_text("% written by scripts/curve_numbers.py\n" + "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, (v, _) in N.items()) + "\n")
    register("python scripts/curve_numbers.py", [(k, v, t, "results/curves.json") for k, (v, t) in N.items()])
    print((ROOT / "paper/tables/published.tex").read_text(), (ROOT / "paper/curve_numbers.tex").read_text())


if __name__ == "__main__":
    main()
