#!/usr/bin/env python3
"""Main table and numbers of the held-out comparison (stage Y14) for the paper.

    python scripts/y14_table.py          # paper/tables/heldout.tex and paper/heldout_numbers.tex from results/y14_final and results/y14.json

Every column is the mean score on the same new initial states, averaged over the seeds; the spread behind it is the standard deviation over the seeds.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from claims import register  # noqa: E402
from judge_y14 import outcomes  # noqa: E402

NAMES = dict(lift_dppo_e5000="Lift e5000", lift_dppo_e8000="Lift e8000", can_ph_h1="Can ph", can_mh_h1="Can mh", can_unet="Can U-Net", square_dppo_td20_e8000="Square td20", square_unet="Square U-Net", walker2d="Walker2d", halfcheetah="HalfCheetah")
METHODS = {"frozen": "Frozen", "noise0.7": r"$0.7\,x$", "noise0.5": r"$0.5\,x$", "usual": "Standard", "large": "Large batch", "ours": "Ours"}


TEXT = dict(HeldBeyond="our final score minus that of the better PPO variant, s.d., mean over nine policies", HeldBeyondLow="its 95% interval, lower end", HeldBeyondHigh="its 95% interval, upper end", HeldGain="our final score minus the frozen one, s.d., mean over nine policies",
            HeldGainLow="its 95% interval, lower end", HeldGainHigh="its 95% interval, upper end", HeldImproved="policies more than two standard errors above the frozen policy", HeldWorse="policies more than two standard errors below the frozen policy",
            HeldStable="policies whose last four iterations are as good as the best four", HeldSteps="steps with a prediction", HeldCorrelation="correlation of predicted and measured gains of these steps", HeldSlope="slope through zero of measured on predicted gains",
            HeldPpoWins="policies on which we are more than two standard errors above PPO", HeldPpoLosses="policies on which we are more than two standard errors below PPO", HeldKnown="rank correlation of the efficiency of the frozen policy and the share of failures removed")


def scores(folder, p):
    """{method: scores of its seeds}"""
    out = {}
    for m in METHODS:
        files = sorted(folder.glob(f"{p}__{m}.json")) + sorted(folder.glob(f"{p}__{m}__s*.json"))
        if files:
            out[m] = [float(outcomes(json.loads(f.read_text())).mean()) for f in files]
    return out


def row(name, R, binary):
    f = (lambda v: f"{100 * v:.1f}") if binary else (lambda v: f"{v:,.0f}".replace(",", "{,}"))
    best, cells = max(R, key=lambda m: np.mean(R[m])), []
    for m in METHODS:
        if m not in R:
            cells.append("--"); continue
        t = f(np.mean(R[m]))
        t = rf"\textbf{{{t}}}" if m == best or t == f(np.mean(R[best])) else t
        cells.append(t + (rf"{{\scriptsize$\,\pm\,${f(np.std(R[m], ddof=1))}}}" if len(R[m]) > 1 else ""))
    return " & ".join([name, *cells]) + r" \\"


def table(R):
    """``R``: {policy: {method: scores}}"""
    B = {p: max(np.mean(v) for v in r.values()) <= 1 for p, r in R.items()}
    lines = [row(NAMES[p], R[p], True) for p in NAMES if p in R and B[p]] + [r"\midrule"] + [row(NAMES[p], R[p], False) for p in NAMES if p in R and not B[p]]
    return "\n".join([r"\begin{tabular}{lrrrrrr}", r"\toprule", r" & & \multicolumn{2}{c}{Less noise} & \multicolumn{2}{c}{PPO} & \\", r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}", "Policy & " + " & ".join(METHODS.values()) + r" \\", r"\midrule", *lines, r"\bottomrule", r"\end{tabular}"]) + "\n"


def numbers(J):
    """{macro: value} for the text from the judgement (results/y14.json)."""
    f, N = (lambda v: f"{v:.2f}".replace("-", "$-$")), {}
    for k, name in (("beyond_ppo", "HeldBeyond"), ("gain", "HeldGain")):
        N |= {name: f(J[k]["value"]), name + "Low": f(J[k]["ci"][0]), name + "High": f(J[k]["ci"][1])}
    N |= dict(HeldImproved=str(len(J["improved"])), HeldWorse=str(len(J["worse"])), HeldStable=str(sum(J["stable"].values())), HeldSteps=str(J["law"]["n"]), HeldCorrelation=f(J["law"]["correlation"]), HeldSlope=f(J["law"]["slope"]))
    N |= dict(HeldPpoWins=str(sum(c["beyond_ppo"] > 2 * c["beyond_ppo_se"] for c in J["by_policy"].values())), HeldPpoLosses=str(sum(c["beyond_ppo"] < -2 * c["beyond_ppo_se"] for c in J["by_policy"].values())))
    if J.get("before_training"):
        N["HeldKnown"] = f(J["before_training"]["correlation"])
    return N


def main():
    policies = json.loads((ROOT / "configs/phase3/y14_ours.json").read_text())["policies"]
    (ROOT / "paper/tables/heldout.tex").write_text(table({p: scores(ROOT / "results/y14_final", p) for p in policies}))
    N = numbers(json.loads((ROOT / "results/y14.json").read_text()))
    (ROOT / "paper/heldout_numbers.tex").write_text("% written by scripts/y14_table.py\n" + "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in N.items()) + "\n")
    register("python scripts/y14_table.py", [(k, v, TEXT[k], "results/y14.json") for k, v in N.items()])


if __name__ == "__main__":
    main()
