#!/usr/bin/env python3
"""Main table and numbers of the held-out comparison (stages Y16 and Y15) for the paper.

    python scripts/y14_table.py          # paper/tables/heldout.tex, heldout_full.tex and paper/heldout_numbers.tex from results/y16_final and results/y16.json;
                                         # with results/y15.json also paper/tables/camera.tex and paper/camera_numbers.tex;
                                         # with results/y14.json also paper/tables/versions.tex, which compares both versions of the algorithm on the nine policies of Y14

Every column is the mean score on the same new initial states, averaged over the seeds; the spread behind it is the standard deviation over the seeds.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from claims import register  # noqa: E402
from judge_y14 import outcomes, ranks  # noqa: E402

NAMES = dict(lift_dppo_e5000="Lift e5000", lift_dppo_e8000="Lift e8000", can_ph_h1="Can ph", can_mh_h1="Can mh", can_unet="Can U-Net", square_dppo_td20_e8000="Square td20", square_unet="Square U-Net", lift_unet="Lift U-Net", square_mh_h1="Square mh", square_ph_h1="Square ph", transport_unet="Transport U-Net", transport_mlp="Transport MLP", walker2d="Walker2d", halfcheetah="HalfCheetah")
CAMERA = dict(lift_img="Lift", can_img="Can", square_img="Square")
METHODS = {"frozen": "Frozen", "noise0.7": r"$0.7\,x$", "noise0.5": r"$0.5\,x$", "usual": "Standard", "large": "Large batch", "ours": "Ours"}


TEXT = dict(HeldBeyond="our final score minus that of the better PPO variant, s.d., mean over the held-out policies", HeldBeyondLow="its 95% interval, lower end", HeldBeyondHigh="its 95% interval, upper end", HeldGain="our final score minus the frozen one, s.d., mean over the held-out policies",
            HeldGainLow="its 95% interval, lower end", HeldGainHigh="its 95% interval, upper end", HeldImproved="policies more than two standard errors above the frozen policy", HeldWorse="policies more than two standard errors below the frozen policy",
            HeldStable="policies whose last four iterations are as good as the best four", HeldSteps="steps with a prediction", HeldCorrelation="correlation of predicted and measured gains of these steps", HeldSlope="slope through zero of measured on predicted gains",
            HeldPpoWins="policies on which we are more than two standard errors above PPO", HeldPpoLosses="policies on which we are more than two standard errors below PPO", HeldKnown="rank correlation of the efficiency of the frozen policy and the share of failures removed",
            CameraGain="camera policies: our final score minus the frozen one, s.d., mean over three policies", CameraGainSe="its standard error", CameraImproved="camera policies more than two standard errors above the frozen policy",
            CameraSteps="camera policies: steps with a prediction", CameraCorrelation="camera policies: correlation of predicted and measured gains", CameraSlope="camera policies: slope through zero of measured on predicted gains")


GROUPS = dict(Lift="lift", Can="can", Square="square", Transport="transport")
for g in GROUPS:
    TEXT |= {f"Held{g}{a}{b}": f"{g}: {c} success rate of the {d}, percent, held-out policies" for a, d in (("From", "frozen policy"), ("To", "steered policy"), ("Ppo", "better PPO variant")) for b, c in (("Low", "lowest"), ("High", "highest"))}
TEXT |= dict(HeldKnownSuccess="post hoc: rank correlation of the success rate of the frozen policy and the share of failures removed", HeldKnownPartial="post hoc: partial rank correlation of the efficiency of the frozen policy and the share of failures removed, given its success rate")
TEXT |= dict(HeldSmallSteps="H28: steps of at most 30 nats with the second and third seed", HeldSmallCorrelation="H28: correlation of their predicted and measured gains", HeldSmallSlope="H28: their slope through zero", HeldLargeSteps="steps of more than 30 nats, all seeds",
             HeldLargePredicted="mean predicted gain of these steps, s.d.", HeldLargeMeasured="mean measured gain of these steps, s.d.")

TEXT |= dict(HeldIterations="iterations of all runs of our algorithm on the held-out policies", HeldUndone="iterations that scored more than two standard errors below the best earlier controller and were undone", HeldRuns="runs of our algorithm on the held-out policies")
TEXT["HeldErrorShare"] = "post hoc: share of the variance of the correlations measured during training that their standard errors account for, percent"
for g, d in dict(EveryStep="the four policies that replan at every simulator step", Chunk="the eight manipulation policies that execute several actions per decision").items():
    TEXT |= {f"Held{g}{a}": f"mean success rate over {d}, percent: {c}" for a, c in dict(Frozen="frozen policy", Usual="PPO with standard settings", Large="PPO with large batches and a scaled KL limit").items()}
VERSIONS = {"frozen": "Frozen", "version4": "Regression critic", "ours": "Final"}


def scores(folder, p, methods=METHODS):
    """{method: scores of its seeds}"""
    out = {}
    for m in methods:
        files = sorted(folder.glob(f"{p}__{m}.json")) + sorted(folder.glob(f"{p}__{m}__s*.json"))
        if files:
            out[m] = [float(outcomes(json.loads(f.read_text())).mean()) for f in files]
    return out


def row(name, R, binary, methods=METHODS):
    f = (lambda v: f"{100 * v:.1f}") if binary else (lambda v: f"{v:,.0f}".replace(",", "{,}"))
    best, cells = max(R, key=lambda m: np.mean(R[m])), []
    for m in methods:
        if m not in R:
            cells.append("--"); continue
        t = f(np.mean(R[m]))
        t = rf"\textbf{{{t}}}" if m == best or t == f(np.mean(R[best])) else t
        cells.append(t + (rf"{{\scriptsize$\,\pm\,${f(np.std(R[m], ddof=1))}}}" if len(R[m]) > 1 else ""))
    return " & ".join([name, *cells]) + r" \\"


def frame(lines):
    return "\n".join([r"\begin{tabular}{lrrrrrr}", r"\toprule", r" & & \multicolumn{2}{c}{Less noise} & \multicolumn{2}{c}{PPO} & \\", r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}", "Policy & " + " & ".join(METHODS.values()) + r" \\", r"\midrule", *lines, r"\bottomrule", r"\end{tabular}"]) + "\n"


SHORT = {"frozen": "Frozen", "noise0.5": "Half noise", "ppo": "PPO", "ours": "Ours"}


def short(R):
    """The table of the main text: one column for PPO, the variant that is better on average on each policy."""
    R = {p: r | ({"ppo": max((r[m] for m in ("usual", "large") if m in r), key=np.mean)} if "usual" in r or "large" in r else {}) for p, r in R.items()}
    R = {p: {m: v for m, v in r.items() if m in SHORT} for p, r in R.items()}
    B = {p: max(np.mean(v) for v in r.values()) <= 1 for p, r in R.items()}
    lines = [row(NAMES[p], R[p], True, SHORT) for p in NAMES if p in R and B[p]] + [r"\midrule"] + [row(NAMES[p], R[p], False, SHORT) for p in NAMES if p in R and not B[p]]
    return "\n".join([r"\begin{tabular}{lrrrr}", r"\toprule", "Policy & " + " & ".join(SHORT.values()) + r" \\", r"\midrule", *lines, r"\bottomrule", r"\end{tabular}"]) + "\n"


def table(R):
    """The complete table, in the appendix.  ``R``: {policy: {method: scores}}"""
    B = {p: max(np.mean(v) for v in r.values()) <= 1 for p, r in R.items()}
    lines = [row(NAMES[p], R[p], True) for p in NAMES if p in R and B[p]] + [r"\midrule"] + [row(NAMES[p], R[p], False) for p in NAMES if p in R and not B[p]]
    return frame(lines)


def camera_table(R):
    """The three policies with camera images; the same columns, in the appendix."""
    return frame([row(CAMERA[p], R[p], True) for p in CAMERA if p in R])


def versions(R):
    """The nine policies of Y14 with both versions of the algorithm."""
    B = {p: max(np.mean(v) for v in r.values()) <= 1 for p, r in R.items()}
    lines = [row(NAMES[p], R[p], B[p], VERSIONS) for b in (True, False) for p in NAMES if p in R and B[p] == b]
    return "\n".join([r"\begin{tabular}{lrrr}", r"\toprule", "Policy & " + " & ".join(VERSIONS.values()) + r" \\", r"\midrule", *lines, r"\bottomrule", r"\end{tabular}"]) + "\n"


def partial(x, y, z):
    """Rank correlation of x and y, and of z and y, and the partial one of x and y given z."""
    r = lambda a, b: float(np.corrcoef(ranks(a), ranks(b))[0, 1])  # noqa: E731
    a, b, c = r(x, y), r(z, y), r(x, z)
    return a, b, (a - b * c) / ((1 - b ** 2) * (1 - c ** 2)) ** 0.5


def numbers(J):
    """{macro: value} for the text from the judgement (results/y16.json)."""
    f, N = (lambda v: f"{v:.2f}".replace("-", "$-$")), {}
    for k, name in (("beyond_ppo", "HeldBeyond"), ("gain", "HeldGain")):
        N |= {name: f(J[k]["value"]), name + "Low": f(J[k]["ci"][0]), name + "High": f(J[k]["ci"][1])}
    N |= dict(HeldImproved=str(len(J["improved"])), HeldWorse=str(len(J["worse"])), HeldStable=str(sum(J["stable"].values())), HeldSteps=str(J["law"]["n"]), HeldCorrelation=f(J["law"]["correlation"]), HeldSlope=f(J["law"]["slope"]))
    N |= dict(HeldPpoWins=str(sum(c["beyond_ppo"] > 2 * c["beyond_ppo_se"] for c in J["by_policy"].values())), HeldPpoLosses=str(sum(c["beyond_ppo"] < -2 * c["beyond_ppo_se"] for c in J["by_policy"].values())))
    if J.get("before_training"):
        N["HeldKnown"] = f(J["before_training"]["correlation"])
        Q = J["before_training"].get("policies", {})
        if len(Q) > 2:                                               # does the success rate alone tell as much? (added after the first seed of Y16)
            _, a, b = partial([q["r2"] for q in Q.values()], [q["share"] for q in Q.values()], [J["by_policy"][p]["frozen"] for p in Q])
            N |= dict(HeldKnownSuccess=f(a), HeldKnownPartial=f(b))
    for g, start in GROUPS.items():
        for a, k in (("From", "frozen"), ("To", "ours"), ("Ppo", "ppo")):
            v = [100 * c[k] for p, c in J["by_policy"].items() if p.startswith(start)]
            if v:
                N |= {f"Held{g}{a}Low": f"{min(v):.0f}", f"Held{g}{a}High": f"{max(v):.0f}"}
    if J.get("small_steps"):
        big = [s for s in J["steps"] if s["budget"] > 30]
        N |= dict(HeldSmallSteps=str(J["small_steps"]["n"]), HeldSmallCorrelation=f(J["small_steps"]["correlation"]), HeldSmallSlope=f(J["small_steps"]["slope"]), HeldLargeSteps=str(len(big)),
                  HeldLargePredicted=f(np.mean([s["predicted"] for s in big])) if big else "--", HeldLargeMeasured=f(np.mean([s["measured"] for s in big])) if big else "--")
    return N


def replanning(R):
    """Mean success rate of the frozen policy and of both PPO variants, for policies that replan at every step (names ending in h1) and for those that do not."""
    N = {}
    for g, chosen in (("EveryStep", [p for p in R if p.endswith("_h1")]), ("Chunk", [p for p in R if not p.endswith("_h1") and np.mean(R[p]["frozen"]) <= 1])):
        for a, m in (("Frozen", "frozen"), ("Usual", "usual"), ("Large", "large")):
            if chosen and all(m in R[p] for p in chosen):
                N[f"Held{g}{a}"] = f"{100 * np.mean([np.mean(R[p][m]) for p in chosen]):.1f}"
    return N


def error_share(runs):
    """Post hoc: share of the variance of the correlations measured during training (all iterations of all runs) that their standard errors account for."""
    r, se = np.array([(h["r"][0], h["r_se"][0]) for q in runs for h in q["history"] if h.get("r") and np.isfinite(h["r"][0]) and h["r_se"][0] > 0]).T
    return float(min(np.mean(se ** 2) / np.var(r), 1))


def camera_numbers(J):
    """The same from results/y15.json."""
    f = lambda v: f"{v:.2f}".replace("-", "$-$")  # noqa: E731
    return dict(CameraGain=f(J["gain"]["value"]), CameraGainSe=f(J["gain"]["se"]), CameraImproved=str(sum(c["gain"] > 2 * c["gain_se"] for c in J["by_policy"].values())), CameraSteps=str(J["law"]["n"]), CameraCorrelation=f(J["law"]["correlation"]),
                CameraSlope=f(J["law"]["slope"]))


def write(name, N, source, command):
    (ROOT / "paper" / name).write_text("% written by scripts/y14_table.py\n" + "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in N.items()) + "\n")
    register(command, [(k, v, TEXT[k], source) for k, v in N.items()])


def main():
    seen = ROOT / "results/y15.json"
    policies = json.loads((ROOT / "configs/phase3/y16_ours.json").read_text())["policies"]
    R = {p: scores(ROOT / "results/y16_final", p) for p in policies}
    (ROOT / "paper/tables/heldout.tex").write_text(short(R))
    (ROOT / "paper/tables/heldout_full.tex").write_text(table(R))
    N = numbers(json.loads((ROOT / "results/y16.json").read_text()))
    runs = [json.loads(f.read_text()) for f in sorted((ROOT / "results/y16_ours").glob("*.json"))]
    N |= dict(HeldErrorShare=f"{100 * error_share(runs):.0f}", HeldIterations=str(sum(len(r["history"]) for r in runs)), HeldUndone=str(sum(bool(h.get("undone")) for r in runs for h in r["history"])), HeldRuns=str(len(runs)))
    N |= replanning(R)
    write("heldout_numbers.tex", N, "results/y16.json", "python scripts/y14_table.py")
    if (ROOT / "results/y14.json").exists():
        old = json.loads((ROOT / "configs/phase3/y14_ours.json").read_text())["policies"]
        (ROOT / "paper/tables/versions.tex").write_text(versions({p: scores(ROOT / "results/y16_final", p, VERSIONS) for p in old}))
    if seen.exists():
        (ROOT / "paper/tables/camera.tex").write_text(camera_table({p: scores(ROOT / "results/y15_final", p) for p in CAMERA}))
        write("camera_numbers.tex", camera_numbers(json.loads(seen.read_text())), "results/y15.json", "python scripts/y14_table.py (camera)")


if __name__ == "__main__":
    main()
