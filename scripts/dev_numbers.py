#!/usr/bin/env python3
"""Numbers and the ablation table of the development policies for the paper.

    python scripts/dev_numbers.py        # paper/dev_numbers.tex, paper/tables/ablations.tex and the entries of claim_manifest.json

Complete runs: the final algorithm (the stage named in configs/phase3/y16_ours.json, seeds 351 and 352), its ablations (X59), and its forerunners with the critic of version 4 (X47 `pull`) and with less training (X53).  Step size: the measurements of X60, or of X40 as long as X60 does not exist.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "scripts/figures")]
import numpy as np  # noqa: E402
from choose import stability  # noqa: E402
from claims import register  # noqa: E402
from curves import curve, summary  # noqa: E402
from step_response import chosen  # noqa: E402

POLICIES = {"can_dppo_e5000": ("Can e5000", "Can"), "square_dsrl_td100_e3000": ("Square td100", "Square"), "hopper": ("Hopper", "Hopper")}
STAGE = json.loads((ROOT / "configs/phase3/y16_ours.json").read_text())["variant"].split("/")[0]
VARIANTS = {"Final algorithm": (STAGE + "/{}__final__s351", STAGE + "/{}__final__s352"), "Steps of 12 nats": ("x59_ablations/{}__fixed__s351",), "Full steps": ("x59_ablations/{}__full__s351",), "No KL cost to $p_0$": ("x59_ablations/{}__nopull__s351",),
            "Proposals from $p_0$": ("x59_ablations/{}__noshift__s351",), "Regression critic": ("x47_newest/{}__pull__s351",), "Short training": ("x53_td/{}__td__s351",)}
STEPS = "results/x60_step_response" if (ROOT / "results/x60_step_response").exists() else "results/x40_step_response"
BUDGET = 1e6


def shares(per_r2=5000):
    """For every measurement of X60: the gain at the budget of our rule (linear between the measured sizes on the scale log(1 + nats)), divided by the largest measured gain."""
    out = []
    for f in sorted((ROOT / STEPS).glob("*.json")):
        d = json.loads(f.read_text())
        x = np.log1p([float(v) for v in d["results"]])
        y = np.array([v["score"] for v in d["results"].values()])
        out.append(float((np.interp(np.log1p(chosen(d, per_r2)), x, y) - y[0]) / (y.max() - y[0])))
    return out


def sharper(files):
    """Median over all iterations of the standard error of a correlation, 1 / sqrt(rollouts), divided by that of the decision-wise estimate."""
    H = [h for f in files for h in json.loads(f.read_text())["history"] if h.get("r_se")]
    return float(np.median([h["rollouts"] ** -0.5 / h["r_se"][0] for h in H]))


def first_step(policy):
    """First iteration: the tested size with the best score, and the scores (percent or return) of no step and of the largest step."""
    q = json.loads((ROOT / f"{STEPS}/{policy}__q0.json").read_text())["results"]
    return max(q, key=lambda k: q[k]["score"]), q["0"]["score"], q[max(q, key=float)]["score"]


OWN, PUBLISHED = "results/x28_dsrl_na/hopper__s343.json", "results/published/dsrl.json"


def describe(r):
    """One run: start, mean of the last four iterations, steps until 95% of that improvement was reached first, average over the budget divided by the start."""
    x, y, _ = curve(r, "iterations")
    level = float(y[-4:].mean())
    q = summary(x, y, BUDGET)
    return dict(start=float(y[0]), level=level, steps=float(x[np.argmax(y >= y[0] + 0.95 * (level - y[0]))]), ratio=q["average"] / y[0], covered=q["covered"], stable=stability(y, r["history"][0]["binary"])["stable"], undone=sum(bool(h.get("undone")) for h in r["history"]), iterations=len(r["history"]))


def main():
    N, C = dict(StepRuleShare=f"{100 * np.mean(shares()):.0f}"), [("StepRuleShare", "gain at the step size of our rule, percent of the best measured gain, mean over the measurements", STEPS + "/")]
    R = {}
    for v, files in VARIANTS.items():
        for p in POLICIES:
            F = [ROOT / "results" / (f.format(p) + ".json") for f in files]
            R[v, p] = [describe(json.loads(f.read_text())) for f in F if f.exists()]
    f = lambda p, v: f"{v:,.0f}".replace(",", "{,}") if p == "hopper" else f"{100 * v:.1f}"  # noqa: E731
    for p, (_, short) in POLICIES.items():
        q = R["Final algorithm", p]
        text = dict(From="score of the frozen policy in the first iteration", Level="score, mean of the last four iterations", Steps="million simulator steps until 95% of the improvement", Runs="number of runs")
        C += [(f"Dev{short}{k}", f"final algorithm on {p}: {t}", ", ".join(f"results/{v.format(p)}.json" for v in VARIANTS["Final algorithm"][: len(q)])) for k, t in text.items()]
        N |= {f"Dev{short}{k}": t for k, t in dict(From=f(p, np.mean([a["start"] for a in q])), Level=f(p, np.mean([a["level"] for a in q])), Steps=f"{np.mean([a['steps'] for a in q]) / 1e6:.2f}", Runs=str(len(q))).items()}
        N[f"Sharper{short}"] = f"{sharper([ROOT / 'results' / (v.format(p) + '.json') for v in VARIANTS['Final algorithm'][: len(q)]]):.1f}"
        C.append((f"Sharper{short}", f"final algorithm on {p}: 1/sqrt(rollouts) divided by the standard error of the decision-wise efficiency, median over iterations", C[-1][2]))
    for k, v, t in (("Rule", "Final algorithm", "the final algorithm"), ("Fixed", "Steps of 12 nats", "steps of 12 nats"), ("Full", "Full steps", "full steps")):
        q = [a for p in POLICIES for a in R[v, p]]
        if q:
            N |= {f"Undone{k}": str(sum(a["undone"] for a in q)), f"Undone{k}Of": str(sum(a["iterations"] for a in q)), f"Undone{k}Runs": str(len(q))}
            C += [(f"Undone{k}{b}", f"runs with {t} on Can e5000, Square td100 and Hopper: {c}", ", ".join(f"results/{f.format(p)}.json" for f in VARIANTS[v] for p in POLICIES)) for b, c in (("", "undone iterations"), ("Of", "all iterations"), ("Runs", "number of runs"))]
    for p in ("can_dppo_e5000", "hopper"):
        short, (size, none, most) = POLICIES[p][1], first_step(p)
        N |= {f"FirstBest{short}": size, f"FirstNone{short}": f(p, none), f"FirstMost{short}": f(p, most)}
        C += [(f"First{k}{short}", f"first step on {p}: {t}", f"{STEPS}/{p}__q0.json") for k, t in {"Best": "best of the four tested KL budgets", "None": "score without a step", "Most": "score at 200 nats"}.items()]
    own = json.loads((ROOT / OWN).read_text())                        # our implementation of DSRL on Hopper against the published curve
    for k, (x, y, _) in dict(Own=(*zip(*((e["steps"], e["score"]) for e in own["evals"])), None), Published=curve(json.loads((ROOT / PUBLISHED).read_text())["curves"]["hopper"]["DSRL"], "published")).items():
        for b, v, t in (("End", np.interp(BUDGET, x, y), "return after 1.0M steps"), ("Third", np.interp(3e5, x, y), "return after 0.3M steps")):
            N[f"Dsrl{k}{b}"] = f("hopper", v)
            C.append((f"Dsrl{k}{b}", f"DSRL on Hopper, {'our implementation' if k == 'Own' else 'published curve'}: {t}", OWN if k == "Own" else PUBLISHED))
    (ROOT / "paper/dev_numbers.tex").write_text("% written by scripts/dev_numbers.py\n" + "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in N.items()) + "\n")
    register("python scripts/dev_numbers.py", [(k, N[k], t, f) for k, t, f in C])
    for p in POLICIES:                                                # the ablations share their first rollouts with the first run; the second run shows how much runs differ
        R["Final algorithm", p], R["Second seed", p] = R["Final algorithm", p][:1], R["Final algorithm", p][1:]
    L = []
    for v in ["Final algorithm", "Second seed", *list(VARIANTS)[1:]]:
        cells = []
        for p in POLICIES:
            q = R[v, p]
            cells += [f(p, np.mean([a["level"] for a in q])) + ("" if all(a["stable"] for a in q) else r"$^\dagger$"), f"{np.mean([a['ratio'] for a in q]):.2f}"] if q else ["--", "--"]
        U = [a["undone"] for p in POLICIES for a in R[v, p]]
        L.append(" & ".join([v, *cells, f"{np.mean(U):.1f}" if all(R[v, p] for p in POLICIES) else "--"]) + r" \\")
    head = " & ".join(rf"\multicolumn{{2}}{{c}}{{{t}}}" for t, _ in POLICIES.values())
    (ROOT / "paper/tables/ablations.tex").write_text("\n".join([r"\begin{tabular}{lrrrrrrr}", r"\toprule", " & " + head + r" & Un- \\", r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}", "Variant" + r" & Final & Avg." * 3 + r" & done \\", r"\midrule", *L[:2], r"\midrule", *L[2:], r"\bottomrule", r"\end{tabular}"]) + "\n")
    print((ROOT / "paper/dev_numbers.tex").read_text(), (ROOT / "paper/tables/ablations.tex").read_text(), [round(v, 2) for v in shares()])


if __name__ == "__main__":
    main()
