#!/usr/bin/env python3
"""Numbers and learning curves for the draft of 27 December (paper/draft.tex), taken from runs that are still going on.  Development policies, one seed.

    python scripts/draft.py snapshot     # copies the curves of the runs from artifacts/ to results/draft/
    python scripts/draft.py write        # paper/draft_numbers.tex and paper/figures/dev_curves.pdf from results/draft/
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "scripts/figures")]
OUT = ROOT / "results/draft"
CAN, HOP, SQU = "can_dppo_e5000", "hopper", "square_dsrl_td100_e3000"
STEERING = {(CAN, "ours"): "x35_step_rule/{}__law__s350", (HOP, "ours"): "x35_step_rule/{}__law__s350", (SQU, "ours"): "x35_step_rule/{}__law__s350", (CAN, "fixed"): "x32_shift/{}__n12__s347", (HOP, "fixed"): "x32_shift/{}__n12__s347",
            (SQU, "small"): "x29_select/{}__select__s344"}
DSRL = {CAN: "x34_dsrl_na/{}__s349", HOP: "x28_dsrl_na/{}__s343"}


def snapshot():
    import torch
    OUT.mkdir(parents=True, exist_ok=True)
    for (p, m), f in STEERING.items():
        h = json.loads((ROOT / "artifacts/phase3" / f.format(p) / "history.json").read_text())
        h = [{k: q.get(k) for k in ("score", "se", "nats", "budget", "r2", "rollouts")} | dict(steps=q["steps"]) for q in h]
        (OUT / f"{p}__{m}.json").write_text(json.dumps(dict(run=f.format(p), history=h)))
    for p, f in DSRL.items():
        e = torch.load(ROOT / "artifacts/phase3" / f"{f.format(p)}.resume.pt", weights_only=False)["v"]["evals"]
        (OUT / f"{p}__dsrl.json").write_text(json.dumps(dict(run=f.format(p), evals=[{k: q[k] for k in ("steps", "score", "outcomes")} for q in e])))


def write():
    from curves import curve, draw
    R = {(p, m): curve(json.loads((OUT / f"{p}__{m}.json").read_text()), "evaluations" if m == "dsrl" else "iterations")
         for p, m in [*STEERING, *((p, "dsrl") for p in DSRL)]}
    pc, ret, M = (lambda v: f"{100 * v:.1f}"), (lambda v: f"{v:,.0f}".replace(",", "{,}")), (lambda v: f"{v / 1e6:.2f}")
    N = {}
    for (p, m), (x, y, _) in R.items():
        f, i = pc if p != HOP else ret, int(y.argmax())
        name = "Dev" + {CAN: "Can", HOP: "Hopper", SQU: "Square"}[p] + m.capitalize()
        N |= {name + "From": f(y[0]), name + "Best": f(y[i]), name + "BestAt": M(x[i]), name + "Last": f(y[-1]), name + "LastAt": M(x[-1])}
    h = json.loads((OUT / f"{CAN}__ours.json").read_text())["history"]
    N["DevCanOursRollouts"] = f"{sum(q['rollouts'] for q in h[:int(R[CAN, 'ours'][1].argmax())]):,}".replace(",", "{,}")
    lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in N.items()]
    (ROOT / "paper/draft_numbers.tex").write_text("% written by scripts/draft.py\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))
    names = {"ours": "Ours", "fixed": "Fixed steps", "dsrl": "DSRL-style"}
    spec = dict(budget=1_200_000, width=3.25, png=True, policies={CAN: "Can e5000", HOP: "Hopper"},
                methods={names["ours"]: dict(color="#257de0"), names["fixed"]: dict(color="#f47230"), names["dsrl"]: dict(color="#00b894")})
    draw(spec, {p: {names[m]: [R[p, m]] for m in names} for p in (CAN, HOP)}, ROOT / "paper/figures/dev_curves.pdf")


if __name__ == "__main__":
    dict(snapshot=snapshot, write=write)[sys.argv[1]]()
