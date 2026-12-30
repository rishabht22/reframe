"""Stage Y17: the configuration differs from Y16 in the step size only, and the registered rules pass and fail when they should."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts")]
from stage_y17 import judge, numbers, run, table  # noqa: E402

read = lambda f: json.loads((ROOT / f).read_text())  # noqa: E731


def history(scores, undone=()):
    return [dict(score=s, steps=100 if i else 200, sd=0.5) | (dict(undone=True) if i in undone else {}) for i, s in enumerate(scores)]


def test_configurations():
    a, b = read("configs/phase3/y16_ours.json"), read("configs/phase3/y17_fixed.json")
    assert b["settings"] == {"fixed": a["settings"]["ours"] | {"fixed": 12}} and b["seeds"] == [450] and all(a[k] == b[k] for k in ("policies", "common", "variant"))
    assert b["settings"]["fixed"]["fixed"] == read("configs/phase3/x59_ablations.json")["settings"]["fixed"]["fixed"]
    f, g = read("configs/phase3/y16_final.json"), read("configs/phase3/y17_final.json")
    assert f["reference"] == g["reference"] and list(g["methods"]) == ["fixed"] and g["methods"]["fixed"]["within"] == f["methods"]["ours"]["within"]


def test_average_is_weighted_with_the_steps():
    assert abs(run(history([0.2, 0.6, 0.8], {1}))["average"] - 0.45) < 1e-12 and run(history([0.2, 0.6], {1}))["undone"] == 1


def test_rules():
    rule = {f"p{i}": history([0.5, 0.8, 0.9]) for i in range(14)}
    worse = {p: history([0.5, 0.8, 0.6, 0.8][:3], {2} if i < 8 else ()) for i, p in enumerate(rule)}
    J = judge(rule, worse)
    assert J["passed"] == dict(H29=True, H30=True) and J["more"] == 8 and abs(J["average"]["value"] - (0.9 - 0.6) * 0.25 / 0.5) < 1e-12
    assert not judge(rule, worse | dict(p0=history([0.5, 0.8, 0.9])))["passed"]["H29"]                          # seven policies are not enough
    assert not judge(rule | dict(p13=history([0.5, 0.8, 0.6], {2})), worse)["passed"]["H29"]                      # nor eight with one in the other direction
    assert not judge(rule, {p: history([0.5, 0.8, 0.9 + (0.1 if i % 2 else -0.1)]) for i, p in enumerate(rule)})["passed"]["H30"]


def test_numbers_and_table_of_the_paper():
    rule = {f"p{i}": history([0.5, 0.8, 0.9]) for i in range(14)}
    J = judge(rule, {p: history([0.5, 0.8, 0.6], {2} if i < 9 else ()) for i, p in enumerate(rule)})
    J["final"] = dict(value=0.5, ci=[0.4, 0.6])
    for q in J["by_policy"].values():
        q |= dict(final=0.5, final_se=0.04)
    N = {k: v for k, (v, _) in numbers(J).items()}
    assert [N[k] for k in ("FixedRuleUndone", "FixedRuleOf", "FixedStepsUndone", "FixedStepsOf", "FixedMore", "FixedFewer")] == ["0", "42", "9", "42", "9", "0"]
    assert N["FixedAverageGain"] == "0.15" and N["FixedFinalLow"] == "0.40"
    t = table(J, {p: p.upper() for p in rule})
    assert t.count(r"\\") == 16 and r"P0 & 0 of 3 & 1 of 3 & $+0.15$ & $+0.50 \pm 0.04$ \\" in t
