"""Stage Y18: the configuration differs from Y17 in the step size only, and the registered rules pass and fail when they should."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts")]
from stage_y17 import judge as judge_y17  # noqa: E402
from stage_y18 import NATS, informative, judge, numbers, table  # noqa: E402

read = lambda f: json.loads((ROOT / f).read_text())  # noqa: E731


def history(scores, undone=(), r2=()):
    return [dict(score=s, steps=100 if i else 200, sd=0.5, binary=False, rollouts=100, noise=0.01, used=r2[i] if r2 else 0.0, budget=5.0) | (dict(undone=True, budget=0.0) if i in undone else {}) for i, s in enumerate(scores)]


def test_configurations():
    a, b = read("configs/phase3/y17_fixed.json"), read("configs/phase3/y18_small.json")
    assert b["settings"] == {"small": a["settings"]["fixed"] | {"fixed": NATS}} and b["seeds"] == [450] and all(a[k] == b[k] for k in ("policies", "common", "variant"))
    f, g = read("configs/phase3/y17_final.json"), read("configs/phase3/y18_final.json")
    assert f["reference"] == g["reference"] and list(g["methods"]) == ["small"] and "y18_small" in g["methods"]["small"]["file"] and g["methods"]["small"]["within"] == f["methods"]["fixed"]["within"]


def test_small_steps_have_the_average_size_of_the_rule():
    B = [h.get("budget") or 0 for f in (ROOT / "results/y16_ours").glob("*.json") for h in json.loads(f.read_text())["history"][:-1]]
    assert len(B) == 679 and round(sum(B) / len(B)) == NATS


def test_rules():
    rule = {f"p{i}": history([0.5, 0.8, 0.9]) for i in range(14)}
    worse = {p: history([0.5, 0.8, 0.6], {2} if i < 5 else ()) for i, p in enumerate(rule)}
    assert judge(rule, worse)["passed"] == dict(H31=True, H32=True)
    assert not judge(rule, worse | dict(p0=history([0.5, 0.8, 0.9])))["passed"]["H31"]                          # four policies are not enough
    assert not judge(rule | dict(p13=history([0.5, 0.8, 0.6], {2})), worse)["passed"]["H31"]                      # nor five with one in the other direction


def test_informative_separates_the_steps_by_what_the_rule_would_have_done():
    common = dict(nats=1000, per_r2=5000, certain=True)
    J = informative(dict(a=history([0.5, 1.0, 0.75, 0.75], {2}, r2=[0.05, 0.0, 0.0, 0.0]), b=history([0.5, 0.75, 0.75, 0.75], (), r2=[0.05, 0.005, 0.02, 0.0])), common)
    assert J["moves"]["n"] == 3 and J["moves"]["undone"] == 0 and abs(J["moves"]["gain"] - (1.0 + 0.5 + 0.0) / 3) < 1e-12
    assert J["stays"]["n"] == 2 and J["stays"]["undone"] == 1 and abs(J["stays"]["gain"] + 0.25) < 1e-12
    assert J["policies"] == 2 and abs(J["difference"]["value"] - ((1.0 + 0.5) + (0.25 - 0.0)) / 2) < 1e-12


def test_numbers_and_table_of_the_paper():
    rule = {f"p{i}": history([0.5, 0.8, 0.9]) for i in range(14)}
    small, fixed = ({p: history([0.5, 0.8, 0.6], {2} if i < k else ()) for i, p in enumerate(rule)} for k in (6, 9))
    A, B = judge_y17(rule, fixed), judge(rule, small)
    split = dict(moves=dict(n=10, undone=1, gain=0.05, gain_se=0.02), stays=dict(n=40, undone=6, gain=-0.004, gain_se=0.02), difference=dict(value=0.06, ci=[-0.01, 0.13]))
    B |= dict(final=dict(value=0.1, ci=[0.0, 0.2]), informative={"12": split, str(NATS): split})
    for J, v in ((A, 0.5), (B, -0.1)):
        for q in J["by_policy"].values():
            q |= dict(final=v, final_se=0.04)
    N = {k: v for k, (v, _) in numbers(B).items()}
    assert [N[k] for k in ("SmallUndone", "SmallOf", "SmallMore", "SmallFewer", "SmallFinalGain")] == ["6", "42", "6", "0", "0.10"]
    assert (N["SplitFiveMovesUndone"], N["SplitFiveStaysUndone"], N["SplitTwelveStaysGain"], N["SplitTwelveLow"]) == ("10", "15", "0.00", "-0.01")
    t = table(A, B, {p: p.upper() for p in rule})
    assert t.count(r"\\") == 16 and r"P0 & 0 of 3 & 1 of 3 & 1 of 3 & $+0.15$ & $+0.15$ & $-0.10 \pm 0.04$ & $+0.50 \pm 0.04$ \\" in t
