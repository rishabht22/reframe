import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from judge_y14 import compare, judge, stable  # noqa: E402


def outcome(p, n=1000, seed=0):
    return (np.random.default_rng(seed).random(n) < p).astype(float)


def run(policy, scores, seed=1):
    h = [dict(iteration=i, score=s, sd=0.5, budget=5.0, binary=True, predicted=s + 0.5 * i * 0.01 + 2 * (scores[min(i + 1, len(scores) - 1)] - s)) for i, s in enumerate(scores)]
    return dict(policy=policy, seed=seed, history=h)


def test_ppo_is_represented_by_its_better_variant():
    r = compare({"a": dict(frozen=outcome(.5), ours=outcome(.8), usual=outcome(.4), large=outcome(.6))})["a"]
    assert r["variant"] == "large" and abs(r["beyond_ppo"] - 0.2 / 0.5) < 0.05 and abs(r["gain"] - 0.3 / 0.5) < 0.05


def test_stability():
    assert stable([.5, .6, .7, .8, .9, .9, .9, .9], True) and not stable([.5, .9, .9, .9, .9, .7, .7, .7], True)
    assert stable([1000, 2000, 3000, 3000, 3000, 3000, 2900, 2900], False) and not stable([1000, 3000, 3000, 3000, 3000, 2500, 2500, 2500], False)


def test_judgement():
    scores = [.5, .6, .7, .75, .8, .8, .8, .8]
    final = {str(i): dict(frozen=outcome(.5), ours=outcome(.8), usual=outcome(.5), large=outcome(.6)) for i in range(9)}
    runs = [run(str(i), scores) for i in range(9)]
    runs[0]["history"][3]["budget"] = 0.0                            # no step, so nothing was predicted
    out = judge(final, runs)
    assert out["passed"] == dict(H16=True, H17=True, H18=True, H19=True) and out["law"]["n"] == 62
    final["3"]["ours"] = outcome(.3)
    out = judge(final, runs[:3] + [run("3", scores[::-1])] + runs[4:])
    assert not out["passed"]["H17"] and out["worse"] == ["3"] and out["passed"]["H19"]


def test_efficiency_before_training_against_the_share_of_failures_removed():
    from judge_y14 import before_training, ranks
    assert list(ranks([3.0, 1.0, 3.0, 2.0])) == [3.5, 1.0, 3.5, 2.0]
    C = dict(a=dict(frozen=0.5, ours=1.0), b=dict(frozen=0.9, ours=0.95), c=dict(frozen=0.2, ours=0.28))   # shares 1, 0.5, 0.1
    q = before_training(C, dict(a=0.2, b=0.03, c=0.001))
    assert abs(q["correlation"] - 1) < 1e-9 and abs(q["policies"]["b"]["share"] - 0.5) < 1e-9
    assert abs(before_training(C, dict(a=0.001, b=0.03, c=0.2))["correlation"] + 1) < 1e-9


def test_rules_for_fourteen_policies():
    from judge_y14 import RULES
    scores = [.5, .6, .7, .75, .8, .8, .8, .8]
    final = {str(i): dict(frozen=outcome(.5), ours=outcome(.8 if i < 10 else .5), usual=outcome(.5), large=outcome(.6)) for i in range(14)}
    runs = [run(str(i), scores) for i in range(14)]
    out = judge(final, runs, rules=RULES["y16"])
    assert out["passed"]["H17"] and out["passed"]["H19"] and not out["passed"]["H18"]     # predicted gains are more than twice the measured ones here
    final["9"]["ours"] = outcome(.5)
    assert not judge(final, runs, rules=RULES["y16"])["passed"]["H17"]


def test_small_steps_of_the_two_later_seeds():
    from judge_y14 import small
    P = [dict(seed=s, budget=b, predicted=p, measured=m) for s, b, p, m in ((451, 10, .2, .2), (451, 30, .4, .3), (452, 5, .1, .1), (452, 31, 4.0, 0.1), (450, 5, 3.0, 0.0))]
    q = small(P)
    assert q["n"] == 3 and abs(q["slope"] - (.04 + .12 + .01) / (.04 + .16 + .01)) < 1e-9 and q["passed"]
    P[0]["measured"], P[1]["measured"] = 0.0, 0.0
    assert not small(P)["passed"]
