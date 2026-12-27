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
