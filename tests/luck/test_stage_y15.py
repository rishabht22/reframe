import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import stage_y15 as y  # noqa: E402


def outcome(p, n=1000, seed=0):
    return (np.random.default_rng(seed).random(n) < p).astype(float)


def run(policy, gain):
    return dict(policy=policy, seed=1, history=[dict(iteration=i, score=0.4 + gain * i, sd=0.5, budget=3.0, binary=True, predicted=0.4 + gain * i + 2 * gain) for i in range(5)])


def test_two_of_three_policies_have_to_improve():
    F = {p: dict(frozen=outcome(.5), ours=outcome(q), usual=outcome(.5), large=outcome(.6)) for p, q in zip("abc", (.8, .7, .5))}
    runs = [run(p, g) for p, g in zip("abc", (0.05, 0.03, 0.0))]
    v = y.verdict(F, runs)
    assert v["passed"] == dict(H21=True, H22=True) and abs(v["law"]["slope"] - 0.5) < 1e-6 and v["by_policy"]["a"]["variant"] == "large"
    F["b"]["ours"] = outcome(.5)
    assert not y.verdict(F, runs)["passed"]["H21"]


def test_the_algorithm_is_that_of_y16():
    a, b = y.read("configs/phase3/y16_ours.json"), y.ours()                      # version 5 since D-075
    assert a["settings"] == b["settings"] and a["common"] == b["common"] and not set(a["seeds"]) & set(b["seeds"])
