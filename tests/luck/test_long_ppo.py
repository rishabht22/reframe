"""Rounds are compared with the better of two PPO settings that get the same number of simulator steps."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from long_ppo import average, compare, setting  # noqa: E402


def test_the_budget_leaves_out_the_last_evaluation():
    s = setting("p", [dict(steps=400_000), dict(steps=600_000), dict(steps=5)], decisions=150, steps_per_decision=4)
    u, g = s["p__usual"]["train"], s["p__large"]["train"]
    assert u["budget"] == g["budget"] == 1_000_000 and "target_kl" not in u and 6 * u["eval_every"] >= u["budget"]
    assert g["target_kl"] == pytest.approx(30 / (200 * 150), rel=0.01)
    assert g["decisions_per_update"] == 4 * g["minibatch"] and g["decisions_per_update"] % 8 == 0
    assert 1_000_000 / 4 / g["decisions_per_update"] == pytest.approx(200, rel=0.02)


def test_ppo_counts_with_its_better_setting():
    a = dict(rounds=(0.9, 0.01), usual=(0.5, 0.02), large=(0.7, 0.02))
    b = dict(rounds=(0.6, 0.01), usual=(0.6, 0.02), large=(0.2, 0.02))
    r = compare(dict(a=a, b=b))
    assert r["by_policy"]["a"]["best"] == "large" and r["by_policy"]["b"]["best"] == "usual"
    assert r["value"] == pytest.approx(0.1) and r["se"] == pytest.approx((2 * 0.01 ** 2 + 2 * 0.02 ** 2) ** 0.5 / 2) and r["passed"]
    assert not compare(dict(b=b))["passed"]


def test_two_seeds_are_averaged_before_the_better_setting_is_chosen():
    a = dict(p=dict(rounds=(0.8, 0.03), usual=(0.9, 0.03), large=(0.6, 0.03), best="usual"))
    b = dict(p=dict(rounds=(0.6, 0.04), usual=(0.1, 0.04), large=(0.6, 0.04), best="large"))
    m = average([a, b])
    assert m["p"]["rounds"] == (pytest.approx(0.7), pytest.approx(0.025)) and m["p"]["usual"][0] == pytest.approx(0.5)
    assert compare(m)["by_policy"]["p"]["best"] == "large"
