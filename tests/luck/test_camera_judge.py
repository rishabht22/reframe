import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from camera import judge  # noqa: E402


def run(policy, scores, predicted):
    R = [dict(round=i, score=s, sd=0.5, se=0.01, nats=3.0 * i, steps=100, r2=0.01, ci=[0.001, 0.02], predicted=p) for i, (s, p) in enumerate(zip(scores, [*predicted, None]))]
    return dict(policy=policy, seed=0, rounds=R)


def test_rules():
    good = [run("a", (0.5, 0.6, 0.65), (0.61, 0.66)), run("b", (0.4, 0.45, 0.5), (0.45, 0.52)), run("c", (0.1, 0.1, 0.1), (0.1, 0.11))]
    out = judge(good)
    assert out["passed"] == dict(H14=True, H15=True)
    assert out["by_policy"]["a"]["all"] == pytest.approx(0.3) and out["gain"]["value"] == pytest.approx((0.3 + 0.2 + 0) / 3)
    assert out["by_policy"]["a"]["se"] == pytest.approx(0.02 * 2 ** 0.5) and out["gain"]["se"] == pytest.approx(0.02 * 2 ** 0.5 / 3 ** 0.5)
    one = [run("a", (0.5, 0.6, 0.9), (0.61, 0.66)), run("b", (0.4, 0.4, 0.4), (0.5, 0.6)), run("c", (0.1, 0.1, 0.1), (0.3, 0.4))]
    assert judge(one)["passed"] == dict(H14=False, H15=False)            # the mean is large, but only one policy improves
