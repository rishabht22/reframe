"""Step size from the efficiency."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from iterate import budget  # noqa: E402


def test_fixed_and_guarded():
    assert budget(dict(nats=3), -0.1) == 3 and budget(dict(nats=3, guard=True), -0.1) == 0 and budget(dict(nats=3, guard=True), 0.1) == 3


@pytest.mark.parametrize("r2", [0.001, 0.01, 0.02])
def test_the_step_maximises_gain_minus_cost(r2):
    k, sd = 480, 0.4
    c = np.linspace(0, 60, 600001)
    best = c[np.argmax(sd * np.sqrt(2 * c * r2) - sd / np.sqrt(2 * k) * c)]
    assert budget(dict(nats=100, per_r2=k), r2) == pytest.approx(best, rel=1e-2)


def test_limits():
    assert budget(dict(nats=12, per_r2=480), 0.5) == 12 and budget(dict(nats=12, per_r2=480), -0.02) == 0


def test_average_step_without_a_signal():
    """Outcome and critic are independent: the average step is k / (2 N)."""
    g, N = np.random.default_rng(0), 200
    y, z = g.normal(size=(20000, N)), g.normal(size=(20000, N))
    y, z = y - y.mean(1, keepdims=True), z - z.mean(1, keepdims=True)
    r = (y * z).sum(1) / np.sqrt((y ** 2).sum(1) * (z ** 2).sum(1))
    assert np.mean([budget(dict(nats=1e9, per_r2=480), np.sign(q) * q * q) for q in r]) == pytest.approx(480 / (2 * N), rel=0.05)
