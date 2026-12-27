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
