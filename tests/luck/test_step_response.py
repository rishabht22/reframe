import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from iterate import certain  # noqa: E402
from step_response import rescaled  # noqa: E402


def test_only_the_newest_critic_is_rescaled():
    c = SimpleNamespace(weights=np.r_[np.full(3, 0.5), np.full(3, 0.2)].astype(np.float32))
    old = c.weights
    assert np.allclose(rescaled(c, 3, 1.5).weights, [0.5] * 6) and np.allclose(old[3:], 0.2)


def test_budget_of_certain_success():
    p, r2 = 0.45, 0.044
    c = certain(p, r2)
    assert p + np.sqrt(2 * c * r2 * p * (1 - p)) == pytest.approx(1.0)
    assert certain(0.5, 0.0) == float("inf") and certain(1.0, 0.1) == 0.0
