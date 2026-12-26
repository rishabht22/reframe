import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from walk import growth  # noqa: E402


def test_growth_is_one_for_a_random_walk_and_two_for_a_straight_line():
    r = np.random.default_rng(0)
    steps = r.standard_normal((200, 5000)) / 5000 ** 0.5
    walk = 0.5 * (np.cumsum(steps, 0) ** 2).sum(1)
    line = 0.5 * (np.cumsum(np.repeat(steps[:1], 200, 0), 0) ** 2).sum(1)
    assert abs(growth(walk) - 1) < 0.05 and abs(growth(line) - 2) < 1e-6
