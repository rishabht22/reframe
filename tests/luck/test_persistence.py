import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from persistence import memory, stretch  # noqa: E402


def test_unrelated_steps_have_no_memory_and_equal_steps_add_up():
    g = np.random.default_rng(0)
    d = g.standard_normal((100, 200, 28))
    assert abs(memory(d)[0]) < 0.02 and abs(stretch(d) - 1) < 0.1
    same = np.repeat(d[:1], 50, 0)
    assert abs(memory(same)[0] - 1) < 1e-9 and abs(stretch(same) - 50) < 1e-6


def test_momentum_stretches_a_walk_by_one_plus_rho_over_one_minus_rho():
    g, d = np.random.default_rng(1), []
    v = np.zeros((50, 28))
    for _ in range(4000):
        v = 0.8 * v + 0.6 * g.standard_normal(v.shape)
        d.append(v)
    d = np.array(d[100:])
    assert abs(memory(d)[0] - 0.8) < 0.02 and 7 < stretch(d) < 11
