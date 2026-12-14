"""Closed-loop tracker: same initial law, opposite gradients. No learning curves."""
import math

import torch

from reframe.examples.controlled import step_map
from reframe.examples.tracking import (feature_apply, fixed_return, gradient_at,
                                       step_feature_gradient0)


def test_step_feature_gradient_formula():
    # d_t = 2 (1 - 2^{-t}), sum_{t=1}^{16} d_t = 30 + 2^{-15}, times 2/16.
    expected = (2.0 / 16.0) * (30.0 + 2.0 ** -15)
    assert abs(step_feature_gradient0() - expected) < 1e-12
    assert abs(expected - 3.75) < 1e-4


def test_gradients_reverse_across_plants():
    origin = torch.zeros(3, dtype=torch.float64)
    n = 65536
    exact = step_feature_gradient0()
    cases = (
        ("feature", "step", 70, exact),
        ("linear", "identity", 71, exact),
    )
    for plant, name, seed, target in cases:
        g = gradient_at(feature_apply(name), origin, plant, n, seed)
        assert abs(float(g[0]) - target) < 0.2, (plant, name, g)
        assert float(g[1:].abs().max()) < 0.15, (plant, name, g)
    for plant, name, seed in (("feature", "identity", 72), ("linear", "step", 73)):
        g = gradient_at(feature_apply(name), origin, plant, n, seed)
        assert float(g.norm()) < 0.15, (plant, name, g)


def test_initial_laws_match():
    origin = torch.zeros(3, dtype=torch.float64)
    for plant, seed in (("feature", 80), ("linear", 81)):
        a = fixed_return(feature_apply("identity"), origin, plant, 65536, seed)
        b = fixed_return(step_map, origin, plant, 65536, seed + 1)
        assert abs(a - b) < 0.05, (plant, a, b)
        assert a < -1.0


def test_one_mean_shift_moves_only_the_aligned_plant():
    # A shift of length sqrt(0.02) along e0 is one KL-target step if the gradient is e0.
    m = torch.tensor([math.sqrt(0.02), 0.0, 0.0], dtype=torch.float64)
    origin = torch.zeros(3, dtype=torch.float64)
    feature_step = fixed_return(step_map, m, "feature", 32768, 90)
    feature_id = fixed_return(feature_apply("identity"), m, "feature", 32768, 91)
    feature_0 = fixed_return(step_map, origin, "feature", 32768, 92)
    assert feature_step > feature_0 + 0.2
    assert feature_step > feature_id + 0.2
    linear_id = fixed_return(feature_apply("identity"), m, "linear", 32768, 93)
    linear_step = fixed_return(step_map, m, "linear", 32768, 94)
    linear_0 = fixed_return(feature_apply("identity"), origin, "linear", 32768, 95)
    assert linear_id > linear_0 + 0.2
    assert linear_id > linear_step + 0.2
