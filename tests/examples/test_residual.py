"""Analytic residual map. No training."""
import math

import torch

from reframe.examples.residual import (D, exact_path, identity_apply, population,
                                       residual_step, reward_mixed, step_gain)


def test_residual_reward_is_two_coordinates():
    z = torch.tensor([[0.4, -0.7, 0.2, 0.5, 0.0, 0.0, 0.0, 0.0],
                      [0.4, -0.7, -0.3, 0.5, 1.0, 0.0, 0.0, 0.0]], dtype=torch.float64)
    r = reward_mixed(residual_step(z))
    assert torch.allclose(r, z[:, 0] + z[:, 1])


def test_gradients_at_the_origin():
    origin = torch.zeros(D, dtype=torch.float64)
    j, g = population("identity", origin)
    assert float(j) == 0.0
    assert torch.allclose(g, torch.tensor([1.0, 0, 0, 0, 0, 0, 0, 0], dtype=torch.float64))
    j, g = population("residual", origin)
    assert float(j) == 0.0
    assert torch.allclose(g[:2], torch.ones(2, dtype=torch.float64))
    assert float(g[2:].abs().sum()) == 0.0


def test_exact_paths():
    identity = exact_path("identity", 40)
    residual = exact_path("residual", 40)
    assert abs(identity[40] - 40 * math.sqrt(0.02)) < 1e-9
    assert abs(residual[40] - 40 * step_gain()) < 1e-9
    assert residual[5] > identity[5] + 0.2
    assert residual[40] > identity[40] + 2.0


def test_residual_preserves_the_standard_normal():
    g = torch.Generator().manual_seed(0)
    z = torch.randn(200000, D, generator=g, dtype=torch.float64)
    a = residual_step(z)
    # Same law as z at the origin: mean near 0, covariance near I.
    assert float(a.mean(0).abs().max()) < 0.01
    cov = (a.T @ a) / a.shape[0]
    assert float((cov - torch.eye(D, dtype=torch.float64)).abs().max()) < 0.02
    # The reward law matches the identity at mu = 0.
    r_id = reward_mixed(identity_apply(z))
    r_res = reward_mixed(a)
    assert abs(float(r_id.mean() - r_res.mean())) < 0.01
    assert abs(float(r_id.var() - r_res.var())) < 0.02
