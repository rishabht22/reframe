"""Closed forms for the phase-2 controlled example. Fast; no robot data."""
from pathlib import Path
import math

import torch

from reframe.examples.controlled import (D, Phi, action_moments, analytic_value_grad,
                                         axis_basis, eye_basis, folded_mean, kl_step,
                                         reward_sign, run_analytic, sample_score,
                                         smooth_map, step_map)
from reframe.transforms import PairRotationLayer


def _fd(map_name, reward_name, m, eps=1e-6):
    g = []
    for i in range(D):
        e = torch.zeros(D, dtype=torch.float64)
        e[i] = eps
        jp, _ = analytic_value_grad(map_name, reward_name, m + e)
        jm, _ = analytic_value_grad(map_name, reward_name, m - e)
        g.append((jp - jm) / (2 * eps))
    return torch.stack(g)


def test_closed_forms_match_finite_differences():
    m = torch.tensor([0.3, -0.2, 0.4], dtype=torch.float64)
    origin = torch.zeros(D, dtype=torch.float64)
    for map_name in ("identity", "step"):
        for reward in ("sign", "sign_orth", "product", "linear"):
            _, g = analytic_value_grad(map_name, reward, m)
            assert torch.allclose(g, _fd(map_name, reward, m), atol=1e-6, rtol=1e-5)
    # known values at the origin
    j, g = analytic_value_grad("step", "sign", origin)
    assert float(j) == 0.0 and torch.allclose(g, torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64))
    j, g = analytic_value_grad("identity", "sign", origin)
    assert float(j) == 0.0 and float(g.norm()) == 0.0
    j, g = analytic_value_grad("step", "product", origin)
    assert abs(float(g[0]) - math.sqrt(2 / math.pi)) < 1e-12
    assert float(folded_mean(torch.tensor(0.0, dtype=torch.float64))) == float(g[0])


def test_axis_controller_stays_at_zero_and_step_climbs():
    delta, n = 0.01, 4
    target = n * math.sqrt(2 * delta)
    got = run_analytic("step", "sign", eye_basis(), torch.zeros(3), n, delta)
    assert abs(got["J"][-1] - target) < 1e-9
    assert all(k == delta for k in got["step_kl"])
    stuck = run_analytic("identity", "sign", eye_basis(), torch.zeros(3), n, delta)
    assert stuck["J"][-1] == 0.0 and sum(stuck["step_kl"]) == 0.0
    axis = run_analytic("identity", "sign", axis_basis(0), torch.zeros(1), n, delta)
    assert axis["J"][-1] == 0.0
    k1 = run_analytic("step", "sign", axis_basis(0), torch.zeros(1), n, delta)
    assert abs(k1["J"][-1] - target) < 1e-9
    # the step map is an equilibrium on a linear reward
    null = run_analytic("step", "linear", eye_basis(), torch.zeros(3), n, delta)
    assert null["J"][-1] == 0.0
    plain = run_analytic("identity", "linear", eye_basis(), torch.zeros(3), n, delta)
    assert abs(plain["J"][-1] - target) < 1e-9


def test_zero_gradient_spends_no_kl_and_a_unit_gradient_spends_delta():
    mu = torch.zeros(3, dtype=torch.float64)
    out, spent = kl_step(mu, torch.zeros(3), 0.01)
    assert spent == 0.0 and torch.equal(out, mu)
    out, spent = kl_step(mu, torch.tensor([3.0, 0.0, 0.0], dtype=torch.float64), 0.01)
    assert spent == 0.01
    assert abs(float(out[0]) - math.sqrt(0.02)) < 1e-12


def test_maps_preserve_standard_normal_and_roundtrip():
    mean, cov = action_moments(step_map, 80_000, 0)
    assert float(mean.abs().max()) < 0.02
    assert float((cov - torch.eye(3)).abs().max()) < 0.03
    z = torch.randn(128, 3, dtype=torch.float64)
    assert torch.allclose(step_map(step_map(z)), z)
    # sign reward collapses to z0 under the step map
    assert torch.allclose(reward_sign(step_map(z)), z[:, 0])
    s = smooth_map(z, 10.0)
    # inverse rotation by the same angle, recomputed on the output (radius and w unchanged)
    alpha = math.pi * torch.tanh(10.0 * torch.relu(-s[:, 2]))
    c, sn = torch.cos(alpha), torch.sin(alpha)
    back = s.clone()
    back[:, 0] = c * s[:, 0] + sn * s[:, 1]
    back[:, 1] = -sn * s[:, 0] + c * s[:, 1]
    assert torch.allclose(back, z, atol=1e-10)
    layer = PairRotationLayer(3, [(0, 1)], [2], zero_init=False, last_scale=1.0, seed=3).double()
    x = layer(z)
    assert torch.allclose(layer.inverse(x), z, atol=1e-8)


def test_tanh_readout_identity_is_flat_and_step_is_not():
    from reframe.geometry.energy import map_loss
    from reframe.examples.controlled import reward_tanh_sign, step_map
    n = 200_000
    x = torch.randn(1, n, 3, dtype=torch.float64)
    b = reward_tanh_sign(x).unsqueeze(-1)
    class Id(torch.nn.Module):
        def forward(self, z, obs=None):
            return z
        def inverse(self, x, obs=None, return_angles=False):
            return (x, []) if return_angles else x
    class Step(torch.nn.Module):
        def forward(self, z, obs=None):
            return step_map(z)
        def inverse(self, x, obs=None, return_angles=False):
            y = step_map(x)
            return (y, []) if return_angles else y
    _, st_id = map_loss(Id(), x, b, eps=0.0, lam=0.0)
    _, st_step = map_loss(Step(), x, b, eps=0.0, lam=0.0)
    assert abs(st_id["rho_hat"]) < 0.02
    assert st_step["rho_hat"] > 0.3


def test_identity_ridge_in_six_dimensions_finishes_near_four():
    import importlib.util
    path = Path(__file__).resolve().parents[2] / "scripts" / "run_p2d_layout.py"
    spec = importlib.util.spec_from_file_location("run_p2d_layout", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    curve = mod.identity_ridge(6, 0, 2, 40, 0.01, 0.001)
    assert 3.9 < curve[-1] < 4.1


def test_sign_energy_loss_backpropagates():
    from reframe.geometry.energy import map_loss
    layer = PairRotationLayer(3, [(0, 1)], [2], zero_init=True, seed=0)
    x = torch.randn(1, 64, 3)
    b = (reward_sign(x) - reward_sign(x).mean()).unsqueeze(-1)
    loss, _ = map_loss(layer, x, b, eps=0.0, lam=0.0)
    loss.backward()
    assert torch.isfinite(loss)
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in layer.parameters())


def test_max_check_is_enforced():
    import importlib.util
    path = Path(__file__).resolve().parents[2] / "scripts" / "run_controlled_adapt.py"
    spec = importlib.util.spec_from_file_location("run_controlled_adapt", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rows = [{"reward": "sign", "interface": "identity_ridge", "protocol": "stochastic",
             "J": [0.0, 0.5]}]
    low = mod.score(rows, [{"id": "a", "reward": "sign", "interface": "identity_ridge",
                            "protocol": "stochastic", "index": 1, "reduce": "mean", "max": 0.45}], 1, 0.01)
    high = mod.score(rows, [{"id": "b", "reward": "sign", "interface": "identity_ridge",
                             "protocol": "stochastic", "index": 1, "reduce": "mean", "max": 0.6}], 1, 0.01)
    assert low[0]["pass"] is False and high[0]["pass"] is True


def test_score_estimate_recovers_the_step_gradient():
    m = torch.zeros(3, dtype=torch.float64)
    _, g = sample_score(m, step_map, reward_sign, 60_000, torch.Generator().manual_seed(2))
    assert torch.allclose(g, torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64), atol=0.04)
    # identity sign reward: population gradient is 0, and Phi is the standard cdf
    assert abs(float(Phi(torch.tensor(0.0))) - 0.5) < 1e-15
