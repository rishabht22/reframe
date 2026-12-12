"""Strict separation: b = w * v1 in D = 3 has zero energy for every linear map but 2/pi for a
pair rotation by alpha(w) = pi 1[w<0]; identity init is a stationary point of eq. 8."""
import math
import os

import pytest
import torch
from scipy import integrate

torch.set_num_threads(min(6, int(os.environ.get("OMP_NUM_THREADS", 6))))
from reframe.geometry import gradient_estimate, inverse_noise, map_loss
from reframe.transforms import FixedOrthogonalMap, PairRotationLayer


class AngleOfW(torch.nn.Module):
    """Rotate (x0, x1) by fn(x2, r2) where r2 = x0^2 + x1^2 (exact preserving map, hand-made angle)."""

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def _rot(self, z, sign):
        r2 = z[..., 0] ** 2 + z[..., 1] ** 2
        a = sign * self.fn(z[..., 2], r2)
        c, s = torch.cos(a), torch.sin(a)
        return torch.stack([c * z[..., 0] - s * z[..., 1], s * z[..., 0] + c * z[..., 1], z[..., 2]], -1)

    def forward(self, z, obs=None):
        return self._rot(z, 1.0)

    def inverse(self, x, obs=None):
        return self._rot(x, -1.0)


def rho_mc(T, n=4_000_000, seed=0):
    x = torch.randn(1, n, 3, generator=torch.Generator().manual_seed(seed), dtype=torch.double)
    b = (x[..., 2] * x[..., 0]).unsqueeze(-1)
    z = inverse_noise(T, x)
    h = torch.einsum("gnd,gnq->gnqd", z, b)[0, :, 0]       # per-sample z b
    g = h.mean(0)
    se2 = (h.var(0, unbiased=True) / n).sum().item()
    return float((g ** 2).sum()), math.sqrt(se2) * 2 * float(g.norm())   # delta-method SE of |g|^2


def test_linear_maps_have_zero_energy_and_step_layer_has_two_over_pi():
    for T in (AngleOfW(lambda w, r2: torch.zeros_like(w)), FixedOrthogonalMap(3, seed=4).double()):
        rho, se = rho_mc(T)
        assert abs(rho) < 6e-3
    rho, se = rho_mc(AngleOfW(lambda w, r2: math.pi * (w < 0).to(w.dtype)))
    assert abs(rho - 2 / math.pi) < 5 * se + 1e-3, (rho, se)


def test_quadrature_matches_and_tanh_angle_approaches_supremum():
    phi = lambda w: math.exp(-w * w / 2) / math.sqrt(2 * math.pi)

    def rho(alpha):
        re = integrate.quad(lambda w: w * math.cos(alpha(w)) * phi(w), -12, 12, points=[0.0], limit=400)[0]
        im = integrate.quad(lambda w: w * math.sin(alpha(w)) * phi(w), -12, 12, points=[0.0], limit=400)[0]
        return re * re + im * im
    assert rho(lambda w: math.pi * (w < 0)) == pytest.approx(2 / math.pi, abs=1e-9)
    vals = [rho(lambda w, c=c: math.pi * math.tanh(c * max(-w, 0.0))) for c in (1, 3, 10, 30, 100)]
    assert all(a < b for a, b in zip(vals, vals[1:])) and vals[-1] > 0.633
    assert all(v < 2 / math.pi for v in vals)


def test_no_angle_function_of_w_and_radius_beats_two_over_pi():
    """sup over alpha(w, r) is 2/pi: random smooth angles stay below (MC, with the error bar)."""
    torch.manual_seed(0)
    best = 0.0
    for k in range(12):
        a = torch.randn(4) * 2
        fn = lambda w, r2, a=a: math.pi * torch.tanh(a[0] * w + a[1] * r2 + a[2] * w * r2 + a[3])
        rho, se = rho_mc(AngleOfW(fn), n=400_000, seed=k)
        assert rho < 2 / math.pi + 5 * se + 2e-3
        best = max(best, rho)
    # near-optimal angle with extra radius dependence: still below the bound, and close to it (non-vacuous)
    fn = lambda w, r2: math.pi * (w < 0).to(w.dtype) + 0.2 * torch.tanh(r2 - 2)
    rho, se = rho_mc(AngleOfW(fn), n=1_000_000, seed=99)
    assert 0.5 < rho < 2 / math.pi + 5 * se


def test_identity_init_is_stationary_for_even_reward_but_perturbed_start_is_not():
    """Population gradient of the energy vanishes at T = id for b = w v1 (zero linear projection),
    so the minibatch gradient is pure noise ~ N^{-1/2}; a small random last layer has an O(1) gradient."""
    def gnorm(layer, n, seed):
        g = torch.Generator().manual_seed(seed)
        x = torch.randn(1, n, 3, generator=g)
        b = (x[..., 2] * x[..., 0]).unsqueeze(-1)
        loss, _ = map_loss(layer, x, b, None, v_hat=torch.ones(1, 1), eps=0.0, lam=0.0)
        layer.zero_grad()
        loss.backward()
        return float(torch.sqrt(sum((p.grad ** 2).sum() for p in layer.parameters())))
    small = [gnorm(PairRotationLayer(3, [(0, 1)], [2], seed=r), 2 ** 12, r) for r in range(8)]
    large = [gnorm(PairRotationLayer(3, [(0, 1)], [2], seed=r), 2 ** 18, r) for r in range(8)]
    assert sum(large) / 8 < 0.25 * sum(small) / 8          # ~ 1/sqrt(64) = 1/8 expected
    pert = [gnorm(PairRotationLayer(3, [(0, 1)], [2], zero_init=False, last_scale=0.1, seed=r), 2 ** 18, r) for r in range(8)]
    assert sum(pert) / 8 > 5 * sum(large) / 8
