"""PDF p.13 row 'Map inverse': identity init, random inputs, batched composition, extremes."""
import math
import os

import pytest
import torch

torch.set_num_threads(min(6, int(os.environ.get("OMP_NUM_THREADS", 6))))
from reframe.transforms import (Compose, FixedOrthogonalMap, GaussianPairMap, PairRotationLayer,
                                random_nonlinear_map)


def rel_err(a, b):
    return ((a - b).norm(dim=-1) / b.norm(dim=-1))


def test_identity_at_init():
    for D in (2, 3, 7, 28):
        T = GaussianPairMap(D, seed=1)
        z = torch.randn(512, D)
        assert torch.equal(T(z), z) and torch.equal(T.inverse(z), z)


def test_random_map_is_not_identity():
    z = torch.randn(4096, 28)
    T = random_nonlinear_map(28, seed=3)
    d = (T(z) - z).norm(dim=-1) / z.norm(dim=-1)
    assert d.mean() > 0.3, d.mean()


@pytest.mark.parametrize("D", [2, 3, 8, 28])
def test_inverse_relative_error_ordinary_float32(D):
    """Ordinary samples = i.i.d. N(0, I) draws.  Acceptance: relative error < 1e-5 (float32)."""
    torch.manual_seed(0)
    T = random_nonlinear_map(D, seed=5, last_scale=0.25)    # rms angle ~0.9 rad: clearly non-identity
    z = torch.randn(200_000, D)
    with torch.no_grad():
        e_fwd = rel_err(T.inverse(T(z)), z)      # z -> x -> z
        x = torch.randn(200_000, D)
        e_inv = rel_err(T(T.inverse(x)), x)      # x -> z -> x
    for e in (e_fwd, e_inv):
        print(f"D={D}: median {e.median():.2e} p99.9 {e.quantile(0.999):.2e} max {e.max():.2e}")
        assert e.max() < 1e-5


def test_batched_composition_matches_single_and_orthogonal_chain():
    torch.manual_seed(1)
    D = 12
    T = Compose([random_nonlinear_map(D, seed=2, last_scale=0.25), FixedOrthogonalMap(D, seed=3),
                 random_nonlinear_map(D, seed=4, last_scale=0.25)])
    z = torch.randn(1000, D)
    with torch.no_grad():
        y = T(z)
        y_single = torch.cat([T(z[i:i + 1]) for i in range(0, 50)])
        assert torch.allclose(y[:50], y_single, atol=1e-5)
        assert rel_err(T.inverse(y), z).max() < 1e-5
        assert torch.allclose(y.norm(dim=-1), z.norm(dim=-1), rtol=1e-5)


def test_sequential_one_pair_per_layer():
    torch.manual_seed(2)
    D = 6
    T = random_nonlinear_map(D, n_layers=5, mode="sequential", seed=1, last_scale=0.25)
    z = torch.randn(10_000, D)
    with torch.no_grad():
        assert rel_err(T.inverse(T(z)), z).max() < 1e-5


def test_observation_conditioned_inverse():
    torch.manual_seed(3)
    T = random_nonlinear_map(8, obs_dim=5, seed=1, last_scale=0.25)
    z, s = torch.randn(5000, 8), torch.randn(5000, 5)
    with torch.no_grad():
        assert rel_err(T.inverse(T(z, s), s), z).max() < 1e-5
        s2 = s.roll(1, 0)
        assert not torch.allclose(T(z, s), T(z, s2), atol=1e-3)      # really conditioned on obs
    with pytest.raises(ValueError):
        T(z)


@pytest.mark.parametrize("last_scale", [0.5, 1.0, 2.0])
@pytest.mark.parametrize("D", [3, 28])
def test_steeper_random_maps_exceed_spec_in_float32_tails(last_scale, D):
    """Characterisation, not acceptance: the float32 round-off in the recomputed radius is
    amplified by the angle network's steepness.  Reported in the results notes; asserted only
    to stay < 1e-3."""
    torch.manual_seed(0)
    T = random_nonlinear_map(D, seed=5, last_scale=last_scale)
    z = torch.randn(200_000, D)
    with torch.no_grad():
        e = rel_err(T.inverse(T(z)), z)
    print(f"D={D} last_scale={last_scale}: median {e.median():.1e} p99.9 {e.quantile(0.999):.1e} max {e.max():.1e}")
    assert e.max() < 1e-3


def test_tail_cases_are_reported():
    """Tail inputs (large radius, single huge coordinate, boundary-ish radii).  Not an acceptance
    test: records the float32 error growth for the report; asserts only graceful (< 1e-2)."""
    torch.manual_seed(4)
    D = 28
    T = random_nonlinear_map(D, seed=5, last_scale=0.25)
    rows = []
    with torch.no_grad():
        for scale in (1.0, 1.5, 2.0, 3.0, 5.0, 10.0):
            z = torch.randn(50_000, D) * scale
            e = rel_err(T.inverse(T(z)), z)
            rows.append((f"x{scale} radius", float(e.median()), float(e.max())))
        z = torch.randn(50_000, D)
        z[:, 0] = 12.0
        e = rel_err(T.inverse(T(z)), z)
        rows.append(("coordinate0=12", float(e.median()), float(e.max())))
    for r in rows:
        print("TAIL %-18s median %.2e max %.2e" % r)
        assert r[2] < 1e-2


def test_trained_like_sharp_map_tail_sensitivity():
    """A map with large last-layer weights (a sharp angle function) amplifies float32 rounding of
    r^2 into the angle; in float64 the same map inverts to ~1e-13.  Documents the mechanism."""
    torch.manual_seed(5)
    D = 8
    T = random_nonlinear_map(D, seed=7, last_scale=30.0)
    z = torch.randn(100_000, D)
    with torch.no_grad():
        e32 = rel_err(T.inverse(T(z)), z)
        T64 = T.double()
        e64 = rel_err(T64.inverse(T64(z.double())), z.double())
    print(f"sharp map float32 max {e32.max():.2e} (median {e32.median():.2e}); float64 max {e64.max():.2e}")
    assert e64.max() < 1e-8
