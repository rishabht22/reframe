"""fit_map on synthetic data with known structure (D=3 strict separation b = w * v1) and the controls."""
import numpy as np
import torch

from reframe.experiments.source_fit import (FitConfig, GroupData, ResidualAffineMap, fit_map, make_map,
                                            random_matched_map, rms_angle)


def groups(G, n=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(G, n, 3, generator=g)
    b = (x[..., 2] * x[..., 0]).unsqueeze(-1)
    return GroupData(x, b, torch.ones(G, 1))


def test_fit_improves_validation_and_logs_step0():
    cfg = FitConfig(updates=300, eval_every=50, lr=3e-3, group_batch=16, eps=1e-3)
    T, r = fit_map(groups(64, seed=1), groups(64, seed=2), None, cfg)
    assert r.step0["grad_norm"] >= 0 and "val_rho" in r.step0
    assert r.best_val >= r.step0["val_rho"]
    assert len(r.map_hash) == 64 and r.best_update in {h["update"] for h in r.history}


def test_selection_uses_validation_only():
    cfg = FitConfig(updates=100, eval_every=50, lr=3e-3)
    tr = groups(32, seed=1)
    _, r1 = fit_map(tr, groups(32, seed=2), None, cfg)
    _, r2 = fit_map(tr, groups(32, seed=9), None, cfg)
    h1 = [h["train_loss"] for h in r1.history[1:]]
    h2 = [h["train_loss"] for h in r2.history[1:]]
    np.testing.assert_allclose(h1, h2)          # training trajectory independent of the validation groups


def test_residual_map_exact_inverse_logdet_and_identity_weights():
    T = ResidualAffineMap(6, seed=0, zero_init=False, last_scale=1.0).double()
    z = torch.randn(50, 6, dtype=torch.float64)
    x = T(z)
    zz, ld, _ = T.inverse_logdet(x)
    torch.testing.assert_close(zz, z, atol=1e-9, rtol=0)
    J = torch.autograd.functional.jacobian(lambda u: T.inverse(u.unsqueeze(0))[0], x[0])
    assert abs(float(torch.logdet(J)) - float(ld[0])) < 1e-8
    T0 = ResidualAffineMap(6).double()
    z0, ld0, _ = T0.inverse_logdet(x)
    assert float(ld0.abs().max()) == 0.0


def test_residual_fit_runs_and_reports_ess():
    cfg = FitConfig(updates=60, eval_every=30, lr=3e-3)
    T, r = fit_map(groups(32, seed=1), groups(32, seed=2), None, cfg, T=ResidualAffineMap(3, n_layers=2, seed=0))
    assert any("ess_frac" in h for h in r.history)


def test_random_matched_rms_angle():
    T = make_map("small_random", 28, seed=0)
    target = rms_angle(T, 28)
    R = random_matched_map(28, target, seed=5)
    assert abs(rms_angle(R, 28) - target) / target < 0.02
    x = torch.randn(256, 28)
    torch.testing.assert_close(R(R.inverse(x)), x, atol=1e-4, rtol=1e-4)


def test_random_matched_rejects_unreachable_target():
    import pytest
    with pytest.raises(ValueError):
        random_matched_map(8, 50.0, seed=0)


def test_agop_holds_out_whole_episodes():
    import numpy as np
    from reframe.geometry.bases import agop_basis
    S, n, D = 20, 8, 4
    rng = np.random.default_rng(0)
    cl = np.repeat(np.arange(10), 2)                     # two states per episode
    r = agop_basis(rng.standard_normal((S, 3)), rng.standard_normal((S, n, D)), rng.standard_normal((S, n, 1)), np.ones((S, 1)),
                   1e-3, 1, epochs=5, clusters=cl)
    assert r["holdout_mse"] > 0
