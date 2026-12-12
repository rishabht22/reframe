import math
import os

import pytest
import torch

torch.set_num_threads(min(6, int(os.environ.get("OMP_NUM_THREADS", 6))))
from reframe.geometry import (cross_energy, crossfit_gradients, eig_bootstrap, gradient_estimate, inverse_noise,
                              linear_matrix, local_kl_gain, local_kl_gain_from_energy, map_loss, rho,
                              second_moment, snr, split_ab, top_k_eigh)
from reframe.transforms import FixedOrthogonalMap, GaussianPairMap, random_nonlinear_map


def test_shapes_and_gradient_estimate_identity_map():
    G, N, D, Q = 3, 1000, 5, 2
    x = torch.randn(G, N, D)
    b = torch.randn(G, N, Q)
    z = inverse_noise(GaussianPairMap(D), x)
    assert torch.equal(z, x)
    g = gradient_estimate(z, b)
    assert g.shape == (G, Q, D)
    ia, ib = split_ab(N)
    gA, gB = crossfit_gradients(z, b, ia, ib)
    assert torch.allclose(0.5 * (gA + gB), g, atol=1e-6)
    assert cross_energy(gA, gB).shape == (G, Q)
    assert cross_energy(gA, gB, torch.eye(D)[:, :2]).shape == (G, Q)


def test_cross_energy_is_never_clipped():
    gA = torch.tensor([[[1.0, 0.0]]])
    e = cross_energy(gA, -gA)
    assert e.item() == -1.0
    # local_kl_gain_from_energy clamps only the sqrt; the energy itself is untouched
    assert local_kl_gain_from_energy(e, 0.01).item() == 0.0 and e.item() == -1.0


def test_local_gain_equals_ball_maximiser():
    g = torch.randn(7, dtype=torch.double)
    U = torch.linalg.qr(torch.randn(7, 3, dtype=torch.double))[0]
    d = 0.05
    mu = math.sqrt(2 * d) * (U.T @ g) / (U.T @ g).norm()
    assert abs(float(mu @ U.T @ g) - float(local_kl_gain(U, g, d))) < 1e-12
    assert abs(float(mu.norm() ** 2 / 2) - d) < 1e-12          # KL = ||mu||^2 / 2 exactly
    rnd = torch.randn(2000, 3, dtype=torch.double)
    rnd = math.sqrt(2 * d) * rnd / rnd.norm(dim=-1, keepdim=True)
    assert (rnd @ (U.T @ g)).max() <= float(local_kl_gain(U, g, d)) + 1e-12


def test_rho_uses_fixed_eps_and_is_below_one_in_population():
    a = torch.tensor([1.0, 2.0, 0.0, -1.0], dtype=torch.double)
    v = (a ** 2).sum()                                          # E b^2 for b = a.x
    U = torch.eye(4, dtype=torch.double)[:, :2]
    e = (U.T @ a).pow(2).sum()
    assert float(rho(e, v, 1e-3)) < 1 and float(rho(e, v, 0.0)) == pytest.approx(5 / 6)
    e_full = a.pow(2).sum()
    assert float(rho(e_full, v, 0.0)) == pytest.approx(1.0)     # k = D, linear reward: all energy accessible


def test_linear_matrix_symmetric_topk_optimal_and_indefiniteness_reported():
    torch.manual_seed(0)
    G, Q, D, k = 40, 3, 8, 3
    # population gradients lie in a 2-D subspace; estimates are noisy => estimated M can be indefinite
    basis = torch.linalg.qr(torch.randn(D, 2))[0]
    g = torch.randn(G, Q, 2) @ basis.T
    gA = g + 0.7 * torch.randn(G, Q, D)
    gB = g + 0.7 * torch.randn(G, Q, D)
    v = torch.ones(G, Q)
    M = linear_matrix(gA, gB, v, 1e-3)
    assert torch.allclose(M, M.T)
    r = top_k_eigh(M, k)
    assert r.indefinite and r.n_negative > 0 and r.min_eig < 0                # reported, not repaired
    assert torch.allclose(r.U.T @ r.U, torch.eye(k), atol=1e-5)
    best = float(torch.trace(r.U.T @ M @ r.U))
    assert best == pytest.approx(float(r.eigvals[:k].sum()), rel=1e-5)
    for _ in range(200):                                                      # no random subspace beats it
        Ur = torch.linalg.qr(torch.randn(D, k))[0]
        assert float(torch.trace(Ur.T @ M @ Ur)) <= best + 1e-5
    bs = eig_bootstrap(gA, gB, v, 1e-3, k, n_boot=30)
    assert bs["std"].shape == (D,) and bs["frac_negative_min"] > 0


def test_map_loss_at_identity_matches_negative_rho_and_trains():
    torch.manual_seed(1)
    G, N, D, Q = 4, 512, 6, 2
    x = torch.randn(G, N, D)
    a = torch.randn(Q, D)
    b = torch.einsum("gnd,qd->gnq", x, a)
    T = GaussianPairMap(D, seed=0)
    U = torch.eye(D)[:, :3]
    loss, st = map_loss(T, x, b, U, eps=1e-3, lam=1e-3)
    ia, ib = split_ab(N)
    gA, gB = crossfit_gradients(x, b, ia, ib)
    expect = -(cross_energy(gA, gB, U) / (second_moment(b) + 1e-3)).mean()
    assert float(loss) == pytest.approx(float(expect), rel=1e-5)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in T.parameters())   # last layer learns first
    # finite-difference penalty vanishes for an orthogonal map; positive for a sharp map
    from reframe.geometry import fd_inverse_jacobian_penalty
    Q_ = FixedOrthogonalMap(D, seed=0)
    assert float(fd_inverse_jacobian_penalty(Q_.double(), x.reshape(-1, D).double(), fd_eps=1e-3)) < 1e-10
    assert float(fd_inverse_jacobian_penalty(random_nonlinear_map(D, seed=0, last_scale=10.0), x.reshape(-1, D))) > 1e-4


def test_snr_fields():
    torch.manual_seed(2)
    G, N, D = 2, 4000, 4
    x = torch.randn(G, N, D)
    b = x[..., :1] * 2.0 + 0.5 * torch.randn(G, N, 1)
    out = snr(x, b)
    assert out["snr"].shape == (G, 1)
    assert (out["trace_cov"] > 0).all() and (out["noise"] > 0).all()
