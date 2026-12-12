"""Synthetic known-gradient checks for the advantage estimators, bases and PSS Gram (no simulator)."""
import numpy as np
import pytest
import torch

from reframe.geometry.bases import (agop_basis, basis_energy, cluster_boot, eig_bootstrap_episodes, pss_response_basis,
                                    random_k_basis, reward_linear_basis)
from reframe.probes.advantage import ab_indices, grads_ab, normalizer


def synth(S=200, n=16, D=6, seed=0, snr=1.0):
    rng = np.random.default_rng(seed)
    u = np.zeros(D); u[0] = 1.0
    x = rng.standard_normal((S, n, D))
    b = (snr * x @ u)[..., None] + rng.standard_normal((S, n, 1))
    return x, b, u


def test_cross_product_unbiased_and_basis_recovered():
    x, b, u = synth()
    ia, ib = ab_indices(200, 16, 0)
    e, _ = basis_energy(x, b, np.ones((200, 1)), 0.0, None, ia, ib)
    assert abs(e.mean() - 1.0) < 3 * e.std() / np.sqrt(len(e))        # true ||g||^2 = 1
    gA, gB = grads_ab(x, b, ia, ib)
    res = reward_linear_basis(gA, gB, np.ones((200, 1)), 1e-3, 1)
    assert abs(abs(float(res.U[0, 0])) - 1) < 0.1
    bs = eig_bootstrap_episodes(gA, gB, np.ones((200, 1)), 1e-3, np.arange(200) // 2, n_boot=50)
    assert bs["n_units"] == 100 and bs["vals"].shape == (50, 6)
    assert res.indefinite == (res.n_negative > 0)                       # reported, not repaired


def test_pure_noise_energy_is_centered_at_zero_and_can_be_negative():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((300, 16, 6)); b = rng.standard_normal((300, 16, 1))
    ia, ib = ab_indices(300, 16, 1)
    e, _ = basis_energy(x, b, np.ones((300, 1)), 0.0, None, ia, ib)
    assert (e < 0).any() and abs(e.mean()) < 4 * e.std() / np.sqrt(300)


def test_validation_energy_of_selected_basis_is_not_inflated_on_new_states():
    xf, bf, _ = synth(S=40, D=28, seed=2, snr=0.0)       # pure noise: any selected U has zero true energy
    xv, bv, _ = synth(S=400, D=28, seed=3, snr=0.0)
    ia, ib = ab_indices(40, 16, 0)
    gA, gB = grads_ab(xf, bf, ia, ib)
    U = reward_linear_basis(gA, gB, np.ones((40, 1)), 1e-3, 8).U
    ef, _ = basis_energy(xf, bf, np.ones((40, 1)), 0, U, ia, ib)
    ia2, ib2 = ab_indices(400, 16, 1)
    ev, _ = basis_energy(xv, bv, np.ones((400, 1)), 0, U, ia2, ib2)
    assert ef.mean() > 0.2                                 # in-sample selection inflation exists
    assert abs(ev.mean()) < 4 * ev.std() / 20              # held-out: unbiased around 0


class LinearDec:
    """Fake generator with f(s, x) = x A^T on a [H=2, da=2] chunk (D = 4): Jacobian is A."""
    class spec:
        noise_dim, horizon, action_dim = 4, 2, 2
    obs_min = torch.zeros(1)

    def __init__(self):
        self.A = torch.tensor([[2., 0, 0, 0], [0, 1., 0, 0], [0, 0, .5, 0], [0, 0, 0, 0.1]])
        self.n = 0

    def normalize_obs(self, s): return s
    def decode_normalized(self, s, x): return (x @ self.A.t()).reshape(-1, 2, 2)


def test_pss_gram_matches_jacobian_and_counts_calls():
    g = LinearDec()
    r = pss_response_basis(g, np.zeros((5, 1)), k=2, delta=0.05)
    np.testing.assert_allclose(r.gram.numpy(), (g.A.t() @ g.A).double().numpy(), atol=1e-4)
    assert r.decoder_calls == 5 * (4 + 1)
    assert set(torch.argmax(r.U.abs(), 0).tolist()) == {0, 1}
    r1 = pss_response_basis(g, np.zeros((5, 1)), k=2, he=1)            # executed prefix of 1 step: first da outputs only
    np.testing.assert_allclose(r1.gram.numpy(), (g.A[:2].t() @ g.A[:2]).double().numpy(), atol=1e-4)


def test_random_k_orthonormal_and_seeded():
    U = random_k_basis(28, 8, 3)
    np.testing.assert_allclose((U.t() @ U).numpy(), np.eye(8), atol=1e-10)
    assert torch.equal(U, random_k_basis(28, 8, 3)) and not torch.equal(U, random_k_basis(28, 8, 4))


def test_agop_finds_linear_direction():
    S, n, D = 60, 24, 8
    rng = np.random.default_rng(0)
    obs = rng.standard_normal((S, 5))
    x = rng.standard_normal((S, n, D))
    u = np.zeros(D); u[2] = 1
    b = (x @ u)[..., None] * 2 + 0.3 * rng.standard_normal((S, n, 1))
    r = agop_basis(obs, x, b, np.ones((S, 1)), 1e-3, 1, epochs=300)
    assert abs(float(r["eig"].U[2, 0])) > 0.8


def test_cluster_boot_covers_mean():
    v = np.random.default_rng(0).standard_normal(200) + 1.0
    est, lo, hi = cluster_boot(v, np.arange(200) // 4, n_boot=300)
    assert lo < est < hi and lo > 0.5
