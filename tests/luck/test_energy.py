"""Steering energy on a synthetic problem whose gradient is known."""
import numpy as np

from reframe.luck.energy import Gradient, energy, random_features, speed, whiten


def _problem(E, T=20, D=6, m=3, scale=0.05, seed=0):
    """Outcome of an episode = coin with probability 1/2 + scale * sum_t phi_t^T G x_t, with whitened Gaussian features."""
    r = np.random.default_rng(seed)
    G = np.zeros((m, D)); G[0, 0], G[1, 1], G[2, 1] = 1.0, 0.7, -0.4
    phi, x = r.standard_normal((E, T, m)), r.standard_normal((E, T, D))
    p = 0.5 + scale * np.einsum("etm,md,etd->e", phi, G, x) / np.sqrt(T)
    y = (r.random(E) < np.clip(p, 0, 1)).astype(float)
    ep = np.repeat(np.arange(E), T)
    return phi.reshape(-1, m), x.reshape(-1, D), y[ep] - 0.5, ep, scale * G / np.sqrt(T)


def test_gram_is_unbiased():
    est, true = [], None
    for s in range(60):
        phi, x, r, ep, G = _problem(300, seed=s)
        true = G.T @ G
        est.append(Gradient(phi, x, r, ep).gram())
    est = np.array(est)
    z = (est.mean(0) - true) / (est.std(0) / np.sqrt(len(est)) + 1e-15)
    assert np.abs(z).max() < 4.5


def test_no_energy_without_an_effect():
    v = []
    for s in range(80):
        phi, x, r, ep, _ = _problem(200, scale=0.0, seed=1000 + s)
        v.append(energy(Gradient(phi, x, r, ep).gram()))
    assert abs(np.mean(v)) < 4 * np.std(v) / np.sqrt(len(v))


def test_subspaces_split_the_energy():
    phi, x, r, ep, _ = _problem(500, seed=3)
    g, Q = Gradient(phi, x, r, ep).gram(), np.linalg.qr(np.random.default_rng(0).standard_normal((6, 6)))[0]
    assert np.isclose(energy(g, Q[:, :2]) + energy(g, Q[:, 2:]), energy(g))


def test_whitening_and_features():
    obs = np.random.default_rng(1).standard_normal((4000, 5)) @ np.diag([1, 2, 3, .5, 1])
    F = whiten(random_features(obs, 16))
    assert np.allclose(F.T @ F / len(F), np.eye(F.shape[1]), atol=1e-6)


def test_speed_prefers_few_directions_only_when_data_are_scarce():
    few, many = dict(e=1e-3, k=4), dict(e=2e-3, k=28)
    assert speed(**few, m_eff=5, v=0.25, N=1e3) > speed(**many, m_eff=5, v=0.25, N=1e3)
    assert speed(**few, m_eff=5, v=0.25, N=1e7) < speed(**many, m_eff=5, v=0.25, N=1e7)


def test_resampling_does_not_turn_noise_into_energy():
    phi, x, r, ep, _ = _problem(150, scale=0.0, seed=9)
    g, q = Gradient(phi, x, r, ep), np.random.default_rng(2)
    b = np.array([energy(g.resample(q)) for _ in range(400)])
    assert abs(b.mean() - energy(g.gram())) < 0.35 * b.std()
