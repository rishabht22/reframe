"""PDF p.13 row 'RL init': zero mean, independent Gaussian complement, KL at zero; sampled noise moments correct."""
import numpy as np
import pytest
import torch

from reframe.steering import LatentSteering, build_networks, kl_gauss, kl_to_prior

D = 28


def rand_U(k, seed):
    g = np.random.default_rng(seed)
    q, _ = np.linalg.qr(g.standard_normal((D, k)))
    return torch.as_tensor(q, dtype=torch.float32)


@pytest.mark.parametrize("k", [1, 8, 28])
def test_actor_is_exactly_zero_everywhere_at_init(k):
    actor, critic = build_networks(23, k, init_seed=5)
    obs = torch.randn(512, 23) * 10
    assert torch.count_nonzero(actor(obs)) == 0
    assert torch.count_nonzero(actor.net[-1].weight) == 0 and torch.count_nonzero(actor.net[-1].bias) == 0
    assert (actor.std_log() == 0).all() and not actor.log_std.requires_grad   # fixed unit covariance
    assert critic(obs).shape == (512,) and [m.out_features for m in critic.net if isinstance(m, torch.nn.Linear)] == [256, 256, 1]
    assert [m.out_features for m in actor.net if isinstance(m, torch.nn.Linear)] == [128, 128, k]


def test_hidden_layers_identical_across_k_same_seed():
    a8, c8 = build_networks(23, 8, 7)
    a28, c28 = build_networks(23, 28, 7)
    for i in (0, 2):
        assert torch.equal(a8.net[i].weight, a28.net[i].weight)
    assert all(torch.equal(p, q) for p, q in zip(c8.parameters(), c28.parameters()))
    a8b, _ = build_networks(23, 8, 8)
    assert not torch.equal(a8.net[0].weight, a8b.net[0].weight)


@pytest.mark.parametrize("k", [8, 28])
def test_exact_zero_kl_at_zero(k):
    actor, _ = build_networks(23, k, 1)
    obs = torch.randn(64, 23)
    mu, ls = actor(obs), actor.std_log()
    assert (kl_to_prior(mu, ls) == 0).all()                       # distance from the prior: exactly 0
    assert (kl_gauss(mu, ls.expand_as(mu), mu, ls.expand_as(mu)) == 0).all()   # update KL old vs new: exactly 0


def test_sampling_equals_prior_noise_bitwise_at_zero_mean():
    eps = torch.randn(1000, D, generator=torch.Generator().manual_seed(0))
    for U in (torch.eye(D), rand_U(8, 1), rand_U(3, 2)):
        st = LatentSteering(U)
        mu = torch.zeros(1000, U.shape[1])
        z, y = st.compose(mu, torch.zeros(U.shape[1]), eps)
        assert torch.equal(z, eps)                                 # z == eps exactly (not only in law)
        assert torch.allclose(y, eps @ U, atol=1e-6)               # stored y = U^T z


def test_stored_y_is_Ut_z_and_complement_untouched():
    g = torch.Generator().manual_seed(1)
    U = rand_U(8, 3)
    st = LatentSteering(U)
    eps = torch.randn(4000, D, generator=g)
    mu = torch.randn(4000, 8, generator=g)
    z, y = st.compose(mu, torch.zeros(8), eps)
    P = torch.eye(D) - U @ U.T
    assert torch.allclose(z @ U, y)
    assert torch.allclose(z @ P, eps @ P, atol=1e-5)                # unsteered complement is the fresh noise
    assert torch.allclose(z, eps + mu @ U.T, atol=1e-6)


def test_moments_and_independence_of_complement():
    g = torch.Generator().manual_seed(2)
    n = 200000
    U = rand_U(8, 4)
    st = LatentSteering(U)
    eps = torch.randn(n, D, generator=g)
    mu = torch.zeros(n, 8)
    z, y = st.compose(mu, torch.zeros(8), eps)
    se = 1 / np.sqrt(n)
    assert z.mean(0).abs().max() < 5 * se
    C = torch.cov(z.T)
    assert (C - torch.eye(D)).abs().max() < 6 * se * 2
    # complement coordinates in an orthonormal basis of U-perp are uncorrelated with y
    Q, _ = torch.linalg.qr(torch.cat([U, torch.randn(D, D - 8, generator=g)], 1))
    perp = z @ Q[:, 8:]
    cross = (y.T @ perp) / n
    assert cross.abs().max() < 6 * se
    # radius: ||z||^2 ~ chi2(D): mean D, var 2D
    r2 = (z ** 2).sum(1)
    assert abs(r2.mean().item() - D) < 6 * np.sqrt(2 * D / n) and abs(r2.var().item() - 2 * D) < 0.2 * 2 * D


def test_steered_mean_and_learned_covariance():
    g = torch.Generator().manual_seed(3)
    n = 100000
    U = rand_U(8, 5)
    st = LatentSteering(U)
    mu = torch.randn(1, 8, generator=g).expand(n, 8)
    ls = torch.full((8,), 0.3)
    z, y = st.compose(mu, ls, torch.randn(n, D, generator=g))
    assert (y.mean(0) - mu[0]).abs().max() < 0.03
    assert (y.std(0) - np.exp(0.3)).abs().max() < 0.03
    P = torch.eye(D) - U @ U.T
    assert (torch.cov((z @ P).T) - P).abs().max() < 0.03          # complement still N(0, P)


def test_U_must_be_orthonormal():
    with pytest.raises(ValueError):
        LatentSteering(torch.randn(D, 8))
