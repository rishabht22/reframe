import copy

import numpy as np
import pytest
import torch

from reframe.steer import interface as I
from reframe.steer.agent import Actor, Agent, AgentConfig, Ensemble, Replay

torch.set_num_threads(1)


def test_prior_noise_is_preserved_and_inactive_phases_are_untouched():
    rng = np.random.default_rng(0)
    itf = I.SteeringInterface("t", np.stack([I.random_basis(28, 8, rng) for _ in range(3)]), [True, False, True])
    n = 40000
    w = np.array([itf.compose(rng.normal(size=8), 0, rng.normal(size=28)) for _ in range(n)])
    assert np.abs(np.cov(w.T) - np.eye(28)).max() < 0.05 and np.abs(w.mean(0)).max() < 0.03
    eps, z = rng.normal(size=28), rng.normal(size=8)
    np.testing.assert_array_equal(itf.compose(z, 1, eps), eps)
    np.testing.assert_allclose(itf.project(itf.compose(z, 2, eps), 2), z, atol=1e-12)
    np.testing.assert_allclose(I.full(28, 3).compose(eps, 0, rng.normal(size=28)), eps, atol=1e-12)


def test_interface_rejects_bad_input():
    with pytest.raises(ValueError):
        I.SteeringInterface("t", np.ones((2, 4, 2)), [True, True])
    with pytest.raises(ValueError):
        I.full(4, 2, [False, False])


def test_top_directions_recovers_planted_subspace():
    rng = np.random.default_rng(1)
    U = I.random_basis(10, 3, rng)
    V = I.top_directions(U @ np.diag([5., 4., 3.]) @ U.T + 0.01 * np.eye(10), 3)
    np.testing.assert_allclose(V @ V.T, U @ U.T, atol=1e-8)


def test_ensemble_matches_separate_networks_and_actor_starts_at_the_prior():
    torch.manual_seed(0)
    e, x = Ensemble(2, 5, 16, 2), torch.randn(7, 5)
    for m in range(2):
        h = x
        for i in range(2):
            h = torch.relu(torch.nn.functional.layer_norm(h @ e.W[i][m] + e.b[i][m], (16,)) * e.g[i][m] + e.c[i][m])
        torch.testing.assert_close(e(x)[m], (h @ e.W[2][m] + e.b[2][m])[:, 0])
    xi = torch.randn(7, 4)
    z, kl = Actor(5, 4, AgentConfig()).sample(x, xi)
    torch.testing.assert_close(z, xi)
    assert float(kl.abs().max()) == 0.0


def test_squashed_log_density_matches_torch():
    torch.manual_seed(0)
    a = Actor(5, 3, AgentConfig(actor="squash", bound=1.5))
    torch.nn.init.normal_(a.head.weight, std=0.1)
    x, xi = torch.randn(6, 5), torch.randn(6, 3)
    z, lp = a.sample(x, xi)
    mu, ls = a.dist(x)
    d = torch.distributions.TransformedDistribution(torch.distributions.Normal(mu, ls.exp()), torch.distributions.TanhTransform())
    torch.testing.assert_close(lp, d.log_prob(z / 1.5).sum(-1), atol=1e-3, rtol=1e-3)


def _bandit(cfg, steps=1200, k=4):
    """Two-step problem with reward 1 if the first noise coordinate exceeds 1. The prior succeeds 16% of the time."""
    rng = np.random.default_rng(0)
    ag, rep = Agent(3, k, k, cfg, 0), Replay(3, k, k, cfg.n_cached)
    for _ in range(600):
        s, z = rng.normal(size=3), rng.normal(size=k)
        zc = rng.normal(size=(cfg.n_cached, k))
        rep.add(s=s, z=z, a=np.tanh(z), r=float(z[0] > 1), disc=0.0, s2=s, zc=zc, ac=np.tanh(zc))
    for _ in range(steps):
        info = ag.update(rep, rng)
    zs = np.array([ag.act(rng.normal(size=3)) for _ in range(400)])
    return (zs[:, 0] > 1).mean(), info


@pytest.mark.parametrize("critic", ["noise", "aliased"])
def test_learner_improves_a_simple_problem_and_respects_the_kl_target(critic):
    p, info = _bandit(AgentConfig(critic=critic, hidden=64, batch=128, kl_target=1.0, lr=1e-3, alpha_lr=1e-2, n_cached=4))
    assert p > 0.5
    assert info["cost"] < 2.0


def test_resume_is_exact():
    cfg = AgentConfig(critic="aliased", hidden=32, batch=32, n_cached=2)
    rng = np.random.default_rng(0)
    rep = Replay(3, 2, 2, 2)
    for _ in range(50):
        rep.add(s=rng.normal(size=3), z=rng.normal(size=2), a=rng.normal(size=2), r=1.0, disc=0.9, s2=rng.normal(size=3),
                zc=rng.normal(size=(2, 2)), ac=rng.normal(size=(2, 2)))
    a = Agent(3, 2, 2, cfg, 0)
    r1 = np.random.default_rng(5)
    for _ in range(5):
        a.update(rep, r1)
    st, rs, rst = copy.deepcopy(a.state()), copy.deepcopy(r1.bit_generator.state), rep.state()
    x = [a.update(rep, r1) for _ in range(3)][-1]
    b, rep2, r2 = Agent(3, 2, 2, cfg, 9), Replay(3, 2, 2, 2), np.random.default_rng(0)
    b.load(st); rep2.load(rst); r2.bit_generator.state = rs
    assert [b.update(rep2, r2) for _ in range(3)][-1] == x
