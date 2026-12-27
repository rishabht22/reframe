"""Iterative steering with reuse of old rollouts: composition of changes, weights of old decisions, and the direction that a critic learns from another controller's data."""
import numpy as np
import torch
from torch import nn

from reframe.luck import iterate as it

D, DS = 3, 2


def linear(seed, scale):
    torch.manual_seed(seed)
    net = nn.Linear(DS + 1, 2 * D if scale else D)
    return lambda S: net(S)[None]                                    # one "ensemble" member


def steering(*parts):
    s = it.Steering(horizon=10)
    s.gen = type("G", (), dict(normalize_obs=staticmethod(lambda o: o)))
    s.parts = list(parts)
    return s


def rollouts(controllers, outcome, n=4000, seed=0):
    """One-decision "episodes" recorded under every controller."""
    g, T = np.random.default_rng(seed), []
    for c in controllers:
        obs, eps = g.normal(size=(n, DS)).astype(np.float32), g.normal(size=(n, D)).astype(np.float32)
        x = c(obs, eps, None, np.zeros(n))
        y = outcome(obs, x, g).astype(float)
        T.append(dict(obs=obs, noise=x, fresh=eps, reward=y, row=np.arange(n), step=np.zeros(n, int), score=y))
    d = it.Rollouts(T, controllers[-1].state, 10, 4)
    d.behaviour(controllers)
    return d


def test_changes_compose_and_cost():
    a, b = (linear(0, True), 0.7), (linear(1, True), 0.4)
    g = np.random.default_rng(0)
    obs, eps, t = g.normal(size=(50, DS)).astype(np.float32), g.normal(size=(50, D)).astype(np.float32), np.zeros(50)
    both, first = steering(a, b), steering(a)
    x = both(obs, eps, None, t)
    inner = steering(b)(obs, eps, None, t)                           # the second change acts on the noise that enters the first controller
    assert np.allclose(x, first(obs, inner, None, t), atol=1e-5)
    M, L = both.moments(both.state(obs, t), D)
    kl = torch.distributions.kl_divergence(torch.distributions.Normal(torch.as_tensor(M), torch.as_tensor(np.exp(L))), torch.distributions.Normal(0.0, 1.0)).sum()
    assert np.isclose(both.spent, float(kl), rtol=1e-4)


def test_weights_are_density_ratios():
    old, now = steering((linear(0, True), 0.3)), steering((linear(0, True), 0.3), (linear(2, True), 0.2))
    d = rollouts([old, now], lambda o, x, g: x[:, 0] > 0, n=300)
    e, w = d.current(now, it.Settings(clip=1e9))
    N, i = torch.distributions.Normal, d.iteration == 0
    p = [N(torch.as_tensor(m), torch.as_tensor(np.exp(s))).log_prob(torch.as_tensor(d.x[i])).sum(1).numpy() for m, s in (now.moments(d.S[i], D), old.moments(d.S[i], D))]
    assert np.allclose(w[i], np.exp(p[0] - p[1]), rtol=1e-3) and (w[~i] == 1).all()
    assert np.allclose(e[~i], d.eps[~i], atol=1e-4) and abs(w[i].mean() - 1) < 0.15


def test_old_rollouts_point_the_way_for_the_current_controller():
    """The outcome has its optimum at x = (1, 0, 0), so the best change of the mean reverses once the controller has moved past it.  Data of the first controller alone must show this."""
    class Constant(nn.Module):
        def __init__(self, v):
            super().__init__()
            self.v = torch.tensor(v, dtype=torch.float32)

        def forward(self, S):
            return self.v.expand(1, len(S), -1)
    outcome = lambda o, x, g: -((x - np.array([1.0, 0, 0])) ** 2).sum(1)  # noqa: E731
    start, past = steering(), steering((Constant([2.0, 0, 0]), 1.0))
    c = it.Settings(clip=50.0, value_window=10 ** 9, value_steps=100)
    for now, sign in ((start, 1), (past, -1)):
        d = rollouts([start, now], outcome, n=6000)
        net = it.fit(d, now, c, 0, out=np.arange(6000, 12000))      # nothing from the current controller
        g, _ = it.change(net, d.S[:500], D)
        assert sign * g[:, 0].mean() > 3 * np.abs(g[:, 1:].mean(0)).max()


def test_scores():
    now = steering()
    d = rollouts([now], lambda o, x, g: x[:, 0] > 0, n=2000)
    net = linear(3, True)
    Z, var = it.scores(d, net, it.Settings(), np.arange(2000))
    assert abs(Z.mean()) < 4 * Z.std() / 2000 ** 0.5 and abs(Z.var() / var - 1) < 0.2
