"""The bootstrapped critic and the controller made from it, on small problems with known answers."""
import numpy as np
import pytest
import torch

from reframe.luck.td import TD, Controller, Settings, evaluate, fit_mean, probabilities
from reframe.luck.value import Networks


class Line:
    """A frozen "policy" whose action is its noise."""
    class spec:
        execute = 4

    @staticmethod
    def normalize_obs(o):
        return o


def controller(slope, center, n=32):
    """L(s, a) = slope * a_0, as one linear network, with proposals around ``center``."""
    c = Controller(10, n)
    c.gen, c.a_mean, c.a_std = Line(), np.zeros(2, np.float32), np.ones(2, np.float32)
    c.actions = lambda obs, x, batch=0: x
    net = Networks(1, 3 + 2, 4)
    net.act = lambda v: v
    for w in [*net.w, *net.b]:
        w.data.zero_()
    net.w[0].data[0, 3, 0], net.w[1].data[0, 0, 0], net.w[2].data[0, 0, 0] = 1.0, 1.0, slope
    g = Networks(1, 3, 4, 2, zero=True)
    g.b[-1].data[0, 0] = torch.tensor(center)
    c.nets, c.weights, c.center = net, np.ones(1, np.float32), g
    return c


def test_the_proposals_do_not_change_what_the_controller_prefers():
    """exp(slope a_0) times a Gaussian is a Gaussian with mean slope.  Proposals around 0 and around another point give the same distribution of actions, and the cost is slope^2 / 2 per decision."""
    m, g = 6000, np.random.default_rng(0)
    obs, eps, t = np.zeros((m, 2)), g.standard_normal((m, 2)).astype(np.float32), np.zeros(m)
    for center in ([0.0, 0.0], [0.8, 0.0], [0.4, -0.5]):
        c = controller(0.8, center)
        x = c(obs, eps, None, t)
        assert np.abs(x.mean(0) - [0.8, 0.0]).max() < 0.06, center
        assert np.abs(x.std(0) - 1).max() < 0.06
        assert abs(c.spent / m - 0.32) < 0.05


def test_a_step_adds_the_critic_and_fades_the_past():
    c = controller(0.8, [0.0, 0.0])
    c.nets, c.weights = None, np.zeros(0, np.float32)
    S, a = np.zeros((5, 3), np.float32), np.random.default_rng(1).standard_normal((5, 32, 2)).astype(np.float32)
    A, B = Networks(3, 5, 4), Networks(3, 5, 4)
    mean = lambda net: evaluate(net, torch.full((3,), 1 / 3), S, a)  # noqa: E731
    assert (c.level(S, a) == 0).all()
    c.step(A, 0.5, 1.0, Networks(1, 3, 4, 2, zero=True))
    assert np.allclose(c.level(S, a), 0.5 * mean(A), atol=1e-6)
    c.step(B, 0.3, 0.9, Networks(1, 3, 4, 2, zero=True))
    assert np.allclose(c.level(S, a), 0.45 * mean(A) + 0.3 * mean(B), atol=1e-6)


@pytest.mark.parametrize("more", [{}, dict(returns=1000), dict(norm=True), dict(lowest=True)])
def test_the_critic_learns_the_value_of_the_newest_controller_from_older_rollouts(more):
    """Two decisions; the reward after the second is its action.  Rollouts come from a policy with mean 0, the newest controller prefers actions around 1: the value of any first decision is then 1 (times the discount), not 0."""
    c = Settings(hidden=32, steps=0, batch=128, rate=0.02, lr=1e-3, **more)
    n, g = 4000, np.random.default_rng(0)
    S = np.tile([[-1.0], [1.0]], (n, 1)).astype(np.float32)
    cand = g.standard_normal((2 * n, 32, 1)).astype(np.float32)
    a, last = cand[:, 0], np.tile([False, True], n)
    reward = np.where(last, a[:, 0], 0.0)
    for slope, value in ((0.0, 0.0), (1.0, 0.99)):
        q = TD(2, c, 4, seed=0)
        q.train(2500, S, a, reward, last, cand, np.cumsum(probabilities(slope * cand[..., 0]), 1))
        assert abs(q.score(S[:400:2], cand[:400:2]).mean() - value) < 0.12
        second = q.score(S[1:401:2], cand[1:401:2])
        assert np.corrcoef(second.ravel(), cand[1:401:2, :, 0].ravel())[0, 1] > 0.99


def test_the_mean_of_the_proposals_follows_the_chosen_noise():
    g = np.random.default_rng(0)
    S = g.uniform(-1, 1, (4000, 1)).astype(np.float32)
    net = fit_mean(None, S, (S * [[1.0, -0.5]] + 0.3 * g.standard_normal((4000, 2))).astype(np.float32), Settings(mean_steps=800))
    with torch.no_grad():
        assert np.abs(net(torch.tensor([[0.5]]))[0].numpy() - [[0.5, -0.25]]).max() < 0.06


def test_a_longer_reach_uses_the_recorded_rewards_first():
    """Chains of five decisions with reward 1 each and random length.  With any reach the critic learns the discounted number of decisions that are left."""
    g = np.random.default_rng(0)
    length = g.integers(2, 6, 3000)
    left = np.concatenate([np.arange(n, 0, -1) for n in length])
    S, a = (left[:, None] / 5).astype(np.float32), np.zeros((len(left), 1), np.float32)
    for reach in ((1,), (3,), (1, 2, 10)):
        q = TD(2, Settings(hidden=32, batch=128, rate=0.05, lr=2e-3, discount=0.9, reach=reach), 4, seed=0)
        q.train(2500, S, a, np.ones(len(left)), left == 1, a[:, None], np.ones((len(left), 1)))
        want = (1 - 0.9 ** np.arange(1, 6)) / 0.1
        got = q.score(np.arange(1, 6, dtype=np.float32)[:, None] / 5, np.zeros((5, 1, 1), np.float32))[:, 0]
        assert np.abs(got - want).max() < 0.15, reach
