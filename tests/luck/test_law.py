"""The law and the replay estimate on a problem where everything can be computed: success = {sum_t x_t1 > c} with Gaussian noise."""
import numpy as np
from math import erf, sqrt

from reframe.luck.law import efficiency, episode_scores, predicted, replayed
from reframe.luck.limits import coin_kl

T, D, C = 20, 3, 1.0
P = lambda z: 0.5 * (1 + erf(z / sqrt(2)))


def _data(E, seed=0):
    x = np.random.default_rng(seed).standard_normal((E, T, D))
    return x, (x[..., 0].sum(1) > C * sqrt(T)).astype(float)


def test_law_predicts_small_doses():
    x, y = _data(200000)
    for d, share in ((np.array([1.0, 0, 0]), 1.0), (np.array([1.0, 1.0, 0]) / sqrt(2), 0.5)):
        Z = episode_scores((x @ d).reshape(-1), np.repeat(np.arange(len(x)), T), len(x))
        r2, ci = efficiency(y, Z, boots=50)
        phi = np.exp(-C ** 2 / 2) / sqrt(2 * np.pi)
        assert abs(r2 - share * phi ** 2 / (P(-C) * P(C))) < 0.01 and ci[0] < r2 < ci[1]
        eps = 0.02                                                     # shift every x_t by eps * d: cost T eps^2 / 2
        true = P(-C + eps * d[0] * sqrt(T))
        assert abs(predicted(P(-C), r2, T * eps ** 2 / 2) - true) < 0.004


def test_no_judge_beats_the_bound():
    x, y = _data(100000, 1)
    r2, _ = efficiency(y, x[..., 0].sum(1), boots=2)
    assert r2 <= 1
    for eps in (0.05, 0.2, 0.5):
        assert coin_kl(P(-C + eps * sqrt(T)), P(-C)) <= T * eps ** 2 / 2


def test_replay_is_right_for_a_known_shift():
    x, y = _data(200000, 2)
    eps = 0.2
    J, se, ess, cost = replayed(y, eps * x[..., 0].sum(1) - T * eps ** 2 / 2)
    assert abs(J - P(-C + eps * sqrt(T))) < 4 * se and se < 0.01
    assert abs(cost - T * eps ** 2 / 2) < 0.02 and ess < len(y)


def test_a_useless_judge_buys_nothing():
    x, y = _data(50000, 3)
    r2, _ = efficiency(y, x[..., 2].sum(1), boots=2)
    assert abs(r2) < 5e-4 and predicted(0.3, 0.0, 5.0) - 0.3 < 1e-6
