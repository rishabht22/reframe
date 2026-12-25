"""The estimators against functions whose Hermite coefficients are known."""
import numpy as np
import pytest

from reframe.luck import anatomy as an

D = 6


def _draws(prob, n, seed, conts=2):
    r = np.random.default_rng(seed)
    x = r.standard_normal((n, D))
    p = prob(x)
    assert p.min() >= 0 and p.max() <= 1
    return x, r.random((n, conts)) < p[:, None]


def _average(prob, fn, n=64, reps=6000):
    v = np.array([fn(*_draws(prob, n, s)) for s in range(reps)])
    return v.mean(0), v.std(0) / np.sqrt(reps)


# bounded functions with exactly known first- and second-order parts: E[x sin(cx)] = c exp(-c^2/2), E[(x^2-1) cos(cx)] = -c^2 exp(-c^2/2)
C = 1.0
LINEAR = lambda x: 0.5 + 0.4 * np.sin(C * x[:, 0])
SQUARE = lambda x: 0.5 + 0.4 * np.cos(C * x[:, 1])
FLAT = lambda x: np.full(len(x), 0.3)
G1 = 0.4 * C * np.exp(-C ** 2 / 2)
H2 = -0.4 * C ** 2 * np.exp(-C ** 2 / 2)


@pytest.mark.parametrize("prob, first, second", [(LINEAR, G1 ** 2, 0.0), (SQUARE, 0.0, H2 ** 2 / 2), (FLAT, 0.0, 0.0)])
def test_energies_are_unbiased(prob, first, second):
    m, se = _average(prob, lambda x, y: (an.pair_energy(x, y), an.pair_energy(an.second_order(x), y)))
    assert abs(m[0] - first) < 4 * se[0] + 0.02 * first
    assert abs(m[1] - second) < 4 * se[1] + 0.02 * second


def test_noise_variance_equals_the_variance_of_the_value():
    m, se = _average(LINEAR, lambda x, y: (an.noise_variance(y),))
    truth = 0.16 * (1 - np.exp(-2 * C ** 2)) / 2
    assert abs(m[0] - truth) < 4 * se[0]


def test_gradient_and_size_coefficients():
    m, se = _average(LINEAR, lambda x, y: an.coefficient(x, y), reps=3000)
    assert abs(m[0] - G1) < 4 * se[0] and np.all(np.abs(m[1:]) < 4.5 * se[1:])
    m, se = _average(SQUARE, lambda x, y: an.coefficient(an.size_feature(x), y), reps=3000)
    assert abs(m[0] - H2 / np.sqrt(2 * D)) < 4 * se[0]                       # negative: this function wants less noise


def test_gram_trace_matches_energy_and_capture_is_directional():
    x, y = _draws(LINEAR, 50, 0)
    G = an.pair_gram(x, y)
    assert np.isclose(np.trace(G), an.pair_energy(x, y))
    m, se = _average(LINEAR, lambda x, y: (an.captured(np.eye(D)[:, :1], an.pair_gram(x, y)), an.captured(np.eye(D)[:, 1:], an.pair_gram(x, y))), reps=3000)
    assert abs(m[0] - G1 ** 2) < 4 * se[0] + 0.02 * G1 ** 2 and abs(m[1]) < 4 * se[1]


def test_second_order_features_are_orthonormal():
    x = np.random.default_rng(0).standard_normal((400000, 3))
    P = np.concatenate([x, an.second_order(x)], 1)
    assert np.abs(P.T @ P / len(x) - np.eye(P.shape[1])).max() < 0.02
