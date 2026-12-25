import numpy as np

from reframe.luck.limits import coin_kl, frontier, price_of_success, tilt


def test_frontier_matches_brute_force_for_two_starts():
    v = np.array([0.2, 0.7])
    g = np.linspace(1e-6, 1 - 1e-6, 1500)
    A, B = np.meshgrid(g, g, indexing="ij")
    C, J = (coin_kl(A, v[0]) + coin_kl(B, v[1])) / 2, (A + B) / 2
    for c in (0.01, 0.1, 0.4):
        assert abs(J[C <= c].max() - frontier(v, c)) < 2e-3


def test_ends_of_the_frontier():
    v = np.array([0.0, 0.5, 0.25])
    assert np.isclose(frontier(v, 0.0), v.mean())
    assert np.isclose(frontier(v, 1e3), 2 / 3, atol=1e-6)
    price, fixable = price_of_success(v)
    assert np.isclose(price, (np.log(2) + np.log(4)) / 2) and np.isclose(fixable, 2 / 3)
    assert np.isclose(frontier(v, price * fixable), 2 / 3, atol=1e-6)


def test_bound_holds_for_gaussian_shifts():
    """Success = {x > c} for x ~ N(0, 1); a shift m costs m^2 / 2."""
    from math import erf, sqrt
    P = lambda z: 0.5 * (1 + erf(z / sqrt(2)))
    for c in (-1.0, 0.0, 2.0):
        for m in (0.1, 1.0, 3.0):
            assert coin_kl(P(m - c), P(-c)) <= m * m / 2 + 1e-9


def test_tilt_never_fixes_an_impossible_start():
    assert tilt(np.array([0.0]), 50.0)[0] == 0.0
