"""Factor 1 measures the efficiency without bias, whatever the value function says; factor 0.95 does not if the critic has learned the errors of the value function."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from estimators import correlations, sums

from reframe.luck.value import gae


def test_a_wrong_value_function_only_deceives_the_short_estimate():
    """The noise of every decision moves the state, V believes that this helps, and the critic has learned to go there.  In truth only the last decision matters."""
    n, T, g = 6000, 20, np.random.default_rng(0)
    x = g.standard_normal((n, T))
    y = 0.2 * x[:, -1] + g.standard_normal(n)
    reward = np.zeros((n, T)); reward[:, -1] = y
    V = np.zeros((n, T)); V[:, 1:] = 0.5 * x[:, :-1]                    # the belief: a state reached with large noise is good
    D, last = x.ravel(), np.tile(np.arange(T) == T - 1, n)              # the critic follows the noise in every decision
    row = np.repeat(np.arange(n), T)
    v = sums(D, {k: gae(V.ravel(), reward.ravel(), last, f) for k, f in dict(short=0.95, full=1.0).items()}, row, n)
    r = correlations(v["z"], dict(short=v["short"], full=v["full"]), np.full(n, T ** 0.5), y)
    truth = 0.2 / (T * (1 + 0.2 ** 2)) ** 0.5
    assert abs(r["full"][0] - truth) < 4 * r["full"][1] and abs(r["episode"][0] - truth) < 4 * r["episode"][1]
    assert r["short"][0] > truth + 4 * r["short"][1]
