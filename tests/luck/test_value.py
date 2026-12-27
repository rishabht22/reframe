import numpy as np

from reframe.luck.value import gae, value


def test_gae_sums_to_the_outcome_minus_the_first_value():
    V, reward, last = np.array([.5, .6, .2, .4, .7]), np.array([0, 0, 1., 0, 0]), np.array([0, 0, 1, 0, 1], bool)
    A = gae(V, reward, last, 1.0)
    assert np.allclose(A, [.5, .4, .8, -.4, -.7])                    # outcome minus value
    assert np.allclose(gae(V, reward, last, 0.0), [.1, -.4, .8, .3, -.7])      # change of the value in one decision
    assert np.isclose(gae(V, reward, last, 0.5)[0], .1 - .4 / 2 + .8 / 4)


def test_values_come_from_networks_that_did_not_see_the_rollout():
    """Outcomes are pure chance but constant within a rollout, and every rollout has its own state: a network that saw a rollout can memorise it, the others cannot."""
    g = np.random.default_rng(0)
    n = 60
    row = np.repeat(np.arange(n), 5)
    S, y = g.normal(size=(n, 20))[row].astype(np.float32), g.integers(0, 2, n)[row].astype(np.float32)
    V = value(S, row, y, np.ones(len(y), bool), steps=400, batch=64)
    assert abs(np.corrcoef(V, y)[0, 1]) < 0.45
    everything = value(S, row, y, row < n // 2, steps=400, batch=64)
    assert np.isfinite(everything).all() and abs(np.corrcoef(everything[row >= n // 2], y[row >= n // 2])[0, 1]) < 0.6


def test_value_learns_a_signal():
    g = np.random.default_rng(0)
    S = g.normal(size=(4000, 3)).astype(np.float32)
    y = (S[:, 0] + g.normal(size=4000) > 0).astype(np.float32)
    V = value(S, np.arange(4000), y, np.ones(4000, bool), steps=300)
    assert np.corrcoef(V, S[:, 0])[0, 1] > 0.85 and 0 <= V.min() and V.max() <= 1


def test_value_learns_when_the_inputs_vary_little():
    """Normalised robot states often move in a small part of [-1, 1]; what matters here is a product of two of them."""
    g = np.random.default_rng(0)
    z = g.normal(size=(4000, 6)).astype(np.float32)
    signal = z[:, 0] * z[:, 1]
    y = (signal + 0.3 * g.normal(size=4000) > 0).astype(np.float32)
    V = value(0.3 + 0.02 * z, np.arange(4000), y, np.ones(4000, bool), steps=500)
    assert np.corrcoef(V, np.sign(signal))[0, 1] > 0.6


def test_value_function_that_knows_the_controller():
    """The second controller earns 1 more per rollout from the same states.  A value function without this knowledge answers with the average of both; with it, it answers for the newest controller, also for old rollouts."""
    from types import SimpleNamespace

    from reframe.luck.select import Settings, values
    g, N, T = np.random.default_rng(0), 300, 5
    row, it = np.repeat(np.arange(2 * N), T), np.repeat([0, 1], N * T)
    S = g.normal(size=(len(row), 3)).astype(np.float32)
    y = (S[:, 0] + it + 0.3 * g.normal(size=len(row))).astype(np.float32)
    d = SimpleNamespace(S=S, row=row, y=y, iteration=it, new=1, sizes=np.array([N, N]), score=np.repeat([0.0, 1.0], N), unit=1.0, episodes=2 * N)
    error = lambda c: np.abs(values(d, c, 0) - (S[:, 0] + 1)).mean()  # noqa: E731
    assert error(Settings(value_knows=True)) < 0.15 and error(Settings(value_knows=False)) > 0.35
    keep = row >= 100
    assert len(values(d, Settings(value_knows=True), 0, keep)) == keep.sum()
