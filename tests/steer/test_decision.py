"""The decision share finds the phase that was built to decide the outcome."""
import numpy as np
import pytest

from reframe.steer.decision import bootstrap, decision_share, value_changes
from reframe.steer.phases import N_PHASES


def episodes(n, decisive, seed=0):
    """Ten decisions, phases 0,0,0,1,1,1,2,2,3,3. A random walk moves only in the decisive phase and its sign is the outcome."""
    rng, ph = np.random.default_rng(seed), np.array([0, 0, 0, 1, 1, 1, 2, 2, 3, 3])
    E = []
    for _ in range(n):
        w = np.where(ph == decisive, rng.normal(size=10), 0.0)
        before = np.concatenate([[0], np.cumsum(w)[:-1]])
        E.append(dict(x=np.c_[before, np.arange(10) / 10, np.eye(N_PHASES)[ph]], y=float(w.sum() > 0)))
    return E, [ph] * n


@pytest.mark.parametrize("decisive", [1, 3])
def test_share_goes_to_the_decisive_phase(decisive):
    E, P = episodes(300, decisive)
    y = np.array([e["y"] for e in E])
    ch, v0 = value_changes(E, folds=3, seeds=1)
    for c, v, t in zip(ch, v0, y):
        assert v + c.sum() == pytest.approx(t, abs=1e-6)            # the changes add up to the outcome
    s = decision_share(P, ch, y, v0)
    assert s.sum() == pytest.approx(1)
    assert s[decisive] > 0.8 and s.argmax() == decisive
    b = bootstrap(P, ch, y, v0, n=200)
    assert np.quantile(b[:, decisive], 0.025) > 0.7


def test_split_is_exact_for_any_value_estimate():
    rng = np.random.default_rng(1)
    P = [rng.integers(N_PHASES, size=8) for _ in range(50)]
    y, v0 = rng.integers(2, size=50).astype(float), rng.random(50)
    ch = [np.diff(np.concatenate([[v], rng.random(7), [t]])) for v, t in zip(v0, y)]
    G = np.stack([np.bincount(p, weights=c, minlength=N_PHASES) for p, c in zip(P, ch)])
    assert np.allclose(G.sum(1), y - v0)
    assert decision_share(P, ch, y, v0).sum() == pytest.approx(1)
