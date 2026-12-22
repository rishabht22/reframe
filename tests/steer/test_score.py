"""The steering score finds the phase whose noise matters and is close to the true gain in a problem with a known answer."""
import numpy as np
import pytest

from reframe.steer.phases import N_PHASES
from reframe.steer.score import advantages, steering_score


def world(n, decisive, effect=0.15, seed=0):
    """Eight decisions, two per phase. Success probability is 0.5 plus ``effect`` times the first action entry of every decision in
    the decisive phase, so the exact gain for a mean shift m of that entry is 2 * effect * m."""
    rng, ph = np.random.default_rng(seed), np.repeat(np.arange(N_PHASES), 2)
    E = []
    for _ in range(n):
        a, ax = rng.normal(size=(8, 3)), rng.normal(size=(8, 8, 3))
        y = float(rng.random() < 0.5 + effect * a[ph == decisive, 0].sum())
        E.append(dict(s=np.c_[np.arange(8) / 8, np.eye(N_PHASES)[ph]].astype(np.float32), a=a.astype(np.float32), ax=ax.astype(np.float32),
                      g=np.full(8, y, np.float32), phase=ph))
    return E


@pytest.mark.parametrize("decisive", [1, 3])
def test_score_picks_the_decisive_phase_and_predicts_the_gain(decisive):
    E = world(1500, decisive)
    advantages(E, folds=2, updates=600, value_updates=300)
    r = steering_score(E, kl=0.5)
    true = 2 * 0.15 * np.sqrt(2 * 0.5)                               # KL 0.5 allows a mean shift of 1
    assert r["score"].argmax() == decisive and r["lo"][decisive] > 0
    assert 0.5 * true < r["score"][decisive] < 1.3 * true            # an imperfect critic loses some of it
    others = np.delete(np.arange(N_PHASES), decisive)
    assert np.abs(r["score"][others]).max() < 0.4 * r["score"][decisive]


def test_no_effect_scores_zero():
    E = world(600, 0, effect=0.0)
    advantages(E, folds=2, updates=500, value_updates=200)
    r = steering_score(E)
    assert (np.abs(r["score"]) < 5 * r["se"]).all()
