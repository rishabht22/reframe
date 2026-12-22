"""Constant-noise search: sequential halving finds the best candidate and respects the step budget."""
import numpy as np

from reframe.phase.ticket import halving


def test_halving_finds_the_best_of_noisy_candidates():
    p = np.linspace(0.0, 0.9, 16)
    rng = np.random.default_rng(0)
    seen = {}

    def play(c, ep):
        seen.setdefault(ep, []).append(c)
        return float(rng.random() < p[int(c)]), 10

    best, log, steps = halving(np.arange(16), play, 25, 10**9)
    assert best >= 13 and [r["kept"] for r in log] == [8, 4, 2, 1]
    assert steps == 10 * 25 * (16 + 8 + 4 + 2) == log[-1]["steps"]
    assert len(seen[0]) == 16 and len(seen[99]) == 2       # new episodes every round, shared by all candidates still in the race


def test_halving_stops_at_the_budget():
    best, log, steps = halving(np.arange(8), lambda c, ep: (float(c == 5), 10), 2, 150)
    assert best == 5 and steps == 160 and len(log) == 1
