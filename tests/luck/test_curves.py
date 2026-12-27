"""Learning curves: steps belong to the right score, and the summary is the average over the budget."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from curves import curve, summary  # noqa: E402


def test_score_of_an_iteration_belongs_to_the_steps_before_it():
    h = [dict(steps=100, score=0.4, se=0.1), dict(steps=60, score=0.6, se=0.1), dict(steps=60, score=0.8, se=0.1)]
    x, y, _ = curve(dict(history=h), "iterations")
    assert list(x) == [0, 100, 160] and list(y) == [0.4, 0.6, 0.8]


def test_full_length_counting():
    h = [dict(steps=100, rollouts=2, score=0.4, se=0.1), dict(steps=60, rollouts=1, score=0.6, se=0.1), dict(steps=60, rollouts=1, score=0.8, se=0.1)]
    assert list(curve(h, "iterations", 300)[0]) == [0, 600, 900]


def test_evaluations_do_not_count_as_steps():
    x, y, se = curve(dict(evals=[dict(steps=0, score=0.5, outcomes="0101"), dict(steps=50, score=0.75, outcomes="0111")]), "evaluations")
    assert list(x) == [0, 50] and list(y) == [0.5, 0.75] and se[0] == pytest.approx((1 / 12) ** 0.5)


def test_average_over_the_budget():
    r = summary(np.array([0, 100, 200]), np.array([0.0, 1.0, 1.0]), 150)
    assert r["average"] == pytest.approx((50 + 50) / 150) and r["final"] == 1 and r["covered"] == 1
    short = summary(np.array([0, 100]), np.array([0.0, 1.0]), 200)
    assert short["average"] == pytest.approx((50 + 100) / 200) and short["covered"] == 0.5
