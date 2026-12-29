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


def test_table_of_the_comparison_with_published_curves():
    from curve_numbers import means, numbers, table
    run = lambda a, f: dict(average=a, final=f)  # noqa: E731
    M = means(dict(policies=dict(hopper={"Ours": [run(2500.0, 2900.0), run(2700.0, 3000.0)], "DSRL (published)": [run(2700.0, 3031.0)]}, can_dppo_e5000={"Ours": [run(0.92, 0.968)], "DSRL (published)": [run(0.81, 0.945)], "DPPO (published)": [run(0.6, 0.839)]})))
    n = numbers(M)
    assert (n["CurveHopperOursMean"][0], n["CurveCanOursEnd"][0], n["CurveDsrlMeanWins"][0], n["CurveDppoEndWins"][0]) == ("2{,}600", "96.8", "1", "1")
    t = table(M, dict(hopper="Hopper", can_dppo_e5000="Can e5000")).splitlines()
    assert t[6] == r"Can e5000 & \textbf{92.0} & 81.0 & 60.0 & \textbf{96.8} & 94.5 & 83.9 \\" and t[7] == r"Hopper & 2{,}600 & \textbf{2{,}700} & -- & 2{,}950 & \textbf{3{,}031} & -- \\"
