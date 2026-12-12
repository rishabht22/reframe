import numpy as np
import pytest

from reframe.experiments.stats import (hierarchical_bootstrap, normalized_auc, paired_differences, steps_to_threshold,
                                       wilson_interval)


def test_auc_hand_calculation():
    # success 0.0 at 0, 0.5 at 10k, 1.0 at 20k, budget 20k: trapezoids 0.5*10k*0.25*... = (0+0.5)/2*10k + (0.5+1)/2*10k = 10k
    assert normalized_auc([0, 10000, 20000], [0.0, 0.5, 1.0], 20000, 0, 1) == pytest.approx(0.5)
    # budget inside the last interval: curve to 15k has value 0.75 -> area = 2500 + (0.5+0.75)/2*5000 = 5625 -> /15000
    assert normalized_auc([0, 10000, 20000], [0.0, 0.5, 1.0], 15000, 0, 1) == pytest.approx((2500 + 3125) / 15000)
    # a constant curve normalises with fixed bounds: v=-5 on bounds [-10, 0] -> 0.5
    assert normalized_auc([0, 100], [-5, -5], 100, -10, 0) == pytest.approx(0.5)
    # actual (uneven) steps, as recorded by the runs
    assert normalized_auc([0, 8200, 16500, 24600], [0.4, 0.4, 0.8, 0.8], 24000, 0, 1) == pytest.approx(
        (0.4 * 8200 + (0.4 + 0.8) / 2 * 8300 + 0.8 * (24000 - 16500)) / 24000)


def test_auc_refuses_bad_input():
    with pytest.raises(ValueError): normalized_auc([0, 50], [0, 1], 100, 0, 1)            # no extrapolation
    with pytest.raises(ValueError): normalized_auc([10, 100], [0, 1], 100, 0, 1)          # must start at 0
    with pytest.raises(ValueError): normalized_auc([0, 100], [0, 2], 100, 0, 1)           # outside fixed bounds
    assert normalized_auc([0, 100], [0, 2], 100, 0, 1, clip=True) == pytest.approx(0.5)  # clipped at the points, then interpolated


def test_steps_to_threshold():
    s, v = [0, 10, 20, 30], [0.1, 0.3, 0.6, 0.9]
    assert steps_to_threshold(s, v, 0.5) == 20
    assert steps_to_threshold(s, v, 0.45, interpolate=True) == pytest.approx(10 + 0.15 / 0.3 * 10)
    assert steps_to_threshold(s, v, 0.95) is None


def test_wilson_matches_reference():
    lo, hi = wilson_interval(97, 200)
    assert (lo, hi) == pytest.approx((0.4166738511921625, 0.5538915086079063), abs=1e-4)
    assert wilson_interval(0, 50)[0] == 0.0 and wilson_interval(50, 50)[1] == 1.0


def test_paired_differences():
    r = paired_differences({0: 0.5, 1: 0.6, 2: 0.4}, {0: 0.4, 1: 0.7, 2: 0.1, 3: 0.9})
    assert r["diffs"] == pytest.approx([0.1, -0.1, 0.3]) and r["only_in_b"] == [3] and r["ci95"] is None
    r5 = paired_differences({i: 0.1 * i for i in range(6)}, {i: 0.0 for i in range(6)})
    assert r5["ci95"][0] < r5["mean"] < r5["ci95"][1]


def test_hierarchical_bootstrap_refusals_and_result():
    ok = {t: {s: 0.3 + 0.01 * s + 0.1 * i for s in range(5)} for i, t in enumerate("abc")}
    r = hierarchical_bootstrap(ok, n_boot=500)
    assert r["ci"][0] < r["mean"] < r["ci"][1] and r["n_targets"] == 3
    with pytest.raises(ValueError, match="targets"):
        hierarchical_bootstrap({k: ok[k] for k in "ab"})
    with pytest.raises(ValueError, match="seeds"):
        hierarchical_bootstrap({**ok, "c": {0: 1.0, 1: 2.0, 2: 3.0}})
