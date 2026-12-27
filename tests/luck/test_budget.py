"""Step size from the efficiency."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from iterate import budget, earlier, finished, pooled_correlation, pooled_efficiency, rollouts, worse  # noqa: E402

MANY = 10 ** 9


def test_fixed_and_guarded():
    assert budget(dict(nats=3), -0.1, 100, 1) == 3 and budget(dict(nats=3, guard=True), -0.1, 100, 1) == 0 and budget(dict(nats=3, guard=True), 0.1, 100, 1) == 3


@pytest.mark.parametrize("r2,p", [(0.001, 0.5), (0.01, 0.5), (0.02, 0.9), (0.02, 0.99)])
def test_the_step_maximises_gain_minus_cost(r2, p):
    """The frozen policy succeeds half of the time, the present controller with probability p."""
    k, sd0, sd = 480, 0.5, (p * (1 - p)) ** 0.5
    c = np.linspace(0, 60, 600001)
    best = c[np.argmax(sd * np.sqrt(2 * c * r2) - sd0 / np.sqrt(2 * k) * c)]
    assert budget(dict(nats=100, per_r2=k), r2, MANY, (sd / sd0) ** 2) == pytest.approx(best, abs=2e-3, rel=1e-2)


def test_limits():
    s = dict(nats=12, per_r2=480)
    assert budget(s, 0.5, 100, 1) == 12 and budget(s, -0.02, 100, 1) == 0 and budget(s, 0.01, 100, 1) == 0 and budget(s, 0.02, MANY, 5) == budget(s, 0.02, MANY, 1)


def test_average_step_without_a_signal():
    """Outcome and critic are independent: subtracting 1 / N halves the average step, from k / (2 N) to 0.24 k / N."""
    g, N = np.random.default_rng(0), 200
    y, z = g.normal(size=(20000, N)), g.normal(size=(20000, N))
    y, z = y - y.mean(1, keepdims=True), z - z.mean(1, keepdims=True)
    r = (y * z).sum(1) / np.sqrt((y ** 2).sum(1) * (z ** 2).sum(1))
    s = dict(nats=1e9, per_r2=480)
    assert np.mean([budget(s, np.sign(q) * q * q, MANY, 1) for q in r]) == pytest.approx(480 / (2 * N), rel=0.05)
    assert np.mean([budget(s, np.sign(q) * q * q, N, 1) for q in r]) == pytest.approx(0.242 * 480 / N, rel=0.05)


def test_pooled_efficiency():
    F = [0.5, 0.8, 0.95]
    assert pooled_efficiency([], 0.04, 200, 0.8, F) == (pytest.approx(0.04), 200) and pooled_efficiency([], -0.04, 200, 0.8, F)[0] == pytest.approx(-0.04)
    hist = [dict(r2=0.09, r2s=[0.0, 0.01, 0.09], rollouts=100), dict(r2=-0.04, r2s=[-0.04], rollouts=300)]      # correlations of the estimate 0.8: 0.1 and -0.2
    r2, n = pooled_efficiency(hist, 0.09, 400, 0.8, F)
    assert n == 800 and r2 == pytest.approx(((0.1 * 100 - 0.2 * 300 + 0.3 * 400) / 800) ** 2)


def test_pooling_finds_a_weak_signal():
    """A correlation of 0.08 with 220 rollouts per iteration: one iteration often gives no step at all, four rarely do."""
    g, N, m = np.random.default_rng(1), 220, 4
    s = dict(nats=12, per_r2=480)
    r = 0.08 + g.normal(size=(4000, m)) / N ** 0.5
    sq = lambda v: float(np.sign(v) * v * v)  # noqa: E731
    one = np.array([budget(s, sq(q[-1]), N, 1) for q in r])
    four = np.array([budget(s, *pooled_efficiency([dict(r2=sq(v), r2s=[sq(v)], rollouts=N) for v in q[:-1]], sq(q[-1]), N, 0.8, [0.5, 0.8, 0.95]), 1) for q in r])
    best = 480 * 0.08 ** 2
    assert (one == 0).mean() > 0.35 and (four == 0).mean() < 0.12 and np.abs(four - best).mean() < 0.65 * np.abs(one - best).mean()


def test_pooled_correlation():
    F = [0.5, 0.8, 0.95]
    r2, noise = pooled_correlation([], -0.2, 0.05, 100, 0.8, F)
    assert r2 == pytest.approx(-0.04) and noise == pytest.approx(0.0025)
    hist = [dict(r=[0.0, 0.1, 0.3], r_se=[0.1, 0.02, 0.1], rollouts=100), dict(r=[0.3], r_se=[0.04], rollouts=100)]
    r2, noise = pooled_correlation(hist, 0.2, 0.03, 200, 0.8, F)
    assert r2 == pytest.approx((0.1 / 4 + 0.3 / 4 + 0.2 / 2) ** 2) and noise == pytest.approx((0.02 ** 2 + 0.04 ** 2) / 16 + 0.03 ** 2 / 4)
    assert budget(dict(nats=100, per_r2=2000), r2, 200, 1.0, noise) == pytest.approx(min(100, 2000 * (r2 - noise)))


@pytest.mark.parametrize("signal", [0.0, 0.1])
def test_correlation_from_single_decisions(signal):
    """A process whose outcome is a sum of rewards: Cov(y, sum A_t) = E sum_t A_t (return after t - value).  The estimate is unbiased, and with a good value function its error is much smaller."""
    g, N, T, runs = np.random.default_rng(2), 200, 40, 400
    plain, fine = [], []
    for _ in range(runs):
        A, e, s0 = g.normal(size=(N, T)), g.normal(size=(N, T)), g.normal(size=N) * 5
        reward = signal * A + e                                             # the value of the start is s0, later states add nothing
        y = s0 + reward.sum(1)
        after = reward[:, ::-1].cumsum(1)[:, ::-1]                          # return after t minus the value of the state
        plain.append(np.cov(y, A.sum(1))[0, 1]); fine.append((A * after).sum(1).mean())
    truth = signal * T
    for v in (plain, fine):
        assert abs(np.mean(v) - truth) < 4 * np.std(v) / runs ** 0.5
    assert np.std(fine) < 0.8 * np.std(plain)


def test_limit_of_certain_success():
    s = dict(nats=1000, per_r2=2000, certain=True)
    assert budget(s, 0.05, 200, 1.0, 0.006, 0.45) == pytest.approx(0.55 / (0.9 * 0.044))
    assert budget(s, 0.05, 200, 1.0, 0.006) == pytest.approx(88.0)                 # returns have no such limit
    assert budget(s, 0.007, 200, 1.0, 0.002, 0.45) == pytest.approx(10.0)          # a weak critic is limited by the constant
    assert budget(s, 0.05, 200, 1.0, 0.006, 1.0) == 0.0


def test_number_of_rollouts_and_end():
    s = dict(rollouts=256, steps=64000, first_steps=102400, iterations=30, total=200000)
    assert rollouts(s, "", [], 1000) == 102 and rollouts(s, "", [], 400) == 256 and rollouts(s, "", [], 300) == 256
    h = [dict(rollouts=102, steps=51000)]
    assert rollouts(s, "", h, 1000) == 128
    assert not finished(s, h) and finished(s, h * 4) and finished(dict(iterations=1), h) and not finished(dict(iterations=2), h)
    assert finished(s | dict(deploy=dict(steps=60000)), h * 3) and not finished(s, h * 3)


def test_undo():
    q = lambda k, y, se=0.03, n=200: dict(id=k, score=y, se=se, rollouts=n)  # noqa: E731
    assert worse([], q(0, .5)) is None and worse([q(0, .5)], q(1, .43)) is None        # within two standard errors of the difference
    assert worse([q(0, .5)], q(1, .4)) == 0
    assert worse([q(0, .5), q(1, .8), q(2, .75)], q(3, .7)) == 1 and worse([q(0, .5), q(1, .8), q(2, .75)], q(3, .72)) is None
    # the best controller was run twice: its two scores count together, so a lucky first score does not stay
    assert worse([q(1, .8), q(2, .6), q(1, .66)], q(3, .7)) is None


def test_which_iterations_are_averaged():
    h = [dict(id=i, r2s=[0.0], n=n) for n, i in enumerate((0, 1, 1, 3, 3))]
    h[2].pop("r2s")                                                  # this iteration was undone: nothing was measured
    n = lambda q: [g["n"] for g in q]  # noqa: E731
    assert n(earlier(dict(pool=4), h, 3)) == [3, 4] and n(earlier({}, h, 3)) == [] and n(earlier(dict(pool=3), h[:2], 2)) == [0, 1]
    assert n(earlier(dict(pool="controller"), h, 3)) == [3, 4] and n(earlier(dict(pool="controller"), h, 1)) == [1] and n(earlier(dict(pool="controller"), h, 5)) == []
