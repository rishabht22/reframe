import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import numpy as np
from rounds_judge import interval
from y14_table import TEXT, camera_numbers, camera_table, numbers, table


def test_table_marks_the_best_mean_and_shows_the_spread():
    t = table(dict(can_mh_h1=dict(frozen=[0.57], ours=[0.90, 0.94, 0.92], usual=[0.4, 0.5, 0.6]), walker2d=dict(frozen=[2100.0], ours=[3800.0, 3900.0, 4000.0], usual=[2500.0, 2600.0, 2700.0])))
    rows = [q for q in t.splitlines() if q.startswith(("Can mh", "Walker2d"))]
    assert rows[0] == r"Can mh & 57.0 & -- & -- & 50.0{\scriptsize$\,\pm\,$10.0} & -- & \textbf{92.0}{\scriptsize$\,\pm\,$2.0} \\"
    assert r"\textbf{3{,}900}{\scriptsize$\,\pm\,$100}" in rows[1] and t.index("Can mh") < t.index(r"\midrule" + "\nWalker2d")


def test_numbers_of_the_judgement():
    J = dict(beyond_ppo=interval([0.4, 0.4, 0.4]), gain=interval([-0.1, -0.1]), improved=["a"], worse=[], stable=dict(a=True, b=False), law=dict(n=12, correlation=0.71, slope=0.5), by_policy=dict(a=dict(beyond_ppo=0.5, beyond_ppo_se=0.1), b=dict(beyond_ppo=-0.1, beyond_ppo_se=0.1)))
    n = numbers(J | dict(before_training=dict(correlation=0.9)))
    assert (n["HeldBeyond"], n["HeldGainLow"], n["HeldPpoWins"], n["HeldPpoLosses"], n["HeldStable"], n["HeldKnown"]) == ("0.40", "$-$0.10", "1", "0", "1", "0.90")
    c = camera_numbers(dict(gain=dict(value=0.5, se=0.1), law=dict(n=20, correlation=0.8, slope=0.6), by_policy=dict(a=dict(gain=0.5, gain_se=0.1), b=dict(gain=0.1, gain_se=0.1))))
    assert (c["CameraGain"], c["CameraImproved"], c["CameraSteps"]) == ("0.50", "1", "20") and set(n) | set(c) <= set(TEXT) and not set(n) & set(c)


def test_groups_of_policies_and_large_steps():
    q = lambda f, o, p: dict(frozen=f, ours=o, ppo=p, beyond_ppo=0.5, beyond_ppo_se=0.1)  # noqa: E731
    J = dict(beyond_ppo=interval([0.4, 0.4]), gain=interval([0.1, 0.1]), improved=[], worse=[], stable={}, law=dict(n=12, correlation=0.71, slope=0.5), before_training=dict(correlation=0.9), small_steps=dict(n=2, correlation=0.8, slope=0.9),
             by_policy=dict(can_ph_h1=q(.75, .97, .9), can_mh_h1=q(.56, .93, .5), lift_unet=q(.9, .99, .95), square_unet=q(.3, .5, .3), transport_mlp=q(.02, .02, .01), walker2d=q(2000.0, 3700.0, 2900.0)),
             steps=[dict(budget=200, predicted=4.0, measured=1.0), dict(budget=100, predicted=2.0, measured=1.0), dict(budget=30, predicted=0.1, measured=0.1)])
    n = numbers(J)
    assert (n["HeldCanFromLow"], n["HeldCanFromHigh"], n["HeldCanToLow"], n["HeldCanPpoLow"], n["HeldSquareToHigh"]) == ("56", "75", "93", "50", "50") and set(n) <= set(TEXT)
    assert (n["HeldLargeSteps"], n["HeldLargePredicted"], n["HeldLargeMeasured"], n["HeldSmallSlope"]) == ("2", "3.00", "1.00", "0.90")


def test_success_rate_as_a_competing_predictor():
    from y14_table import partial
    assert partial([1, 2, 3, 4], [2, 3, 4, 5], [4, 1, 3, 2])[0] == 1
    x, y, z = np.random.default_rng(0).normal(size=(3, 4000))
    a, b, c = partial(x + z, z + 0.5 * y, z)                         # x + z tells about the outcome only through z
    assert a > 0.5 and b > 0.8 and abs(c) < 0.06
    assert partial(x + z, z + x, z)[2] > 0.99                        # here it tells everything that z does not


def test_main_table_uses_the_better_ppo_variant():
    from y14_table import short
    t = short(dict(can_mh_h1={"frozen": [0.56], "noise0.7": [0.99], "noise0.5": [0.57], "usual": [0.5, 0.6], "large": [0.6, 0.62], "ours": [0.9, 0.94]}, walker2d=dict(frozen=[2062.0], usual=[2900.0], large=[2800.0], ours=[3700.0])))
    assert r"Can mh & 56.0 & 57.0 & 61.0{\scriptsize$\,\pm\,$1.4} & \textbf{92.0}{\scriptsize$\,\pm\,$2.8} \\" in t and r"Walker2d & 2{,}062 & -- & 2{,}900 & \textbf{3{,}700} \\" in t


def test_replanning_groups():
    from y14_table import replanning
    N = replanning(dict(can_mh_h1=dict(frozen=[0.6], usual=[0.1, 0.3], large=[0.6]), square_ph_h1=dict(frozen=[0.2], usual=[0.0], large=[0.2]), can_unet=dict(frozen=[0.5], usual=[0.7]), walker2d=dict(frozen=[2062.0], usual=[2900.0])))
    assert N == dict(HeldEveryStepFrozen="40.0", HeldEveryStepUsual="10.0", HeldEveryStepLarge="40.0", HeldChunkFrozen="50.0", HeldChunkUsual="70.0")


def test_share_of_measurement_error():
    from y14_table import error_share
    g = np.random.default_rng(1)
    run = lambda true: dict(history=[dict(r=[float(t + 0.05 * e)], r_se=[0.05]) for t, e in zip(true * g.normal(size=5000), g.normal(size=5000))] + [dict(score=1.0)])  # noqa: E731
    assert error_share([run(0.0)]) > 0.95 and abs(error_share([run(0.05)]) - 0.5) < 0.05


def test_camera_policies_have_a_table_with_the_same_columns():
    t, c = table(dict(can_mh_h1=dict(frozen=[0.57], ours=[0.9, 0.9]))), camera_table(dict(can_img=dict(frozen=[0.7], ours=[0.8, 0.9])))
    assert "Can mh" in t and "Can & 70.0" in c and t.splitlines()[:5] == c.splitlines()[:5]
