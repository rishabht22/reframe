import numpy as np
import pytest

from reframe.steer.results import curve, load, save, sign_flip_p, t_interval, train_mean


def test_statistics():
    r = dict(train=dict(steps=[100, 300], objective=[1, 0]))
    assert train_mean(r) == pytest.approx(1 / 3)
    np.testing.assert_allclose(curve(r, [100, 200, 300], 100), [1, np.nan, 0])
    m, lo, hi = t_interval([1, 2, 3, 4, 5])
    assert m == 3 and lo == pytest.approx(3 - 2.776445 * np.sqrt(0.5), abs=1e-5) and hi - m == pytest.approx(m - lo)
    assert sign_flip_p([1, 1, 1, 1, 1]) == pytest.approx(2 / 32)
    assert sign_flip_p([1, -1]) == 1


def test_records_round_trip_and_are_deterministic(tmp_path):
    rec = [dict(ckpt="c", objective="o", method="m", seed=s, x=[1, 2.5]) for s in (1, 0)]
    save(rec, tmp_path / "a.gz"); save(rec[::-1], tmp_path / "b.gz")
    assert (tmp_path / "a.gz").read_bytes() == (tmp_path / "b.gz").read_bytes()
    assert [r["seed"] for r in load(tmp_path / "a.gz")] == [0, 1]
