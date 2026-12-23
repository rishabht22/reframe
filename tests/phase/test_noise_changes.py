import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from noise_changes import changes  # noqa: E402


def test_changes_are_paired_and_the_group_is_an_average():
    r = changes(dict(all=[0, 0, 1, 1], a=[1, 1, 1, 1], r1=[0, 1, 1, 1], r2=[0, 0, 1, 0]), "all", ("random", ["r1", "r2"]))
    assert "all" not in r
    assert r["a"]["minus_reference"]["mean"] == pytest.approx(0.5) and r["random"]["minus_reference"]["mean"] == pytest.approx(0.0)
    assert r["a"]["minus_random"]["mean"] == pytest.approx(0.5) and "minus_random" not in r["r1"]
    lo, hi = r["a"]["minus_reference"]["ci95"]
    assert lo + hi == pytest.approx(1.0) and hi - lo == pytest.approx(2 * 3.182446 * 0.5773503 / 2, rel=1e-5)
