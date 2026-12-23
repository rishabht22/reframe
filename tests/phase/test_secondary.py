"""Secondary measures use successful episodes only for the time, and the table marks the best method, never the frozen policy."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from make_tables import ROWS, render  # noqa: E402
from secondary import compare, measures  # noqa: E402


def test_measures_and_pairs():
    assert measures("1101", [100, 200, 300, 160]) == dict(benchmark=0.75, seconds=pytest.approx(8.0))
    r = compare({1: dict(benchmark=0.6, seconds=7.0), 2: dict(benchmark=0.8, seconds=8.0)}, {1: dict(benchmark=0.5, seconds=9.0), 2: dict(benchmark=0.7, seconds=8.0)})
    assert r["benchmark"]["minus_frozen"]["mean"] == pytest.approx(0.1) and r["seconds"]["minus_frozen"]["mean"] == pytest.approx(-1.0)


def test_table():
    d = lambda m: dict(n=5, mean=m, ci95=[m - 0.05, m + 0.05])
    meth = {m: dict(final=d(0.5 + 0.01 * i)) | ({} if m == "constant_noise" else dict(auc=d(0.4 + 0.01 * i))) for i, (m, _) in enumerate(ROWS[1:])}
    a = dict(settings=dict(D1=dict(metric="success_auc", start=d(0.9), methods=meth), D2=dict(metric="objective_auc", start=d(0.9), methods=meth)))
    b = dict(D2=dict(frozen=dict(benchmark=d(0.95)), methods={m: dict(benchmark=d(0.8)) for m in meth}))
    rows = {l.split(" & ")[0]: l for l in render(a, b).splitlines() if " & " in l}
    assert "textbf" not in rows["Frozen policy"] and rows["Constant noise"].split(" & ")[2] == "--"
    assert rows["Residual actions"].count("textbf") == 3 and rows["Constant noise"].count("textbf") == 3      # AUC twice, then final twice; all share the best benchmark score
