"""The registered rules of stage Y on made-up results with known answers."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import law_table  # noqa: E402
import stage_y  # noqa: E402
from reframe.luck.law import predicted  # noqa: E402

P = [f"p{i}" for i in range(12)]


def measured(share=0.1, r2=None):
    r2 = r2 or {p: 0.01 * i for i, p in enumerate(P)}
    return {p: dict(binary=True, start_share=share, score=0.5, variance=0.25, families={"shift": dict(r2=r2[p]), "shift_balanced4": dict(r2=r2[p])}) for p in P}


def cells(scale=1.0, noise=0.0, dose=1.0, seed=0):
    r = np.random.default_rng(seed)
    out = []
    for i, p in enumerate(P):
        for f, k in (("shift", 0.02 * i), ("shift_balanced4", 0.01 * i)):
            out.append(dict(policy=p, family=f, dose=dose, r2=k ** 2, unit=0.5, se=0.05, predicted_gain=k, gain=scale * k + noise * r.standard_normal()))
    return out


def test_h1_counts_policies():
    assert stage_y.h1(measured(0.1))["passed"] and not stage_y.h1(measured(0.6))["passed"]
    M = measured(0.1)
    for p in P[:3]:
        M[p]["start_share"] = 0.7
    assert stage_y.h1(M)["below_half"] == 9 and not stage_y.h1(M)["passed"]


@pytest.mark.parametrize("scale,ok", [(1.0, True), (0.4, False), (1.6, False), (-1.0, False)])
def test_h2_needs_the_right_slope(scale, ok):
    assert stage_y.h2(cells(scale))["passed"] is ok


def test_h2_fails_when_measured_gains_are_only_noise():
    assert not any(stage_y.h2(cells(0.0, 0.1, seed=s))["passed"] for s in range(20))


def test_h3_ranks_policies():
    M, S = measured(), P[:8]
    cfg = dict(settings={p: dict(policy=p) for p in S})
    T = lambda sign: [dict(config=dict(policy=p), method=m, start=0.4, final=0.4 + sign * 0.02 * i) for i, p in enumerate(S) for m in ("full", "balanced4")]
    assert stage_y.h3(M, T(1), cfg)["spearman"] == pytest.approx(1) and not stage_y.h3(M, T(-1), cfg)["passed"]


def test_h4_uses_the_measured_efficiency_not_the_outcome():
    M = measured()
    for p in P:
        M[p]["families"]["shift"]["r2"], M[p]["families"]["shift_balanced4"]["r2"] = 0.01, 0.05
    R = [dict(policy=p, family=f, dose=3.0, gain=g) for i, p in enumerate(P) for f, g in (("shift", 1.0), ("shift_balanced4", 0.1 + 0.001 * i))]
    out = stage_y.h4(M, R)
    assert set(out["pick"].values()) == {"shift_balanced4"} and out["mean"]["value"] < 0.2 and out["passed"]


def test_rows_pair_the_same_starts_and_use_the_right_unit(tmp_path, monkeypatch):
    monkeypatch.setattr(law_table, "ROOT", tmp_path)
    d, m = tmp_path / "results" / "dep", tmp_path / "results" / "mea"
    d.mkdir(parents=True), m.mkdir(parents=True)
    y0, y1 = [0, 1] * 50, [1, 1] * 25 + [0, 1] * 25
    (m / "a.json").write_text(json.dumps(dict(binary=True, variance=0.25, families=dict(shift=dict(r2=0.04)))))
    (d / "a__frozen.json").write_text(json.dumps(dict(scores=y0)))
    (d / "a__shift__c1.json").write_text(json.dumps(dict(policy="a", family="shift", dose=1, cost=1.0, scores=y1)))
    r, = law_table.rows(dict(name="mea", deployment=dict(name="dep")))
    assert r["gain"] == pytest.approx(0.25 / 0.5) and r["predicted_gain"] == pytest.approx((predicted(0.5, 0.04, 1) - 0.5) / 0.5)
