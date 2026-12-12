"""D-033: all-pairs U_R with eq. 8 weights, pooled quantity, go rule, gain over the unselected basis."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from reframe.geometry.bases import linear_matrix_allpairs, reward_linear_basis, reward_linear_basis_allpairs
from reframe.experiments import source_gonogo as sg
from reframe.experiments.source_gonogo import _ab_halves, _grads, _verdict, pooled_stats, select_stage
import probe_gonogo_power as pg


def planted(S, n, D=12, seed=0, Q=2):
    rng = np.random.default_rng(seed)
    g = np.zeros(D); g[0] = 0.6; g[1] = -0.4; g[2] = 0.3                      # E g g^T has rank 1, direction g/|g|
    x = rng.standard_normal((S, n, D))
    a = rng.uniform(0.5, 1.5, (S, 1, 1))
    b = a * (x @ g)[..., None] + rng.standard_normal((S, n, Q))
    v = (b ** 2).mean(1)
    return x, b, v, g


def test_same_expectation_as_the_ab_matrix_and_lower_noise():
    S, n, eps = 40, 64, 0.05
    M1, M2 = [], []
    for seed in range(60):
        x, b, v, g = planted(S, n, seed=seed)
        M1.append(linear_matrix_allpairs(x, b, v, eps).numpy())
        ia, ib = _ab_halves(S, n, seed)
        gA, gB = _grads(x, b, ia, ib)
        from reframe.geometry.energy import linear_matrix
        M2.append(linear_matrix(torch.as_tensor(gA), torch.as_tensor(gB), torch.as_tensor(v), eps).numpy())
    M1, M2 = np.array(M1), np.array(M2)
    d = M1.mean(0) - M2.mean(0)
    se = np.sqrt(M1.var(0) / 60 + M2.var(0) / 60)
    assert (np.abs(d) < 5 * se + 1e-12).all()                       # same expectation, entry by entry
    assert M1.var(0).sum() < M2.var(0).sum()                         # no split noise


def test_recovers_a_planted_direction_at_least_as_well_on_average():
    ua, ub = [], []
    for seed in range(60):
        x, b, v, g = planted(30, 32, seed=seed)
        u = g / np.linalg.norm(g)
        Ua = reward_linear_basis_allpairs(x, b, v, 0.05, 1).U.numpy()[:, 0]
        ia, ib = _ab_halves(30, 32, seed); gA, gB = _grads(x, b, ia, ib)
        Ub = reward_linear_basis(gA, gB, v, 0.05, 1).U.numpy()[:, 0]
        ua.append(float((Ua @ u) ** 2)); ub.append(float((Ub @ u) ** 2))
    assert np.mean(ua) >= np.mean(ub) - 0.01, (np.mean(ua), np.mean(ub))


def test_select_stage_uses_allpairs_by_default_and_ab_on_request():
    fit, val, te = pg.datasets("flip", 0.04, 0.0138, 3)
    o1, U1, *_ = select_stage(fit, val, k=8, use_agop=False, oracle_map=pg.OracleMap("flip", pg.ALIGNED))
    o2, U2, *_ = select_stage(fit, val, k=8, use_agop=False, oracle_map=pg.OracleMap("flip", pg.ALIGNED), ur_estimator="ab")
    assert o1["ur_estimator"] == "allpairs" and o2["ur_estimator"] == "ab"
    assert not np.allclose(o1["linear_candidates_val_rho"]["U_R"], o2["linear_candidates_val_rho"]["U_R"], rtol=1e-6)


def test_pooled_quantity_and_go_rule():
    rng = np.random.default_rng(0)
    S = 60; ep = np.arange(S); v = np.ones((S, 2)); e_lin = 0.04 + 0.01 * rng.standard_normal((S, 2)); e_map = e_lin * 1.3
    p = pooled_stats(e_lin, e_map, v, ep, 300, 0)
    assert abs(p["linear"]["est"] - e_lin.mean()) < 1e-12 and abs(p["gain"]["est"] - ((e_map.mean(0)).mean() / e_lin.mean(0).mean() - 1)) < 1e-12
    assert p["linear"]["lo"] < p["linear"]["est"] < p["linear"]["hi"] and p["gain"]["lo"] < 0.3 < p["gain"]["hi"]
    g = (0.2, 0.05, 0.4)
    assert _verdict(0.01, g, 3, 0.1) == "go" and _verdict(0.01, g, 3, -0.01) == "inconclusive" and _verdict(0.01, g, 3, None) == "go"
    assert _verdict(0.01, (0.05, -0.1, 0.1), 3, 0.1) == "no-go"


def test_test_stage_reports_pooled_and_gain_over_unselected_basis_and_same_rule_in_sensitivity():
    fit, val, te = pg.datasets("flip", 0.04, 0.0276, 3)
    te["state_idx"] = np.arange(128)
    good = np.eye(28)[:, [pg.A, pg.I, pg.J, 0, 2, 3, 4, 7]]
    out, U, T, eps = select_stage(fit, val, k=8, use_agop=False, oracle_map=pg.OracleMap("flip", pg.ALIGNED), extra_bases={"PSS": good})
    Uo = np.asarray(out["other_basis_array"])
    assert out["other_basis"] in ("U_R", "PSS") and out["other_basis"] != out["linear_basis"] and Uo.shape == (28, 8)
    r = sg.test_stage(out, U, T, eps, te, n_boot=200, exclude_test=[0, 1, 2], U_other=Uo)
    assert "gain_over_unselected_basis" in r and r["gain_over_unselected_basis"]["pooled"]["gain"]["est"] == r["gain_over_unselected_basis"]["pooled"]["gain"]["est"]
    assert r["pooled"]["gain"]["est"] > 0 and r["pooled"]["linear"]["lo"] > 0
    s = r["sensitivity_without_states"]
    assert s["pooled"]["gain"]["est"] > 0 and s["verdict"] == _verdict(s["linear_energy"]["lo"], (s["gain"]["est"], s["gain"]["lo"], s["gain"]["hi"]), s["blocks_positive"], s["pooled"]["gain"]["est"])
    v0 = r["verdict"]
    r2 = sg.test_stage(out, U, T, eps, te, n_boot=200, U_other=Uo)
    assert r2["verdict"] == v0                                                 # the extra report does not change the verdict
