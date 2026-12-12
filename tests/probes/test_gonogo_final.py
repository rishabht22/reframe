"""Final-analysis rules: PSS comparator candidate, no-map path, recomputed sensitivity blocks, gate_passed (D-026, D-028, D-029, D-031)."""
import hashlib, json, sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import probe_gonogo_power as pg
import probe_gonogo_real as real
from reframe.experiments import source_gonogo as sg
from reframe.experiments.source_gonogo import select_stage


def data(structure="flip", rq=0.0138, seed=3):
    L = pg.ALIGNED
    fit, val, te = pg.datasets(structure, 0.04, rq, seed, L)
    te["state_idx"] = np.arange(len(te["ep"]))
    return fit, val, te, L


def test_pss_candidate_is_chosen_on_validation_energy_and_both_scores_are_reported():
    fit, val, te, L = data()
    from reframe.experiments.source_gonogo import _ab_halves, _grads
    from reframe.geometry.bases import reward_linear_basis
    ia, ib = _ab_halves(64, 256, 5); gA, gB = _grads(val["x"], val["b"], ia, ib)
    good = reward_linear_basis(gA, gB, val["v"], 0.1 * float(np.median(fit["v"])), 8).U.numpy()      # fitted on the validation states: scores higher there
    bad = np.eye(28)[:, [8, 9, 10, 11, 12, 13, 14, 15]]
    out, U, T, eps = select_stage(fit, val, k=8, use_agop=False, oracle_map=pg.OracleMap("flip", L), extra_bases={"PSS": good})
    assert set(out["linear_candidates_val_rho"]) == {"U_R", "PSS"} and out["linear_basis"] == "PSS"
    out2, U2, *_ = select_stage(fit, val, k=8, use_agop=False, oracle_map=pg.OracleMap("flip", L), extra_bases={"PSS": bad})
    assert out2["linear_basis"] == "U_R" and out2["linear_candidates_val_rho"]["PSS"] < out2["linear_candidates_val_rho"]["U_R"]


def test_pss_file_is_verified_against_its_manifest(tmp_path, monkeypatch):
    U = np.linalg.qr(np.random.default_rng(0).standard_normal((28, 8)))[0]
    np.save(tmp_path / "U_pss.npy", U)
    man = dict(run="r1", bases=dict(U_pss=dict(sha256=hashlib.sha256((tmp_path / "U_pss.npy").read_bytes()).hexdigest())))
    (tmp_path / "manifest.json").write_text(json.dumps(man))
    monkeypatch.setattr(real, "PSS_DIR", tmp_path)
    assert np.array_equal(real.load_pss("r1"), U)
    with pytest.raises(SystemExit):
        real.load_pss("other_run")
    np.save(tmp_path / "U_pss.npy", U + 1e-3)
    with pytest.raises(SystemExit):
        real.load_pss("r1")


def test_no_map_path_has_reported_verdict_and_sensitivity_lines():
    fit, val, te, L = data()
    out, U, T, eps = select_stage(fit, val, k=8, use_agop=False, oracle_map=pg.OracleMap("flip", L))
    out["no_map_selected"] = True
    mask = np.ones(te["x"].shape[:2], dtype=bool); mask[:5, 0] = False
    r = sg.test_stage(out, U, T, eps, te, n_boot=50, exclude_test=[0, 1, 2], test_mask=mask)
    assert r["verdict"] == "no map selected" and r["reported_verdict"] == "no map selected"
    assert r["linear_energy"]["lo"] == r["linear_energy"]["lo"]          # finite
    assert r["sensitivity_without_states"]["n_kept"] == 125 and r["sensitivity_first_occurrence"]["n_dropped"] == 5
    assert np.isfinite(r["sensitivity_without_states"]["linear_energy"]["est"]) and np.isfinite(r["sensitivity_first_occurrence"]["linear_energy"]["est"])


def test_sensitivity_blocks_are_recomputed_on_kept_states_and_draws():
    fit, val, te, L = data()
    out, U, T, eps = select_stage(fit, val, k=8, use_agop=False, oracle_map=pg.OracleMap("flip", L))
    excl = list(range(0, 60))
    r = sg.test_stage(out, U, T, eps, te, n_boot=50, exclude_test=excl)
    keep = np.setdiff1d(np.arange(128), excl)
    sub = {k: (v[keep] if isinstance(v, np.ndarray) and v.shape[:1] == (128,) else v) for k, v in te.items()}
    sub["state_idx"] = np.arange(len(keep))
    ref = sg.test_stage(out, U, T, eps, sub, n_boot=50)
    assert np.allclose(r["sensitivity_without_states"]["block_differences"], ref["block_differences"], rtol=1e-6)
    assert not np.allclose(r["block_differences"], ref["block_differences"])
    mask = np.ones(te["x"].shape[:2], dtype=bool); mask[:, :60] = False                    # drops most draws of block 0
    r2 = sg.test_stage(out, U, T, eps, te, n_boot=50, test_mask=mask)
    assert r2["sensitivity_first_occurrence"]["block_differences"] != r2["block_differences"]


@pytest.mark.parametrize("gate,verdict,reported", [(False, "no-go", "inconclusive"), (True, "no-go", "no-go"), (False, "go", "go")])
def test_gate_passed_converts_no_go_to_inconclusive(gate, verdict, reported):
    structure, rq = ("flip", 0.0138 * 2) if verdict == "go" else ("flip", 0.0)
    fit, val, te, L = data(structure, rq)
    out, U, T, eps = select_stage(fit, val, k=8, use_agop=False, oracle_map=pg.OracleMap(structure, L))
    r = sg.test_stage(out, U, T, eps, te, n_boot=100, gate_passed=gate)
    assert r["verdict"] == verdict and r["reported_verdict"] == reported and r["gate_passed"] is gate
    out["no_map_selected"] = True
    r = sg.test_stage(out, U, T, eps, te, n_boot=50, gate_passed=gate)
    assert r["reported_verdict"] == ("inconclusive" if not gate else "no map selected")


def test_settings_file_requires_gate_passed(tmp_path):
    f = tmp_path / "s.json"
    f.write_text(json.dumps({"settings": {"a": {}}}))
    with pytest.raises(SystemExit):
        real.read_settings(f)
    f.write_text(json.dumps({"gate_passed": "yes", "settings": {"a": {}}}))
    with pytest.raises(SystemExit):
        real.read_settings(f)
    f.write_text(json.dumps({"gate_passed": False, "settings": {"a": {}}}))
    assert real.read_settings(f)["gate_passed"] is False
