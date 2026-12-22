"""The comparison behind gate G1, on response matrices with a known answer."""
import importlib.util

import numpy as np

from reframe.paths import REPO

spec = importlib.util.spec_from_file_location("run_phase_response", REPO / "scripts/run_phase_response.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
SHARE = np.full(4, 0.25)


def _data(shared, seed=0, n_ep=40, per=4, D=12, noise=0.05):
    """Each of 4 phases responds along 2 directions: its own, or the same two for all phases."""
    rng = np.random.default_rng(seed)
    Q = np.linalg.qr(rng.normal(size=(D, D)))[0]
    G, ph, ep = [], [], []
    for e in range(n_ep):
        for p in range(4):
            d = Q[:, :2] if shared else Q[:, 2 * p:2 * p + 2]
            for _ in range(per):
                R = d @ rng.normal(size=(2, 6)) + noise * rng.normal(size=(D, 6))
                G.append(R @ R.T); ph.append(p); ep.append(e)
    return np.array(G), np.array(ph), np.array(ep)


def test_phase_bases_win_when_phases_differ():
    r = mod.compare(*_data(shared=False), [2, 8], 200, np.random.default_rng(0), SHARE)
    assert len(mod.gate_g1(r, 0.10)) == 4
    assert all(v["k"]["2"]["gain"] > 0.3 and v["k"]["2"]["gain_ci95"][0] > 0.3 for v in r.values())
    assert all(abs(v["k"]["8"]["gain"]) < 0.02 for v in r.values())             # 8 shared directions cover all four phases


def test_no_gain_when_phases_share_directions():
    """At k = 1 the two shared directions are equally strong, so the top one is arbitrary and the gain is only noise."""
    for seed in range(10):
        r = mod.compare(*_data(shared=True, seed=seed), [1, 2, 4, 8], 200, np.random.default_rng(0), SHARE)
        assert all(abs(x["gain"]) < 0.01 for v in r.values() for k, x in v["k"].items() if k != "1")
        assert mod.gate_g1(r, 0.10) == []


def test_global_basis_uses_the_natural_phase_frequencies():
    G, ph, ep = _data(shared=False)
    r = mod.compare(G, ph, ep, [2], 10, np.random.default_rng(0), np.array([0.97, 0.01, 0.01, 0.01]))
    assert r["approach"]["k"]["2"]["global"] > 0.9 and r["place"]["k"]["2"]["global"] < 0.2


def test_held_out_states_never_shape_the_bases():
    G, ph, ep = _data(shared=False)
    H = G.copy()
    H[ep % 2 == 1] = 7.0 * G[ep % 2 == 1]                                        # rescaling test states changes no share
    a, b = (mod.compare(x, ph, ep, [2], 10, np.random.default_rng(0), SHARE) for x in (G, H))
    for p in a:
        assert np.isclose(a[p]["k"]["2"]["phase"], b[p]["k"]["2"]["phase"])
