"""D-034: baseline from the state's independent normaliser draws; synthetic offset; the estimate is unbiased, offset independent, null at zero."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import probe_gonogo_power as pg
from reframe.probes.advantage import normalizer_baseline, ESTIMATOR_VERSION
from reframe.geometry.bases import allpairs_energy


def test_normalizer_baseline_definition_and_offset_invariance():
    rng = np.random.default_rng(0); G = rng.standard_normal((5, 40, 2)) + 3.0
    b, v = normalizer_baseline(G, 32)
    assert b.shape == (5, 32, 2) and v.shape == (5, 2)
    np.testing.assert_allclose(b, G[:, :32] - G[:, 32:].mean(1, keepdims=True))
    np.testing.assert_allclose(v, G[:, 32:].var(1, ddof=1))
    b2, v2 = normalizer_baseline(G + rng.standard_normal((5, 1, 2)) * 7, 32)       # any per-state offset cancels exactly
    np.testing.assert_allclose(b2, b, atol=1e-12); np.testing.assert_allclose(v2, v, atol=1e-12)


def test_results_do_not_depend_on_offset_and_offset_is_realistic():
    d0 = pg.gen_structured(64, 256, 32, 0.3, 0.0, np.random.default_rng(3), "flip", offset=0.0)
    d1 = pg.gen_structured(64, 256, 32, 0.3, 0.0, np.random.default_rng(3), "flip", offset=1.0)
    np.testing.assert_allclose(d1["b"], d0["b"], atol=1e-10); np.testing.assert_allclose(d1["v"], d0["v"], atol=1e-10)
    rng = np.random.default_rng(4); o = rng.standard_normal((2000, 1, 2)); G = rng.standard_normal((2000, 100, 2)) + o      # share of the offset in mean G^2
    share = (G.mean(1) ** 2).mean() / (G ** 2).mean()
    assert 0.4 < share < 0.6


def test_energy_unbiased_with_offset_and_null_stays_zero():
    A = pg.ALIGNED[0]
    for rl, true in ((0.3, None), (0.0, 0.0)):
        vals = []
        for seed in range(6):
            d = pg.gen_structured(300, 256, 32, rl, 0.0, np.random.default_rng(seed), "flip", offset=1.0)
            e = allpairs_energy(d["x"], d["b"], np.eye(28)[:, [A]]).numpy()
            vals.append(e.mean(0) if true is None else e.mean(0))
        vals = np.array(vals); m, se = vals.mean(), vals.std() / np.sqrt(vals.size)
        if true is None:
            assert abs(m - 0.3) < 4 * se + 0.01, (m, se)         # planted linear energy rl (mean a_s^2 = 1)
        else:
            assert abs(m) < 4 * se, (m, se)                        # null: zero within noise


def test_cache_key_contains_the_estimator_version(tmp_path, monkeypatch):
    """Arrays cached under another estimator version are never reused: the cache file name and key depend on the version."""
    import probe_gonogo_real as real
    seen = []
    monkeypatch.setattr(real, "PREP_CACHE", tmp_path)

    class Reg:
        gamma = 0.99
        def digest(self): return "r" * 64

    def fake_load(*a, **k):
        seen.append(1); raise RuntimeError("stop")
    monkeypatch.setattr(real, "load_source", fake_load)
    for ver in ("v-old", "v-new"):
        monkeypatch.setattr(real, "ESTIMATOR_VERSION", ver)
        (tmp_path / f"prep_{ver}_run_fit_x.npz").write_bytes(b"")
        try:
            real.prepare(tmp_path / "run", ("fit", "validation"), Reg(), ["a"], None, {}, [0])
        except RuntimeError:
            pass
    assert len(seen) == 2                                         # a file written under one version is not picked up by the other


def test_setting_can_carry_its_own_map_kinds():
    """FitConfig.kinds lets one selection mix map kinds: candidates are setting x kind, each setting with its own list."""
    base = dict(lam=1e-3, lr=3e-4, hidden=16, group_batch=16, updates=20, eval_every=10, patience=0)
    o = pg.one("flip", 0.01, 5, {"a": dict(base, kinds=["identity"]), "b": dict(base, kinds=["adapted_parallel", "adapted_parallel_rand"])},
               layout="random", n_boot=20, variants=("small_random",))
    assert set(o["variant_val_rho"]) == {"a/identity", "b/adapted_parallel", "b/adapted_parallel_rand"}
