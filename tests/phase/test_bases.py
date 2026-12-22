"""The compared interfaces have the structure their names promise."""
import importlib.util

import numpy as np
import pytest

from reframe.paths import REPO

spec = importlib.util.spec_from_file_location("build_interfaces", REPO / "scripts/build_interfaces.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_kinds():
    D, k, rng = 12, 2, np.random.default_rng(0)
    Q = np.linalg.qr(rng.normal(size=(D, D)))[0]
    C = {p: Q[:, 2 * p:2 * p + 2] @ np.diag([2.0, 1.0]) @ Q[:, 2 * p:2 * p + 2].T + 1e-3 * np.eye(D) for p in range(4)}
    share = {0: 0.7, 1: 0.1, 2: 0.1, 3: 0.1}
    B = mod.make_bases(C, share, k, 0, D)
    proj = lambda U: U @ U.T
    for p in range(4):
        np.testing.assert_allclose(proj(B["phase"][p]), Q[:, 2 * p:2 * p + 2] @ Q[:, 2 * p:2 * p + 2].T, atol=1e-8)
        assert np.linalg.norm(proj(B["shuffled"][p]) - proj(B["phase"][p])) > 1        # no phase keeps its own basis
        np.testing.assert_allclose(B["global"][p], B["global"][0]); np.testing.assert_allclose(B["random"][p], B["random"][0])
    np.testing.assert_allclose(proj(B["global"][0]), proj(B["phase"][0]), atol=1e-8)   # the common phase dominates
    assert np.linalg.norm(proj(B["random_phase"][0]) - proj(B["random_phase"][1])) > 0.5
    for U in B.values():
        np.testing.assert_allclose(np.einsum("pdi,pdj->pij", U, U), np.repeat(np.eye(k)[None], 4, 0), atol=1e-10)
    with pytest.raises(ValueError):
        mod.make_bases({0: C[0]}, share, k, 0, D)
