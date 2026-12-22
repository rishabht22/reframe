"""The compared interfaces have the structure their names promise."""
import importlib.util

import numpy as np

from reframe.paths import REPO

spec = importlib.util.spec_from_file_location("build_interfaces", REPO / "scripts/build_interfaces.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def _responses(n=200):
    """14 noise numbers, one 7-entry step.  Arm entries respond to noise 0-2 (phases 0, 1) or 3-5 (phases 2, 3); the gripper
    responds to noise 13, hugely, in a twentieth of the states."""
    lab, R = np.arange(n) % 4, np.zeros((n, 14, 7))
    for i in range(n):
        for j in range(3):
            R[i, j + (3 if lab[i] >= 2 else 0), j] = 1.0 - 0.1 * j
        R[i, 13, 6] = 50.0 if i % 20 < 1 else 0.0
    return R, lab


def test_kinds():
    R, lab = _responses()
    B = mod.make_bases(R, lab, 3, 0)
    e = np.eye(14)
    energy = lambda U, idx: (U[idx] ** 2).sum()
    assert energy(B["raw"][0], [13]) > 0.99 and energy(B["gripper"][0], [13]) > 0.99
    assert energy(B["arm"][0], [13]) < 1e-9
    for p, idx in ((0, [0, 1, 2]), (1, [0, 1, 2]), (2, [3, 4, 5]), (3, [3, 4, 5])):
        assert energy(B["phase"][p], idx) > 2.5                                      # each phase finds its own directions
    for kind in ("raw", "balanced", "arm", "gripper", "random"):
        assert all(np.array_equal(B[kind][p], B[kind][0]) for p in range(4))
    for U in B.values():
        np.testing.assert_allclose(np.einsum("pdi,pdj->pij", U, U), np.repeat(np.eye(3)[None], 4, 0), atol=1e-10)
    assert "phase" not in mod.make_bases(R[lab < 3], lab[lab < 3], 3, 0)              # a phase without states
