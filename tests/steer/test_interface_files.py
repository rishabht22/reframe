import numpy as np
import pytest

from reframe.steer.interface import ResidualInterface, SteeringInterface, full, load_interface, random_basis, save_interface
from reframe.steer.response import energy, overlap, response_matrix


def test_saved_interfaces_load_unchanged(tmp_path):
    rng = np.random.default_rng(0)
    a = SteeringInterface("a", np.stack([random_basis(28, 8, rng) for _ in range(4)]), [1, 0, 0, 1])
    b = ResidualInterface("b", 0.1, [1, 1, 0, 1])
    for itf in (a, b):
        save_interface(tmp_path / "x.npz", itf)
        assert load_interface(tmp_path / "x.npz").manifest() == itf.manifest()


def test_response_matrix_of_a_linear_decoder():
    rng = np.random.default_rng(0)
    M = rng.normal(size=(6, 6)) * 1e-3                                   # small, so the clip at 1 is inactive

    class Pol:
        D = 6
        def decode(self, o, w): return w @ M.T, None
    C = response_matrix(Pol(), np.zeros((3, 2)), rng)
    np.testing.assert_allclose(C, M.T @ M, rtol=1e-6, atol=1e-12)
    assert energy(C, np.eye(6)) == pytest.approx(1)
    U = random_basis(6, 2, rng)
    assert overlap(U, U @ random_basis(2, 2, rng)) == pytest.approx(1)   # does not depend on the basis of the subspace


def test_objective_kinds():
    from reframe.steer.objectives import OBJECTIVES
    from reframe.steer.phases import RULES
    o = OBJECTIVES["can"]["precise"]
    obs = np.zeros(23)
    obs[9:11] = np.asarray(RULES["can"].goal) + [0.03, 0.0]
    assert o.reward("can", obs, True) == 1 and o.reward("can", obs, False) == 0
    obs[9] += 0.05
    assert o.reward("can", obs, True) == 0 and OBJECTIVES["can"]["success"].reward("can", obs, True) == 1
