"""PDF p.13 row 'Jacobian': autodiff vs finite differences; |det| = 1 in small dimensions."""
import os

import pytest
import torch

torch.set_num_threads(min(6, int(os.environ.get("OMP_NUM_THREADS", 6))))
from reframe.transforms import Compose, FixedOrthogonalMap, TwistMap, random_nonlinear_map


def jac_autodiff(f, z):
    return torch.autograd.functional.jacobian(lambda u: f(u.unsqueeze(0))[0], z)


def jac_fd(f, z, h=1e-6):
    D = z.numel()
    cols = []
    for k in range(D):
        e = torch.zeros(D, dtype=z.dtype)
        e[k] = h
        cols.append((f((z + e).unsqueeze(0))[0] - f((z - e).unsqueeze(0))[0]) / (2 * h))
    return torch.stack(cols, 1)


@pytest.mark.parametrize("D", [2, 3, 4, 6])
def test_autodiff_vs_finite_differences_and_unit_determinant(D):
    torch.manual_seed(D)
    T = Compose([random_nonlinear_map(D, seed=D, last_scale=2.0), FixedOrthogonalMap(D, seed=1),
                 random_nonlinear_map(D, seed=D + 10, last_scale=2.0)]).double()
    for _ in range(25):
        z = torch.randn(D, dtype=torch.double)
        for f in (T, T.inverse):
            Ja, Jf = jac_autodiff(f, z), jac_fd(f, z)
            # finite differences of a very steep map (entries up to ~1e3) are accurate to about 1e-6 of the largest entry (error ~ h^2 f''')
            assert torch.allclose(Ja, Jf, atol=1e-5 * float(Ja.abs().max()), rtol=1e-5), (Ja - Jf).abs().max()
            assert abs(torch.linalg.det(Ja).abs().item() - 1.0) < 1e-9
        # inverse Jacobian is the matrix inverse of the forward Jacobian
        Jt = jac_autodiff(T, z)
        Ji = jac_autodiff(T.inverse, T(z.unsqueeze(0))[0])
        assert torch.allclose(Ji @ Jt, torch.eye(D, dtype=torch.double), atol=1e-8)


def test_determinant_is_exactly_one_even_for_sharp_maps():
    """det = 1 holds algebraically (antisymmetry of R^T R'), not just for mild angle nets."""
    torch.manual_seed(0)
    T = random_nonlinear_map(5, seed=3, last_scale=20.0).double()
    for _ in range(20):
        z = torch.randn(5, dtype=torch.double)
        assert abs(torch.linalg.det(jac_autodiff(T, z)).item() - 1.0) < 1e-7


def test_twist_determinant_and_gradient():
    T = TwistMap(2.0).double()
    z = torch.randn(2, dtype=torch.double)
    assert abs(torch.linalg.det(jac_autodiff(T, z)).item() - 1) < 1e-9
    assert torch.allclose(jac_autodiff(T, z), jac_fd(T, z), atol=1e-6)
