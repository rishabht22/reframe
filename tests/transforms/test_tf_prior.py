"""PDF p.13 row 'Prior': norm preservation, moments, marginals, MMD.  Exactness is an
architectural fact (docs/theory/DERIVATIONS.md); these are DIAGNOSTICS that would catch
implementation bugs, not proofs.  Each diagnostic is also shown to reject a deliberately
non-preserving map (power check)."""
import os

import numpy as np
import torch
from scipy import stats

torch.set_num_threads(min(6, int(os.environ.get("OMP_NUM_THREADS", 6))))
from reframe.transforms import Compose, FixedOrthogonalMap, GaussianPairMap, random_nonlinear_map

D, N = 28, 100_000


def make_maps():
    return {
        "random_nonlinear": random_nonlinear_map(D, seed=11),
        "composed": Compose([random_nonlinear_map(D, seed=12), FixedOrthogonalMap(D, seed=1), random_nonlinear_map(D, seed=13)]),
        "sequential": random_nonlinear_map(D, n_layers=14, mode="sequential", seed=14),
    }


def mmd2_unbiased(x, y, bw):
    def k(a, b):
        return torch.exp(-torch.cdist(a, b) ** 2 / (2 * bw ** 2))
    n, m = len(x), len(y)
    kxx, kyy, kxy = k(x, x), k(y, y), k(x, y)
    return ((kxx.sum() - kxx.diag().sum()) / (n * (n - 1)) + (kyy.sum() - kyy.diag().sum()) / (m * (m - 1))
            - 2 * kxy.mean()).item()


def test_norm_preservation():
    torch.manual_seed(0)
    z = torch.randn(N, D)
    with torch.no_grad():
        for name, T in make_maps().items():
            x = T(z)
            assert torch.allclose(x.norm(dim=-1), z.norm(dim=-1), rtol=2e-6, atol=1e-6), name


def test_moments_marginals_radius():
    torch.manual_seed(1)
    z = torch.randn(N, D)
    with torch.no_grad():
        for name, T in make_maps().items():
            x = T(z).double()
            mean_z = x.mean(0) * N ** 0.5                       # ~ N(0,1) per coordinate
            assert mean_z.abs().max() < 4.5, (name, mean_z.abs().max())
            C = (x.T @ x) / N
            # sd of an entry of the sample covariance: sqrt((1+delta_ij)/N)
            sd = torch.sqrt((1 + torch.eye(D, dtype=torch.double)) / N)
            assert ((C - torch.eye(D, dtype=torch.double)).abs() / sd).max() < 5.0, name
            xn = x.numpy()
            # coordinate marginals KS vs N(0,1); a fixed seed makes this deterministic
            ps = np.array([stats.kstest(xn[:, j], "norm").pvalue for j in range(D)])
            assert ps.min() > 1e-4, (name, ps.min())
            assert stats.kstest((x ** 2).sum(-1).numpy(), "chi2", args=(D,)).pvalue > 1e-3, name


def test_two_sample_mmd_not_distinguishable_and_has_power():
    torch.manual_seed(2)
    n = 2000
    bw = (2 * D) ** 0.5
    with torch.no_grad():
        # null distribution of MMD^2 from independent Gaussian pairs
        null = np.array([mmd2_unbiased(torch.randn(n, D), torch.randn(n, D), bw) for _ in range(20)])
        thr = null.mean() + 4 * null.std()
        for name, T in make_maps().items():
            m = mmd2_unbiased(T(torch.randn(n, D)), torch.randn(n, D), bw)
            assert m < thr, (name, m, thr)
        # power check: a non-preserving map (radial rescale by 1.05) must be flagged
        z = torch.randn(n, D)
        bad = mmd2_unbiased(z * 1.05, torch.randn(n, D), bw)
        assert bad > thr, (bad, thr)
