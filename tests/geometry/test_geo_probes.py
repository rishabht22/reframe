"""PDF p.13 row 'Probes': synthetic advantage with known gradient; unbiased cross-product within
Monte Carlo error; independent split groups."""
import math
import os

import pytest
import torch

torch.set_num_threads(min(6, int(os.environ.get("OMP_NUM_THREADS", 6))))
from reframe.geometry import cross_energy, crossfit_gradients, gradient_estimate, inverse_noise, split_ab
from reframe.transforms import FixedOrthogonalMap, GaussianPairMap, TwistMap


def mc(shape_gnd, a, T, U, reps, N, baseline=0.0, noise_sd=0.5, overlap=False, seed=0):
    """Replicate the A/B cross-fitted estimator.  b = a.x + noise - baseline_offset (known g_T)."""
    g = torch.Generator().manual_seed(seed)
    D = a.numel()
    est_cross, est_sq = [], []
    for _ in range(reps):
        x = torch.randn(1, N, D, generator=g, dtype=a.dtype)
        b = (x @ a).unsqueeze(-1) + noise_sd * torch.randn(1, N, 1, generator=g, dtype=a.dtype) - baseline
        z = inverse_noise(T, x)
        ia, ib = split_ab(N)
        if overlap:
            ib = torch.cat([ia[: len(ia) // 2], ib[: len(ib) - len(ia) // 2]])
        gA, gB = crossfit_gradients(z, b, ia, ib)
        est_cross.append(cross_energy(gA, gB, U).item())
        gfull = gradient_estimate(z, b)
        est_sq.append(((gfull @ U) ** 2).sum().item())
    t = torch.tensor(est_cross, dtype=torch.double)
    s = torch.tensor(est_sq, dtype=torch.double)
    return t.mean().item(), (t.std() / math.sqrt(reps)).item(), s.mean().item()


def test_known_gradient_orthogonal_map():
    """b = a.x, T = Q  =>  g_T = Q^T a exactly; check with a large sample."""
    torch.manual_seed(0)
    D = 6
    T = FixedOrthogonalMap(D, seed=2).double()
    a = torch.randn(D, dtype=torch.double)
    x = torch.randn(1, 2_000_000, D, dtype=torch.double)
    b = (x @ a).unsqueeze(-1)
    g = gradient_estimate(inverse_noise(T, x), b)[0, 0]
    assert torch.allclose(g, T.Q.T @ a, atol=6e-3 * a.norm().item() + 4e-3)


@pytest.mark.parametrize("kappa", [0.0, 0.5, 1.0, 2.0])
def test_known_gradient_twist(kappa):
    T = TwistMap(kappa).double()
    torch.manual_seed(1)
    x = torch.randn(1, 4_000_000, 2, dtype=torch.double)
    g = gradient_estimate(inverse_noise(T, x), x[..., :1].clone())[0, 0]
    ex = TwistMap.exact_gradient(kappa)
    # the sample-mean standard error of each component is about sqrt(Var/n) <~ 1/2000
    assert abs(g[0].item() - ex[0]) < 0.004 and abs(g[1].item() - ex[1]) < 0.004


def test_cross_product_unbiased_and_squared_estimate_is_biased():
    torch.manual_seed(2)
    D, k, N, reps = 5, 3, 40, 6000
    a = torch.tensor([1.0, -0.5, 0.8, 0.3, 0.9], dtype=torch.double)
    U = torch.eye(D, dtype=torch.double)[:, :k]
    truth = float((U.T @ a).pow(2).sum())
    T = GaussianPairMap(D).double()
    m, se, sq = mc(None, a, T, U, reps, N)
    assert abs(m - truth) < 4 * se, (m, truth, se)
    # naive squared full-sample estimate has positive bias ~ tr Cov / N
    assert sq - truth > 0.05 * truth


def test_cross_product_unbiased_with_arbitrary_independent_baseline_offset():
    """A baseline V_hat that is independent of the sampled x (fitted on other episodes) leaves
    the estimator unbiased because E[T^{-1}(x)] = 0, whatever its error."""
    torch.manual_seed(3)
    D, N, reps = 4, 40, 6000
    a = torch.tensor([0.7, -0.2, 0.5, 1.1], dtype=torch.double)
    U = torch.eye(D, dtype=torch.double)[:, :2]
    truth = float((U.T @ a).pow(2).sum())
    T = FixedOrthogonalMap(D, seed=5).double()
    truth_T = float((U.T @ (T.Q.T @ a)).pow(2).sum())
    m, se, _ = mc(None, a, T, U, reps, N, baseline=3.0)
    assert abs(m - truth_T) < 4 * se, (m, truth_T, se)


def test_cross_product_biased_when_A_and_B_share_samples():
    """Negative control: the independence of A and B is necessary."""
    torch.manual_seed(4)
    D, N, reps = 5, 40, 6000
    a = torch.tensor([1.0, -0.5, 0.8, 0.3, 0.9], dtype=torch.double)
    U = torch.eye(D, dtype=torch.double)[:, :3]
    truth = float((U.T @ a).pow(2).sum())
    T = GaussianPairMap(D).double()
    m, se, _ = mc(None, a, T, U, reps, N, overlap=True)
    assert m - truth > 4 * se


def test_pooled_baseline_on_same_samples_gives_downward_bias_about_g2_over_n():
    """The pooled-mean baseline is NOT independent of the samples; bias = -|g|^2/n + |g|^2/(2n^2), n = |A|."""
    torch.manual_seed(7)
    D, N, reps = 3, 20, 40000
    a = torch.tensor([1.5, 0.0, 0.0], dtype=torch.double)
    g = torch.Generator().manual_seed(1)
    vals = []
    for _ in range(reps):
        x = torch.randn(1, N, D, generator=g, dtype=torch.double)
        b = (x @ a).unsqueeze(-1)
        b = b - b.mean(1, keepdim=True)                       # baseline fitted on the same samples
        ia, ib = split_ab(N)
        gA, gB = crossfit_gradients(x, b, ia, ib)
        vals.append(cross_energy(gA, gB).item())
    v = torch.tensor(vals, dtype=torch.double)
    n = N // 2
    expect = float(a.norm() ** 2) * (1 - 1 / n + 1 / (2 * n * n))
    se = float(v.std() / math.sqrt(reps))
    assert abs(float(v.mean()) - expect) < 4 * se, (float(v.mean()), expect, se)
    assert float(v.mean()) < float(a.norm() ** 2) - 3 * se       # detectably below the unbiased value
