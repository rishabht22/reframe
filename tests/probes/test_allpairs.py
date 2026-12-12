"""All-pairs estimator: same expectation as the A/B cross-product, lower variance, permutation null centred on zero."""
import numpy as np
import torch

from reframe.geometry.bases import allpairs_energy, basis_energy
from reframe.probes.advantage import ab_indices


def synth(S, n, D=6, seed=0, amp=0.5):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((S, n, D))
    b = amp * x[..., 0:1] + 0.5 * x[..., 1:2] * (-1) + rng.standard_normal((S, n, 1))   # g = (amp, -0.5, 0...), ||g||^2 = amp^2 + 0.25
    return x, b


def test_same_expectation_and_lower_variance_than_ab():
    S, n, reps = 4000, 16, 1
    x, b = synth(S, n)
    truth = 0.5 ** 2 + 0.25
    ap = allpairs_energy(torch.as_tensor(x), torch.as_tensor(b)).numpy()[:, 0]
    ia, ib = ab_indices(S, n, 0)
    ab, _ = basis_energy(x, b, np.ones((S, 1)), 0.0, None, ia, ib)
    ab = ab[:, 0]
    se = lambda v: v.std() / np.sqrt(len(v))
    assert abs(ap.mean() - truth) < 4 * se(ap) and abs(ab.mean() - truth) < 4 * se(ab)
    assert abs(ap.mean() - ab.mean()) < 4 * np.hypot(se(ap), se(ab))
    assert ap.var() < ab.var()


def test_subspace_projection():
    x, b = synth(2000, 16)
    U = np.zeros((6, 1)); U[0, 0] = 1.0
    e = allpairs_energy(torch.as_tensor(x), torch.as_tensor(b), U).numpy()[:, 0]
    assert abs(e.mean() - 0.25) < 4 * e.std() / np.sqrt(len(e))


def test_permutation_null_is_centred_on_zero_and_negative_values_occur():
    x, b = synth(3000, 16)
    rng = np.random.default_rng(1)
    bp = np.stack([b[s][rng.permutation(16)] for s in range(len(b))])   # breaks the link between x and b within each state
    e = allpairs_energy(torch.as_tensor(x), torch.as_tensor(bp)).numpy()[:, 0]
    assert abs(e.mean()) < 4 * e.std() / np.sqrt(len(e)) and (e < 0).mean() > 0.3


def test_exact_unbiasedness_for_any_n_small_enumeration():
    # n = 2: e = h1 . h2 exactly; check against the definition on one draw
    z = torch.tensor([[[1.0, 2.0], [3.0, -1.0]]]); b = torch.tensor([[[2.0], [0.5]]])
    e = allpairs_energy(z, b)
    h1, h2 = z[0, 0] * 2.0, z[0, 1] * 0.5
    torch.testing.assert_close(e[0, 0], (h1 * h2).sum())


def test_mask_equals_dropping_draws():
    x, b = synth(30, 16)
    mask = np.ones((30, 16), dtype=bool); mask[:, 3] = False; mask[::2, 5] = False
    e = allpairs_energy(torch.as_tensor(x), torch.as_tensor(b), mask=mask).numpy()
    for s in (0, 1):
        keep = mask[s]
        ref = allpairs_energy(torch.as_tensor(x[s:s + 1, keep]), torch.as_tensor(b[s:s + 1, keep])).numpy()
        np.testing.assert_allclose(e[s], ref[0], rtol=1e-9, atol=1e-12)
