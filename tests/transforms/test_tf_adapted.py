"""D-031: basis-adapted maps T' = Q T Q^T (parallel 4 layers; sequential 20 layers)."""
import numpy as np
import pytest
import torch

from reframe.transforms import BasisAdaptedMap, completion, adapted_parallel_schedule, adapted_sequential_schedule

FORMS = ("adapted_parallel", "adapted_sequential")


def basis(D=28, k=8, seed=0):
    return np.linalg.qr(np.random.default_rng(seed).standard_normal((D, k)))[0]


def test_Q_is_orthogonal_with_the_basis_in_the_first_columns_and_seeded():
    U = basis()
    Q = completion(U, 3)
    assert np.allclose(Q.T @ Q, np.eye(28), atol=1e-12) and np.allclose(Q[:, :8], U, atol=1e-14)
    assert np.array_equal(Q, completion(U, 3)) and not np.allclose(Q[:, 8:], completion(U, 4)[:, 8:])
    for form in FORMS:
        T = BasisAdaptedMap(U, form)
        assert torch.allclose(T.Q[:, :8], torch.as_tensor(U), atol=1e-14) and torch.allclose(T.Q.T @ T.Q, torch.eye(28, dtype=torch.double), atol=1e-12)


@pytest.mark.parametrize("form", FORMS)
def test_identity_at_initialisation(form):
    T = BasisAdaptedMap(basis(), form)
    z = torch.randn(256, 28)
    assert torch.allclose(T(z), z, atol=1e-5) and torch.allclose(T.inverse(z), z, atol=1e-5)
    z64 = z.double(); T64 = BasisAdaptedMap(basis(), form).double()
    assert torch.allclose(T64(z64), z64, atol=1e-12)


@pytest.mark.parametrize("form", FORMS)
def test_exact_inverse_and_gaussian_preservation(form):
    torch.manual_seed(0)
    T = BasisAdaptedMap(basis(), form, zero_init=False, last_scale=0.5).double()
    z = torch.randn(200_000, 28, dtype=torch.double)
    with torch.no_grad():
        x = T(z)
        assert ((T.inverse(x) - z).norm(dim=-1) / z.norm(dim=-1)).max() < 1e-10         # exact inverse in float64
        assert (x - z).norm(dim=-1).mean() > 0.3
        assert x.mean(0).abs().max() < 0.02 and (torch.cov(x.T) - torch.eye(28, dtype=torch.double)).abs().max() < 0.03
        assert abs(float((x ** 2).sum(-1).mean()) - 28) < 0.15
        T32 = T.float(); z32 = z[:50000].float()
        assert ((T32.inverse(T32(z32)) - z32).norm(dim=-1) / z32.norm(dim=-1)).max() < 1e-3        # float32 error (reported in the run log)


@pytest.mark.parametrize("form", FORMS)
def test_angles_do_not_depend_on_coordinates_changed_in_the_layer(form):
    torch.manual_seed(1)
    T = BasisAdaptedMap(basis(), form, zero_init=False, last_scale=1.0).double()
    z = torch.randn(32, 28, dtype=torch.double)
    for layer in T.maps:
        a = layer.angles(z)
        assert torch.allclose(layer.angles(layer(z)), a, atol=1e-10, rtol=1e-10)
        rot = layer._rotate(z, torch.full((32, layer.n_pairs), 0.7, dtype=torch.double))
        assert torch.allclose(layer.angles(rot), a, atol=1e-10, rtol=1e-10)
        assert not (set(layer.cond.tolist()) & set(layer.pairs.flatten().tolist()))


@pytest.mark.parametrize("form", FORMS)
def test_full_coupling(form):
    assert bool(BasisAdaptedMap(basis(), form, zero_init=False, last_scale=1.0).dependency_matrix().all())


def test_pairing_structure():
    k = 8
    par = adapted_parallel_schedule(28, k, 4, seed=0)
    for s in par:
        ps = s["pairs"]
        assert len(ps) == 7 and len({c for p in ps for c in p}) == 14
        mixed = sum((p[0] < k) != (p[1] < k) for p in ps)
        assert mixed == 4                                                  # as many inside-outside pairs as fit (4 inside per block)
    assert {c for p in par[0]["pairs"] for c in p}.isdisjoint({c for p in par[1]["pairs"] for c in p})      # layers 1, 2 complementary
    assert {frozenset(p) for p in par[0]["pairs"]} != {frozenset(p) for p in par[2]["pairs"]}                 # split redrawn for layers 3, 4
    inside_per_layer = [sorted(c for p in s["pairs"] for c in p if c < k) for s in par]
    assert inside_per_layer[0] != inside_per_layer[2]
    seq = adapted_sequential_schedule(28, k, 20)
    assert len(seq) == 20 and all(len(s["pairs"]) == 1 and len(s["cond"]) == 26 for s in seq)
    outs = [s["pairs"][0][1] for s in seq]
    assert sorted(outs) == list(range(k, 28)) and all(s["pairs"][0][0] < k for s in seq)       # every outside coordinate paired once


def test_parameter_counts_and_hash_includes_form():
    from reframe.experiments.source_fit import map_hash
    n = lambda m: sum(p.numel() for p in m.parameters())
    assert n(BasisAdaptedMap(basis(), "adapted_parallel")) == 22788
    assert n(BasisAdaptedMap(basis(), "adapted_sequential")) == 121620
    assert map_hash(BasisAdaptedMap(basis(), "adapted_parallel")) != map_hash(BasisAdaptedMap(basis(), "adapted_parallel", shared=False))
