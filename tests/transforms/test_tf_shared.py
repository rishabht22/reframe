"""D-025: angle networks shared across the pairs of a layer (PDF p.7), and the separate-network capacity ablation."""
import pytest
import torch

from reframe.transforms import GaussianPairMap, PairRotationLayer, random_nonlinear_map


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def expected_params(D, shared, hidden=64, n_layers=4):
    from reframe.transforms.maps import parallel_schedule
    tot = 0
    for s in parallel_schedule(D, n_layers, 0):
        P, c = len(s["pairs"]), len(s["cond"])
        n_w = 1 if shared else P
        eff = c + 1 + (P if shared else 0)
        tot += n_w * (eff * hidden + hidden + hidden * hidden + hidden + hidden + 1)
    return tot


def test_shared_is_default_and_flag_is_recorded():
    assert GaussianPairMap(8).shared is True and GaussianPairMap(8, shared=False).shared is False
    assert PairRotationLayer(6, [(0, 1)], cond=[2, 3]).mlp.shared


@pytest.mark.parametrize("D", [8, 28])
def test_parameter_count_shared_vs_separate(D):
    for sh in (True, False):
        assert n_params(GaussianPairMap(D, shared=sh)) == expected_params(D, sh)
    assert n_params(GaussianPairMap(28, shared=True)) < n_params(GaussianPairMap(28, shared=False)) / 4
    assert n_params(GaussianPairMap(28, shared=False)) == 146_972       # the separate-network count of D-025


def test_identity_at_init_shared():
    for D in (2, 3, 28):
        T = GaussianPairMap(D, seed=2, shared=True)
        z = torch.randn(256, D)
        assert torch.equal(T(z), z) and torch.equal(T.inverse(z), z)


@pytest.mark.parametrize("shared", [True, False])
def test_exact_inverse_and_gaussian_preservation(shared):
    torch.manual_seed(0)
    T = random_nonlinear_map(28, seed=4, last_scale=0.5, shared=shared)
    z = torch.randn(200_000, 28)
    with torch.no_grad():
        x = T(z)
        assert ((T.inverse(x) - z).norm(dim=-1) / z.norm(dim=-1)).max() < 1e-4
        assert (x - z).norm(dim=-1).mean() > 0.5                         # not the identity
        assert x.mean(0).abs().max() < 0.02 and (torch.cov(x.T) - torch.eye(28)).abs().max() < 0.03
        assert abs(float((x ** 2).sum(-1).mean()) - 28) < 0.15            # radial second moment preserved


@pytest.mark.parametrize("shared", [True, False])
def test_layer_angles_do_not_depend_on_coordinates_changed_in_the_layer(shared):
    torch.manual_seed(1)
    T = GaussianPairMap(28, seed=0, zero_init=False, last_scale=1.0, shared=shared).double()   # float64: steep networks amplify float32 rounding
    z = torch.randn(64, 28, dtype=torch.double)
    for layer in T.maps:
        a = layer.angles(z)
        out = layer(z)
        assert torch.allclose(layer.angles(out), a, atol=1e-10, rtol=1e-10)   # the output has the same angle inputs
        # rotating the pairs by any other angle keeps radii, hence the angles
        rot = layer._rotate(z, torch.full((64, layer.n_pairs), 0.7, dtype=torch.double))
        assert torch.allclose(layer.angles(rot), a, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("shared", [True, False])
def test_dense_coupling_after_four_layers(shared):
    T = GaussianPairMap(28, n_layers=4, seed=0, zero_init=False, last_scale=1.0, shared=shared)
    assert bool(T.dependency_matrix().all())


def test_pair_label_lets_pairs_rotate_differently_but_is_a_constant():
    torch.manual_seed(2)
    T = GaussianPairMap(8, n_layers=2, seed=0, zero_init=False, last_scale=1.0, shared=True)
    layer = T.maps[0]
    z = torch.randn(32, 8)
    a = layer.angles(z)
    assert a.shape[1] == layer.n_pairs and (a[:, 0] - a[:, 1]).abs().max() > 1e-3
