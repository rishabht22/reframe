"""The angle network must see ONLY (untouched block, [obs], the pair's own squared radius).
These tests FAIL for a layer whose angle net is given the pair's original angle or a
coordinate changed in the same layer (see the leaky layers in tf_leaky_layers.py)."""
import math
import os

import numpy as np
import pytest
import torch

torch.set_num_threads(min(6, int(os.environ.get("OMP_NUM_THREADS", 6))))
from reframe.transforms import GaussianPairMap, PairRotationLayer, random_nonlinear_map
from tf_leaky_layers import LeakyAngleLayer


def check_angle_net_inputs(layer, n=256, seed=0):
    """Raise AssertionError unless the angles of every pair depend on the input only through
    (i) the untouched block and (ii) that pair's own squared radius."""
    g = torch.Generator().manual_seed(seed)
    D = layer.dim
    z = torch.randn(n, D, generator=g)
    a0 = layer.angles(z)
    P = layer.n_pairs
    # (2) replace the coordinates of all OTHER pairs (any value, even other radii)
    for p in range(P):
        z2 = z.clone()
        others = [int(c) for q in range(P) if q != p for c in layer.pairs[q]]
        if others:
            z2[:, others] = torch.randn(n, len(others), generator=g)
            a2 = layer.angles(z2)
            assert torch.allclose(a2[:, p], a0[:, p], atol=1e-5), f"pair {p}: depends on another pair's coordinates"
    # (1) rotate each pair by an arbitrary angle at fixed radius  => original angle must not matter
    for p in range(P):
        i, j = int(layer.pairs[p, 0]), int(layer.pairs[p, 1])
        th = torch.rand(n, generator=g) * 2 * math.pi
        c, s = torch.cos(th), torch.sin(th)
        z2 = z.clone()
        z2[:, i] = c * z[:, i] - s * z[:, j]
        z2[:, j] = s * z[:, i] + c * z[:, j]
        a2 = layer.angles(z2)
        assert torch.allclose(a2[:, p], a0[:, p], atol=1e-5), f"pair {p}: angle depends on its original angle"
    # (3) non-vacuous: the untouched block and the own radius DO matter
    if len(layer.cond):
        z2 = z.clone()
        z2[:, layer.cond] = torch.randn(n, len(layer.cond), generator=g)
        assert not torch.allclose(layer.angles(z2), a0, atol=1e-3), "untouched block ignored (vacuous test)"
    z2 = z.clone()
    z2[:, layer.pairs.flatten()] *= 1.7
    assert not torch.allclose(layer.angles(z2), a0, atol=1e-3), "radius ignored (vacuous test)"


def make_good(D=10, pairs=((0, 1), (2, 3), (4, 5)), seed=0):
    cond = [i for i in range(D) if i not in {c for p in pairs for c in p}]
    return PairRotationLayer(D, pairs, cond, zero_init=False, last_scale=2.0, seed=seed)


def test_good_layer_passes():
    with torch.no_grad():
        check_angle_net_inputs(make_good())
        check_angle_net_inputs(make_good(D=2, pairs=((0, 1),)))   # no untouched block at all


def test_every_map_layer_passes():
    with torch.no_grad():
        for D in (4, 7, 28):
            for mode, nl in (("parallel", 4), ("sequential", 6)):
                T = random_nonlinear_map(D, n_layers=nl, mode=mode, seed=2, last_scale=3.0)
                for layer in T.maps:
                    check_angle_net_inputs(layer)


def test_check_fails_if_angle_net_sees_pairs_original_angle():
    layer = LeakyAngleLayer(10, [(0, 1)], list(range(2, 10)), leak="own_angle", last_scale=2.0, seed=1)
    with torch.no_grad(), pytest.raises(AssertionError, match="original angle"):
        check_angle_net_inputs(layer)


def test_check_fails_if_angle_net_sees_same_layer_changed_coordinate():
    layer = LeakyAngleLayer(10, [(0, 1), (2, 3)], list(range(4, 10)), leak="other_pair_coord", last_scale=2.0, seed=1)
    with torch.no_grad(), pytest.raises(AssertionError, match="another pair"):
        check_angle_net_inputs(layer)


@pytest.mark.parametrize("leak", ["own_angle", "other_pair_coord"])
def test_leaky_layer_is_not_invertible_by_the_standard_inverse(leak):
    """Why the rule exists: with a leak, the inverse (which recomputes the angle from the OUTPUT)
    no longer returns the input."""
    layer = LeakyAngleLayer(10, [(0, 1), (2, 3)], list(range(4, 10)), leak=leak, last_scale=2.0, seed=1)
    z = torch.randn(2000, 10)
    with torch.no_grad():
        err = (layer.inverse(layer(z)) - z).norm(dim=-1).max()
    assert err > 1e-2, err


def test_good_layer_is_invertible_and_angle_is_invariant_under_the_rotation():
    layer = make_good()
    z = torch.randn(2000, 10)
    with torch.no_grad():
        x = layer(z)
        assert torch.allclose(layer.angles(x), layer.angles(z), atol=5e-4)   # radius + block unchanged (float32 round-off x steepness)
        assert (layer.inverse(x) - z).norm(dim=-1).max() < 1e-4   # last_scale=2 is a steep angle net


def test_leaky_layer_breaks_the_prior_good_layer_does_not():
    """Statistical symptom of the leak: given the radius the output angle stops being uniform."""
    torch.manual_seed(0)
    N = 200_000
    z = torch.randn(N, 10)

    def angle_moments(layer):
        with torch.no_grad():
            x = layer(z)
        th = torch.atan2(x[:, 1], x[:, 0]).numpy()
        return max(abs(np.mean(np.exp(1j * m * th))) for m in range(1, 9)) * N ** 0.5

    leaky = LeakyAngleLayer(10, [(0, 1)], list(range(2, 10)), leak="own_angle", last_scale=2.0, seed=0)
    good = make_good(pairs=((0, 1),), seed=0)
    assert angle_moments(good) < 4.5          # |sqrt(N) * mean| ~ Rayleigh; P(max over 8 modes > 4.5) < 1e-7
    assert angle_moments(leaky) > 10.0        # observed 28 for this seed


def test_conditioning_never_uses_other_pairs_in_parallel_schedule():
    """Structural: in the library schedule the conditioning block of each layer is disjoint from
    every rotated coordinate, and the pairs are disjoint."""
    for D in (2, 3, 4, 5, 6, 8, 15, 28, 31):
        T = random_nonlinear_map(D, seed=3)
        for layer in T.maps:
            rot = set(layer.pairs.flatten().tolist())
            assert len(rot) == layer.pairs.numel()
            assert rot.isdisjoint(layer.cond.tolist())
