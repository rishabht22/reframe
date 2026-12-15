"""Conditional reflections: preservation, and source-only recovery of a known pair."""
import torch

from reframe.examples.discover import accessible_energy, reflect, select_reflections


def _mixed(z):
    sign = torch.where(z[..., 2] < 0, -torch.ones_like(z[..., 2]), torch.ones_like(z[..., 2]))
    return z[..., 0] + sign * z[..., 1]


def test_reflection_is_an_involution_and_preserves_the_standard_gaussian():
    z = torch.randn(200_000, 4)
    flips = [(1, 2), (0, 3)]
    y = reflect(z, flips)
    back = reflect(y, flips)
    assert (back - z).abs().max() < 1e-6
    assert y.mean(0).abs().max() < 0.015
    cov = (y.T @ y) / y.shape[0]
    assert (cov - torch.eye(4)).abs().max() < 0.02


def test_mixed_reward_selects_the_interacting_pair_and_protects_the_linear_coordinate():
    torch.manual_seed(0)
    z = torch.randn(32, 512, 8)
    chosen = select_reflections(z, _mixed(z), se_mult=5.0, energy_margin=0.25)
    assert chosen["flips"] == [(1, 2)]
    assert 0 in chosen["protected"]
    assert 1 not in chosen["protected"]
    assert chosen["val_energy"] > chosen["identity_val_energy"] + 0.25
    assert chosen["val_energy"] > 1.5


def test_permuted_coordinates_are_recovered_without_being_passed_in():
    perm = torch.tensor([4, 6, 3, 0, 1, 2, 5, 7])

    def reward(z):
        return _mixed(z[..., perm])

    torch.manual_seed(1)
    z = torch.randn(32, 512, 8)
    chosen = select_reflections(z, reward(z))
    assert chosen["flips"] == [(int(perm[1]), int(perm[2]))]
    assert int(perm[0]) in chosen["protected"]


def test_linear_reward_selects_no_reflection():
    torch.manual_seed(2)
    z = torch.randn(32, 512, 8)
    reward = z[..., 0]
    chosen = select_reflections(z, reward)
    assert chosen["flips"] == []
    assert 0 in chosen["protected"]
    assert abs(accessible_energy(z, reward, []) - 1.0) < 0.05


def test_a_reflected_coordinate_cannot_condition_another_reflection():
    z = torch.randn(8, 3)
    try:
        reflect(z, [(1, 2), (2, 1)])
    except ValueError as err:
        assert "condition" in str(err)
    else:
        raise AssertionError("expected a refusal")


def test_two_reflections_on_the_same_coordinate_are_refused():
    z = torch.randn(10, 3)
    try:
        reflect(z, [(1, 0), (1, 2)])
    except ValueError as err:
        assert "more than once" in str(err)
    else:
        raise AssertionError("expected a refusal")
