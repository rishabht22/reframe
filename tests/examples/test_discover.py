"""Conditional reflections: preservation, and source-only recovery of a known pair."""
import torch

from reframe.examples.discover import (
    accessible_energy, directional_scores, reflect, reflect_plane, select_direction, select_reflections,
)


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


def _rotate(z, q):
    return z @ q.T


def test_plane_reflection_preserves_the_standard_gaussian():
    generator = torch.Generator().manual_seed(4)
    raw = torch.randn(6, 2, generator=generator, dtype=torch.float64)
    q, _ = torch.linalg.qr(raw)
    u, v = q[:, 0], q[:, 1]
    z = torch.randn(150_000, 6, dtype=torch.float64)
    y = reflect_plane(z, u, v)
    back = reflect_plane(y, u, v)
    assert (back - z).abs().max() < 1e-8
    assert y.mean(0).abs().max() < 0.02
    cov = (y.T @ y) / y.shape[0]
    assert (cov - torch.eye(6)).abs().max() < 0.025


def test_true_direction_has_score_one_and_a_rotated_sample_selects_it():
    dim = 8
    q, _ = torch.linalg.qr(torch.randn(dim, dim, dtype=torch.float64))
    # action = z @ q.T uses the rows of q as the planted directions.
    q0, q1, q2 = q[0], q[1], q[2]

    def reward_of(z):
        action = _rotate(z, q)
        sign = torch.where(action[..., 2] < 0, -torch.ones_like(action[..., 2]), torch.ones_like(action[..., 2]))
        return action[..., 0] + sign * action[..., 1]

    torch.manual_seed(5)
    z = torch.randn(32, 256, dim, dtype=torch.float64)
    reward = reward_of(z)
    feature, norms = directional_scores(z, reward, q2.unsqueeze(0), protect=q0)
    assert abs(float(norms[0]) - 1) < 0.08
    assert abs(float(torch.dot(feature[0] / feature[0].norm(), q1)) - 1) < 0.08
    chosen = select_direction(z, reward, n_random=512, energy_margin=0.25)
    assert chosen["direction"] is not None
    u, v = chosen["direction"]
    assert max(abs(float(torch.dot(v, q2))), abs(float(torch.dot(u, q1)))) > 0.9
    assert chosen["val_energy"] > chosen["identity_val_energy"] + 0.25


def test_directional_search_leaves_a_linear_reward_unchanged():
    torch.manual_seed(6)
    z = torch.randn(32, 256, 8, dtype=torch.float64)
    chosen = select_direction(z, z[..., 0], n_random=256)
    assert chosen["direction"] is None


def test_two_reflections_on_the_same_coordinate_are_refused():
    z = torch.randn(10, 3)
    try:
        reflect(z, [(1, 0), (1, 2)])
    except ValueError as err:
        assert "more than once" in str(err)
    else:
        raise AssertionError("expected a refusal")
