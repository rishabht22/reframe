"""Rankings on a linear toy decoder with a known gripper switch."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from reframe.phase.response import kept, ranking_matrix, response_grams, responses, top_basis


class Toy:
    """14 noise numbers, chunk of 2 steps x 7 entries.  Arm entry j follows noise j; the gripper is a steep switch on
    noise 6 that is only active when the state is positive."""
    spec = SimpleNamespace(noise_dim=14)

    def normalize_obs(self, s):
        return s

    def decode_normalized(self, s, w):
        a = w.reshape(-1, 2, 7).clone() * torch.tensor([1.0, 0.9, 0.8, 0.1, 0.1, 0.1, 0.0])
        a[..., 6] = torch.where(s[:, :1] > 0, torch.tanh(50 * w[:, 6:7]), -torch.ones(1))
        return a


@pytest.fixture
def R():
    s = np.r_[np.ones((3, 1)), -np.ones((27, 1))]                     # the switch matters in one state out of ten
    return responses(Toy(), s, np.zeros((30, 14)))


def test_central_and_forward_differences_agree_on_a_linear_map():
    s, w = -np.ones((4, 1)), np.random.default_rng(0).normal(size=(4, 14))
    a, b = responses(Toy(), s, w), responses(Toy(), s, w, forward=True)
    np.testing.assert_allclose(a, b, atol=1e-4)
    np.testing.assert_allclose(np.einsum("nia,nja->nij", a, a), response_grams(Toy(), s, w))


def test_raw_ranking_follows_the_rare_switch_and_balanced_ranking_does_not(R):
    e = np.eye(14)[:, [6]]
    assert np.abs(top_basis(ranking_matrix(R, "raw"), 1).T @ e) > 0.999
    assert np.abs(top_basis(ranking_matrix(R, "balanced"), 1).T @ e) < 0.1


def test_channel_rankings_ignore_the_other_channel(R):
    assert abs(ranking_matrix(R, "arm")[6, 6]) < 1e-9
    G = ranking_matrix(R, "gripper")
    assert kept(np.eye(14)[:, [6]], G) > 0.999                        # states without a gripper response are left out
    for kind in ("balanced", "arm", "gripper"):
        assert abs(np.trace(ranking_matrix(R, kind)) - 1) < 1e-9
    with pytest.raises(ValueError):
        ranking_matrix(R, "other")
