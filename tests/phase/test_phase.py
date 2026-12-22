"""Phase labels and response matrices, checked on hand-made observations and on a decoder with a known answer."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from reframe.phase.labels import PHASES, PhaseRule, phase_labels
from reframe.phase.response import align, kept, response_grams, top_basis

RULE = PhaseRule(target_xy=(0.2, 0.4), rest_z=0.86, lift=0.02, near=0.06, hold=0.10, place=0.12)


def _obs(eef, obj):
    o = np.zeros(23)
    o[0:3], o[9:12] = eef, obj
    return o


@pytest.mark.parametrize("eef, obj, phase", [
    ((0.0, -0.2, 1.10), (0.1, -0.2, 0.86), "approach"),
    ((0.1, -0.2, 0.88), (0.1, -0.2, 0.86), "grasp"),
    ((0.1, 0.0, 1.02), (0.1, 0.0, 1.00), "transport"),
    ((0.2, 0.38, 0.95), (0.2, 0.38, 0.93), "place"),
    ((0.1, 0.0, 1.20), (0.1, 0.0, 0.95), "approach"),      # falling, no longer in the gripper
])
def test_each_phase(eef, obj, phase):
    assert PHASES[phase_labels(_obs(eef, obj), RULE)[0]] == phase


def test_labels_ignore_everything_but_the_two_positions():
    rng = np.random.default_rng(0)
    a = np.stack([_obs((0.1, -0.2, 0.88), (0.1, -0.2, 0.86))] * 50)
    b = a.copy()
    b[:, 3:9], b[:, 12:] = rng.normal(size=(50, 6)), rng.normal(size=(50, 11))
    assert (phase_labels(a, RULE) == phase_labels(b, RULE)).all()


class LinearDecoder:
    """action = A_s x, with A_s chosen by the sign of the first observation entry."""
    D = 8

    def __init__(self):
        rng = np.random.default_rng(1)
        q = [np.linalg.qr(rng.normal(size=(self.D, self.D)))[0] for _ in range(2)]
        self.dirs = [m[:, :2] for m in q]                      # each phase responds along two directions only
        self.A = torch.as_tensor(np.stack([3.0 * d @ d.T for d in self.dirs]), dtype=torch.float32)
        self.spec = SimpleNamespace(horizon=2, action_dim=4)

    def normalize_obs(self, o):
        return o

    def decode_normalized(self, s, x):
        A = self.A[(s[:, 0] > 0).long()]
        return torch.einsum("nij,nj->ni", A, x).reshape(-1, 2, 4)


def test_response_recovers_known_directions_and_phases_beat_a_global_basis():
    dec, rng = LinearDecoder(), np.random.default_rng(2)
    obs = np.r_[-np.ones((40, 1)), np.ones((40, 1))]
    G = response_grams(dec, obs, rng.normal(size=(80, 8)), batch=100)
    for p, idx in enumerate((slice(0, 40), slice(40, 80))):
        C = G[idx].mean(0)
        np.testing.assert_allclose(C, 9.0 * dec.dirs[p] @ dec.dirs[p].T, atol=1e-3)
        assert kept(top_basis(C, 2), C) == pytest.approx(1.0, abs=1e-6)
        assert kept(top_basis(G.mean(0), 2), C) < 0.9          # two shared directions cannot serve both phases
    assert kept(top_basis(G.mean(0), 4), G.mean(0)) == pytest.approx(1.0, abs=1e-6)


def test_align_keeps_the_subspace_and_reduces_the_distance():
    rng = np.random.default_rng(3)
    U, ref = (np.linalg.qr(rng.normal(size=(28, 4)))[0] for _ in range(2))
    V = align(U, ref)
    np.testing.assert_allclose(V @ V.T, U @ U.T, atol=1e-12)
    np.testing.assert_allclose(V.T @ V, np.eye(4), atol=1e-12)
    assert np.linalg.norm(V - ref) <= np.linalg.norm(U - ref) + 1e-12
