"""Regression checks for the D-029 seeding collision and for stream reuse."""
import torch

from reframe.probes.common import NoiseStream


def test_version1_reproduces_a_known_repeated_probe_vector():
    """D-029 observable: two structured keys emit the same version-1 noise vector.

    The keys are fit state 0 draw 84 and validation state 25 draw 156 of
    ``ext_can_e5000_v1`` (run seed 20261215). Their low 32 seed bits differ
    (3542088588 and 3542088149), so this regression locks the repeated vector,
    not an equality of those bits. Version 2 separates the same keys.
    """
    seed = 20261215
    a = NoiseStream(seed, "probe_noise", 0, 84, version=1).randn(1, 28)
    b = NoiseStream(seed, "probe_noise", 100025, 156, version=1).randn(1, 28)
    assert torch.equal(a, b)
    c = NoiseStream(seed, "probe_noise", 0, 84, version=2).randn(1, 28)
    d = NoiseStream(seed, "probe_noise", 100025, 156, version=2).randn(1, 28)
    assert not torch.equal(c, d)


def test_version2_structured_grid_has_distinct_vectors():
    seen = set()
    n = 0
    for sid in range(24):
        for draw in range(24):
            row = NoiseStream(1, "probe_noise", sid, draw, version=2).randn(16)
            seen.add(row.numpy().tobytes())
            n += 1
    assert len(seen) == n


def test_a_stream_is_reproducible_and_neighbouring_indices_differ():
    a = NoiseStream(3, "probe_noise", 4, 5, version=2).randn(32)
    b = NoiseStream(3, "probe_noise", 4, 5, version=2).randn(32)
    c = NoiseStream(3, "probe_noise", 4, 6, version=2).randn(32)
    assert torch.equal(a, b)
    assert not torch.equal(a, c)


def test_named_streams_with_the_same_index_are_not_the_same_sequence():
    probe = NoiseStream(3, "probe_noise", 4, 5, version=2).randn(32)
    base = NoiseStream(3, "base_noise", 4, 5, version=2).randn(32)
    cont = NoiseStream(3, "cont_noise", 4, 5, version=2).randn(32)
    assert not torch.equal(probe, base)
    assert not torch.equal(probe, cont)
    assert not torch.equal(base, cont)


def test_draws_inside_one_state_do_not_repeat_under_version2():
    rows = [NoiseStream(9, "probe_noise", 7, draw, version=2).randn(28).numpy().tobytes() for draw in range(288)]
    assert len(set(rows)) == 288
