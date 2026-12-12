"""Pairing schedule: with a fixed untouched block per layer, 4 layers must still let every
output coordinate depend on every input coordinate."""
import os

import pytest
import torch

torch.set_num_threads(min(6, int(os.environ.get("OMP_NUM_THREADS", 6))))
from reframe.transforms import GaussianPairMap, random_nonlinear_map


@pytest.mark.parametrize("D", [2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 28, 31, 40])
def test_four_layer_parallel_map_is_fully_coupled(D):
    for seed in range(3):
        T = random_nonlinear_map(D, n_layers=4, seed=seed)
        pat = T.dependency_matrix(n_points=3)
        assert pat.all(), f"D={D} seed={seed}: missing dependencies {(~pat).sum().item()}"


def test_each_coordinate_rotated_at_least_once():
    for D in range(2, 41):
        T = GaussianPairMap(D, seed=1)
        rot = set()
        for layer in T.maps:
            rot |= set(layer.pairs.flatten().tolist())
        assert rot == set(range(D)), D


def test_two_layers_are_not_enough_and_three_are():
    """Documents why the default is >= 3 (4): after two layers the group-A outputs only depend on
    their own pair and group B."""
    D = 28
    assert not random_nonlinear_map(D, n_layers=2, seed=0).dependency_matrix(2).all()
    assert random_nonlinear_map(D, n_layers=3, seed=0).dependency_matrix(2).all()


def test_zero_init_map_has_diagonal_dependency_only():
    T = GaussianPairMap(8, seed=0)
    assert torch.equal(T.dependency_matrix(2), torch.eye(8, dtype=torch.bool))


def test_sequential_single_pair_needs_enough_layers():
    D = 6
    full = random_nonlinear_map(D, n_layers=D - 1, mode="sequential", seed=0).dependency_matrix(3)
    short = random_nonlinear_map(D, n_layers=2, mode="sequential", seed=0).dependency_matrix(3)
    assert not short.all()
    # a path of D-1 single-pair layers conditioned on all other coordinates couples everything
    assert full.all()
