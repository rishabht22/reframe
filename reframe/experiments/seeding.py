"""Seeding version 2 (D-029): numpy generators on the FULL SeedSequence state.

Version 1 (``adapt.SeedStreams``) derived PyTorch generators from one 64-bit number of the SeedSequence, and PyTorch's
CPU generator keeps only the low 32 bits; for structured keys those collide far more often than chance.  Version 2 builds
``numpy.random.Generator(PCG64(SeedSequence(...)))`` objects, which use the whole 128-bit entropy of the sequence; noise
tensors are drawn from them and converted to torch.  Same named streams, same entropy rule (seed and target, NOT the
method), so streams stay shared across methods.

Integer seeds that must be 32-bit (simulator resets: robosuite reseeds numpy with one) come from ``generate_state`` with
dtype uint32, which mixes the whole sequence; ``torch_seed`` (network initialisation, one per run) is a single such value.
"""
from __future__ import annotations

import hashlib

import numpy as np
import torch

SEED_VERSION = 2
STREAM_NAMES = ("environment", "evaluation", "policy_noise", "network_init", "minibatch", "map_init", "probe_noise",
                "continuation")


class SeedStreamsV2:
    version = 2

    def __init__(self, seed: int, target_id: str):
        self.seed, self.target_id = int(seed), target_id
        self.entropy = [self.seed, int(hashlib.sha256(target_id.encode()).hexdigest()[:8], 16)]

    def seq(self, name: str, *index: int) -> np.random.SeedSequence:
        return np.random.SeedSequence(self.entropy, spawn_key=(STREAM_NAMES.index(name), *map(int, index)))

    def int_seed(self, name: str, *index: int) -> int:
        return int(self.seq(name, *index).generate_state(1, dtype=np.uint32)[0])

    def np_gen(self, name: str, *index: int) -> np.random.Generator:
        return np.random.Generator(np.random.PCG64(self.seq(name, *index)))

    def manifest(self) -> dict:
        return dict(version=2, entropy=self.entropy, target_id=self.target_id,
                    streams={n: dict(spawn_key_prefix=[i]) for i, n in enumerate(STREAM_NAMES)},
                    note="stream i = Generator(PCG64(SeedSequence(entropy, spawn_key=(i, *index)))); shared across methods")


def randn(gen: np.random.Generator, *shape: int) -> torch.Tensor:
    """float32 standard normal tensor from a numpy generator (the generator advances; its state can be saved)."""
    return torch.as_tensor(gen.standard_normal(shape), dtype=torch.float32)


def get_state(gen: np.random.Generator) -> dict:
    return gen.bit_generator.state


def set_state(gen: np.random.Generator, state: dict):
    gen.bit_generator.state = state
