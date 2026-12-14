"""Seeding version 2 (D-029): numpy generators on the FULL SeedSequence state.

Version 1 (``adapt.SeedStreams``) derived PyTorch generators from one 64-bit number of the SeedSequence, and PyTorch's
CPU generator keeps only the low 32 bits; for structured keys those collide far more often than chance.  Version 2 builds
``numpy.random.Generator(PCG64(SeedSequence(...)))`` objects, which use the whole 128-bit entropy of the sequence; noise
tensors are drawn from them and converted to torch.  Same named streams, same entropy rule (seed and target, NOT the
method), so streams stay shared across methods.

Integer seeds that must be 32-bit (simulator resets: robosuite reseeds numpy with one) are the first 32-bit word of
``generate_state``.  This does NOT make them collision-free: the first word is exactly the number that collided for the
probe streams of D-029.  No repeats were found for the indices used so far (4,000 environment indices, seeds 0 to 2), but
that is an observation, not a guarantee, so every run must call ``check_reset_seeds`` at its start.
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
        index = tuple(int(i) for i in index)
        if name == "environment" and len(index) == 2:
            # Numpy's SeedSequence can give two different (slot, episode) spawn keys the same
            # pool. Square seed 30 collides at (6, 377) and (7, 899). Pack them into one integer.
            slot, episode = index
            if episode < 0 or episode >= 100_000:
                raise ValueError(f"environment episode index {episode} does not fit the pack stride")
            index = (slot * 100_000 + episode,)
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


def check_reset_seeds(streams, n_slots: int, episodes_per_slot: int, n_eval_episodes: int) -> dict:
    """Run-start check: all simulator reset seeds planned for the run are distinct, and no evaluation reset seed equals a
    training reset seed.  Raises ValueError on any coincidence (change the base seed rather than ignoring it)."""
    train = [streams.int_seed("environment", s, n) for s in range(n_slots) for n in range(episodes_per_slot)]
    ev = [streams.int_seed("evaluation", e, 0) for e in range(n_eval_episodes)]
    if len(set(train)) != len(train):
        raise ValueError(f"{len(train) - len(set(train))} repeated training reset seeds")
    if len(set(ev)) != len(ev):
        raise ValueError(f"{len(ev) - len(set(ev))} repeated evaluation reset seeds")
    both = set(train) & set(ev)
    if both:
        raise ValueError(f"{len(both)} evaluation reset seeds coincide with training reset seeds")
    return dict(n_train_seeds=len(train), n_eval_seeds=len(ev))


class TorchStream:
    """Version-1 stream: a torch.Generator behind the common interface (randn, randperm, get_state, set_state)."""

    def __init__(self, gen: torch.Generator):
        self.g = gen

    def randn(self, *shape):
        return torch.randn(*shape, generator=self.g)

    def randperm(self, n):
        return torch.randperm(n, generator=self.g)

    def get_state(self):
        return self.g.get_state()

    def set_state(self, st):
        self.g.set_state(st)


class NumpyStream:
    """Version-2 stream: numpy Generator on the full SeedSequence state behind the same interface."""

    def __init__(self, gen: np.random.Generator):
        self.g = gen

    def randn(self, *shape):
        return randn(self.g, *shape)

    def randperm(self, n):
        return torch.as_tensor(self.g.permutation(n), dtype=torch.long)

    def get_state(self):
        return get_state(self.g)

    def set_state(self, st):
        set_state(self.g, st)


def _stream(self, name, *index):
    return NumpyStream(self.np_gen(name, *index))


SeedStreamsV2.stream = _stream
