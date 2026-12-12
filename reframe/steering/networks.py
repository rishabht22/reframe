"""Steering actor and critic (PDF p.17: actor 2 x 128 tanh with zero final layer, critic 2 x 256).

Both read the generator's NORMALISED observation.  The actor outputs the k-dimensional mean ``mu`` of the
steered coordinates; its covariance is the fixed identity unless ``learn_std`` is set (D-010 option, a
state-independent diagonal log-std on the k steered coordinates).  The unsteered complement is never
touched by the actor: it stays a fresh standard Gaussian.

Initialisation is a function of the ``init_seed`` only and consumes the RNG in a method-independent order
(actor hidden layers, critic), so with equal seeds all methods start from identical hidden weights; only the
zero final layer depends on k.
"""
from __future__ import annotations

import math
from typing import Sequence

import torch
from torch import nn


def _mlp(sizes: Sequence[int], act=nn.Tanh) -> nn.Sequential:
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(act())
    return nn.Sequential(*layers)


def _orthogonal_hidden(seq: nn.Sequential, gain: float):
    lins = [m for m in seq if isinstance(m, nn.Linear)]
    for m in lins[:-1]:
        nn.init.orthogonal_(m.weight, gain=gain)
        nn.init.zeros_(m.bias)
    return lins[-1]


class MeanActor(nn.Module):
    def __init__(self, obs_dim: int, k: int, hidden: Sequence[int] = (128, 128), learn_std: bool = False,
                 init_log_std: float = 0.0):
        super().__init__()
        self.obs_dim, self.k, self.hidden, self.learn_std = obs_dim, k, tuple(hidden), learn_std
        self.net = _mlp([obs_dim, *hidden, k])
        self.log_std = nn.Parameter(torch.full((k,), float(init_log_std)), requires_grad=learn_std)
        self.init_weights()

    def init_weights(self):
        last = _orthogonal_hidden(self.net, math.sqrt(2.0))
        nn.init.zeros_(last.weight)   # mu(s) == 0 for every s at initialisation (PDF p.12 / p.17)
        nn.init.zeros_(last.bias)

    def forward(self, obs_norm: torch.Tensor) -> torch.Tensor:
        return self.net(obs_norm)

    def std_log(self) -> torch.Tensor:
        """log sigma, [k]; identically zero (unit covariance) unless ``learn_std``."""
        return self.log_std


class ValueCritic(nn.Module):
    def __init__(self, obs_dim: int, hidden: Sequence[int] = (256, 256)):
        super().__init__()
        self.net = _mlp([obs_dim, *hidden, 1])
        self.init_weights()

    def init_weights(self):
        last = _orthogonal_hidden(self.net, math.sqrt(2.0))
        nn.init.orthogonal_(last.weight, gain=1.0)
        nn.init.zeros_(last.bias)

    def forward(self, obs_norm: torch.Tensor) -> torch.Tensor:
        return self.net(obs_norm).squeeze(-1)


def build_networks(obs_dim: int, k: int, init_seed: int, actor_hidden=(128, 128), critic_hidden=(256, 256),
                   learn_std: bool = False, init_log_std: float = 0.0):
    """Actor and critic from a seed (global RNG state is saved and restored)."""
    # The module constructors consume a k-dependent amount of RNG (default Linear init, overwritten below), so the
    # real initialisation is redone from freshly seeded generators: hidden weights then depend on the seed only.
    with torch.random.fork_rng(devices=[]):
        actor = MeanActor(obs_dim, k, actor_hidden, learn_std, init_log_std)
        critic = ValueCritic(obs_dim, critic_hidden)
        torch.manual_seed(int(init_seed) % (2 ** 63))
        actor.init_weights()
        torch.manual_seed((int(init_seed) + 1) % (2 ** 63))
        critic.init_weights()
    return actor, critic
