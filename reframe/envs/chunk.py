"""Action-chunk wrapper: execute a prefix of length he of an [H, da] chunk (PDF p.3 / p.12)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .robomimic_lowdim import RobomimicLowdimEnv


@dataclass
class ChunkTransition:
    obs: np.ndarray          # observation after the last executed low-level action
    reward: float            # sum_{i<m} gamma^i r_i
    discount: float          # gamma^m, m = executed low-level steps
    steps: int               # m (true number of executed low-level actions)
    terminated: bool         # success termination happened inside the chunk
    truncated: bool          # time limit hit (never together with terminated)
    success: bool            # success observed at any executed step
    rewards: list = field(default_factory=list)  # raw per-step rewards actually executed

    @property
    def done(self) -> bool:
        return self.terminated or self.truncated


class ChunkEnv:
    def __init__(self, env: RobomimicLowdimEnv, gamma: float = 0.99):
        self.env = env
        self.gamma = gamma
        self.total_low_level_steps = 0   # budget counter across episodes (never reset)
        self.decisions = 0               # latent/chunk decisions across episodes

    def reset(self, seed=None) -> np.ndarray:
        return self.env.reset(seed)

    def step_chunk(self, chunk, he: int | None = None) -> ChunkTransition:
        chunk = np.asarray(chunk)
        if chunk.ndim != 2:
            raise ValueError("chunk must be [H, da]")
        he = chunk.shape[0] if he is None else he
        if not 1 <= he <= chunk.shape[0]:
            raise ValueError("he must satisfy 1 <= he <= H")
        R, m, obs = 0.0, 0, None
        rewards, success, term, trunc = [], False, False, False
        for i in range(he):
            res = self.env.step(chunk[i])
            R += (self.gamma ** i) * res.reward
            rewards.append(res.reward)
            m += 1
            obs = res.obs
            success |= res.success
            term, trunc = res.terminated, res.truncated
            if term or trunc:
                break
        self.total_low_level_steps += m
        self.decisions += 1
        return ChunkTransition(obs, R, self.gamma ** m, m, term, trunc, success, rewards)
