"""The steering interface: which noise directions the actor controls in each phase.

``U`` has shape [P, D, k], one orthonormal basis per phase.  The noise given to the frozen policy is

    w = U_p (b z) + (I - U_p U_p^T) eps,     z in [-1, 1]^k from the actor,  eps ~ N(0, I),  p = current phase,

so the actor sets k coordinates within [-b, b] and all other directions keep their original Gaussian noise.  Every
method is a choice of U: a fixed basis repeats the same matrix for all phases, full steering uses the identity.

This rule belongs to the first development runs (B1, B2, soft actor-critic).  The final runs and every number of the paper about training
take only the directions U from these files; the noise is then w = eps + U mu(s), see ``ppo_run.py``.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .labels import PHASES, PhaseRule, phase_labels


class SteeringInterface:
    def __init__(self, U, rule: PhaseRule, bound: float = 1.5, meta: dict | None = None):
        U = np.asarray(U, dtype=np.float64)
        if U.ndim != 3 or U.shape[0] != len(PHASES):
            raise ValueError(f"U must be [{len(PHASES)}, D, k], got {U.shape}")
        err = np.abs(np.einsum("pdi,pdj->pij", U, U) - np.eye(U.shape[2])).max()
        if err > 1e-6:
            raise ValueError(f"bases are not orthonormal (error {err:.1e})")
        self.U, self.rule, self.bound, self.meta = U, rule, float(bound), meta or {}
        self.D, self.k = U.shape[1:]

    @classmethod
    def full(cls, D, rule, bound=1.5):
        return cls(np.repeat(np.eye(D)[None], len(PHASES), 0), rule, bound, dict(kind="full"))

    def phase(self, obs) -> int:
        return int(phase_labels(obs, self.rule)[0])

    def noise(self, z, p: int, eps) -> np.ndarray:
        U = self.U[p]
        return eps + U @ (self.bound * np.asarray(z) - U.T @ eps)

    def frozen_z(self, p: int, eps) -> np.ndarray:
        """The actor output that reproduces the frozen policy's own noise, up to clipping at the bound."""
        return np.clip(self.U[p].T @ eps / self.bound, -1.0, 1.0)

    def sha256(self) -> str:
        h = hashlib.sha256(self.U.tobytes())
        h.update(json.dumps([self.rule.__dict__, self.bound], sort_keys=True, default=list).encode())
        return h.hexdigest()

    def save(self, path):
        np.savez(path, U=self.U, bound=self.bound, rule=json.dumps(self.rule.__dict__), meta=json.dumps(self.meta))

    @classmethod
    def load(cls, path):
        d = np.load(Path(path))
        r = json.loads(str(d["rule"]))
        r["target_xy"] = tuple(r["target_xy"])
        return cls(d["U"], PhaseRule(**r), float(d["bound"]), json.loads(str(d["meta"])))
