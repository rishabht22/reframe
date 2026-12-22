"""What the adaptation actor controls: which noise directions, in which manipulation phases.

The frozen policy maps an observation and D-dimensional Gaussian noise w to an action chunk. A steering interface holds one
orthonormal D x k basis U_p and one on/off switch per phase p. In a steered phase the actor output z sets the noise inside the
basis and fresh Gaussian noise fills the rest:

    w = U_p z + (I - U_p U_p^T) eps,   eps ~ N(0, I)

In a phase that is switched off, w = eps, so the pretrained policy acts unchanged. If z ~ N(0, I) then w ~ N(0, I) exactly.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np


@dataclass
class SteeringInterface:
    name: str
    bases: np.ndarray            # [P, D, k], orthonormal columns
    active: np.ndarray           # [P] bool

    def __post_init__(self):
        self.bases = np.asarray(self.bases, dtype=np.float64)
        self.active = np.asarray(self.active, dtype=bool)
        P, D, k = self.bases.shape
        if self.active.shape != (P,):
            raise ValueError("one switch per phase is required")
        if not self.active.any():
            raise ValueError("at least one phase must be steered")
        gram = np.einsum("pdi,pdj->pij", self.bases, self.bases)
        if np.abs(gram - np.eye(k)).max() > 1e-8:
            raise ValueError("bases must have orthonormal columns")

    @property
    def D(self): return self.bases.shape[1]
    @property
    def k(self): return self.bases.shape[2]
    @property
    def n_phases(self): return self.bases.shape[0]

    def compose(self, z, phase: int, eps) -> np.ndarray:
        """z [k] or None, eps [D] -> noise w [D]."""
        if not self.active[phase]:
            return np.array(eps)
        U = self.bases[phase]
        return eps + U @ (z - U.T @ eps)

    def project(self, w, phase: int) -> np.ndarray:
        """Coordinates of noise w [..., D] inside the basis of ``phase``."""
        return w @ self.bases[phase]

    def manifest(self) -> dict:
        h = hashlib.sha256(self.bases.tobytes() + self.active.tobytes()).hexdigest()
        return dict(name=self.name, k=self.k, D=self.D, active=self.active.astype(int).tolist(), sha256=h)


def full(D: int, n_phases: int, active=None) -> SteeringInterface:
    """All D noise directions, i.e. ordinary noise steering when every phase is active."""
    act = np.ones(n_phases, bool) if active is None else active
    return SteeringInterface("full", np.repeat(np.eye(D)[None], n_phases, 0), act)


def random_basis(D: int, k: int, rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(size=(D, k)))
    return q * np.sign(np.diag(r))


def top_directions(C: np.ndarray, k: int) -> np.ndarray:
    """Leading k eigenvectors of a symmetric D x D matrix."""
    w, V = np.linalg.eigh((C + C.T) / 2)
    return V[:, np.argsort(w)[::-1][:k]]
