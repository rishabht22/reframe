"""Which noise directions the frozen policy's action chunk responds to (the recipe of PSS, arXiv 2609.33765, re-implemented)."""
from __future__ import annotations

import numpy as np


def response_matrix(pol, obs, rng, delta=0.05) -> np.ndarray:
    """Mean of J^T J over the states ``obs`` [N, ds], with J the finite-difference Jacobian of the normalised, clipped action
    chunk with respect to the noise, at one noise draw per state. Returns [D, D]."""
    C = np.zeros((pol.D, pol.D))
    for o in obs:
        w = rng.standard_normal(pol.D)
        a, _ = pol.decode(o, np.concatenate([w[None], w + delta * np.eye(pol.D)]))
        a = np.clip(a, -1, 1).astype(np.float64)
        R = (a[1:] - a[0]) / delta                  # row i: response to noise direction i
        C += R @ R.T
    return C / len(obs)


def energy(C, U) -> float:
    """Share of the mean squared response that the basis U [D, k] keeps."""
    return float(np.trace(U.T @ C @ U) / np.trace(C))


def overlap(U, V) -> float:
    """Mean squared cosine of the principal angles between two subspaces of equal size. 1 = same, k/D = random."""
    return float(np.linalg.norm(U.T @ V) ** 2 / U.shape[1])
