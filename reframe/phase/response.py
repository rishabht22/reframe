"""How strongly each direction of the policy's starting noise changes its action chunk, state by state.

For state s and noise w, R[i] = (f(s, w + d e_i) - f(s, w - d e_i)) / (2 d) is the change of the normalised action chunk
per unit of noise along coordinate i.  G(s) = R R^T is a D x D matrix; the response kept by an orthonormal basis U is
tr(U^T G U) / tr(G).  The top eigenvectors of the mean of G keep the most response, which is the PSS construction
(arXiv 2609.33765) applied to a chosen set of states.
"""
from __future__ import annotations

import numpy as np
import torch


@torch.no_grad()
def response_grams(gen, obs, noise, delta: float = 0.05, batch: int = 2048) -> np.ndarray:
    """obs [N, ds] raw, noise [N, D] -> G [N, D, D] (float64), by central differences."""
    obs = torch.as_tensor(np.asarray(obs), dtype=torch.float32)
    w = torch.as_tensor(np.asarray(noise), dtype=torch.float32)
    N, D = w.shape
    step = delta * torch.eye(D)
    x = torch.cat([w[:, None] + step, w[:, None] - step], dim=1).reshape(2 * N * D, D)
    s = gen.normalize_obs(obs).repeat_interleave(2 * D, 0)
    f = torch.cat([gen.decode_normalized(s[i:i + batch], x[i:i + batch]).flatten(1) for i in range(0, x.shape[0], batch)])
    f = f.reshape(N, 2, D, -1).to(torch.float64)
    R = (f[:, 0] - f[:, 1]) / (2 * delta)
    return torch.einsum("nia,nja->nij", R, R).numpy()


def top_basis(C, k: int) -> np.ndarray:
    """Orthonormal [D, k] basis of the k largest eigenvalues of a symmetric matrix."""
    w, V = np.linalg.eigh(np.asarray(C, dtype=np.float64))
    return V[:, np.argsort(w)[::-1][:k]]


def kept(U, C) -> float:
    """Share of the response matrix C that the basis U keeps, between 0 and 1."""
    return float(np.trace(U.T @ C @ U) / np.trace(C))


def align(U, ref) -> np.ndarray:
    """Rotate the columns of U to be as close as possible to ``ref``.  The spanned subspace does not change."""
    a, _, b = np.linalg.svd(U.T @ ref)
    return U @ (a @ b)
