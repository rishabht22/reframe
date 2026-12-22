"""How strongly each direction of the policy's starting noise changes its action chunk, state by state.

For state s and noise w, R[i] = (f(s, w + d e_i) - f(s, w - d e_i)) / (2 d) is the change of the normalised action chunk
per unit of noise along coordinate i.  G(s) = R R^T is a D x D matrix; the response kept by an orthonormal basis U is
tr(U^T G U) / tr(G).  The top eigenvectors of the mean of G keep the most response, which is the PSS construction
(arXiv 2609.33765) applied to a chosen set of states.
"""
from __future__ import annotations

import numpy as np
import torch


GRIPPER = 6          # last of the 7 action entries; the simulator uses only its sign


@torch.no_grad()
def responses(gen, obs, noise, delta: float = 0.05, forward: bool = False, batch: int = 2048) -> np.ndarray:
    """obs [N, ds] raw, noise [N, D] -> R [N, D, H * da] (float64) for the normalised action chunk.

    Central differences by default; ``forward`` uses f(w + d e_i) - f(w), the recipe of the PSS paper."""
    obs = torch.as_tensor(np.asarray(obs), dtype=torch.float32)
    w = torch.as_tensor(np.asarray(noise), dtype=torch.float32)
    N, D = w.shape
    step = delta * torch.eye(D)
    x = torch.cat([w[:, None] + step, w[:, None] if forward else w[:, None] - step], dim=1)
    m = x.shape[1]
    x, s = x.reshape(N * m, D), gen.normalize_obs(obs).repeat_interleave(m, 0)
    f = torch.cat([gen.decode_normalized(s[i:i + batch], x[i:i + batch]).flatten(1) for i in range(0, len(x), batch)])
    f = f.reshape(N, m, -1).to(torch.float64)
    return ((f[:, :D] - f[:, D:]) / (delta if forward else 2 * delta)).numpy()


def response_grams(gen, obs, noise, delta: float = 0.05, batch: int = 2048) -> np.ndarray:
    """[N, D, D]: G = R R^T for every state."""
    R = responses(gen, obs, noise, delta, batch=batch)
    return np.einsum("nia,nja->nij", R, R)


def ranking_matrix(R, kind: str, action_dim: int = 7) -> np.ndarray:
    """The matrix whose top eigenvectors define an interface, from responses R [N, D, H * action_dim].

    raw       mean of G over states (the PSS rule): states and channels with large responses dominate
    balanced  every state counts equally: G is divided by its trace before averaging
    arm       as ``balanced``, but only the six arm-motion entries of the chunk are counted
    gripper   as ``balanced``, but only the gripper entries are counted
    """
    grip = np.arange(R.shape[2]) % action_dim == GRIPPER
    R = R[:, :, {"arm": ~grip, "gripper": grip}.get(kind, slice(None))]
    G = np.einsum("nia,nja->nij", R, R)
    if kind == "raw":
        return G.mean(0)
    if kind not in ("balanced", "arm", "gripper"):
        raise ValueError(kind)
    tr = np.einsum("nii->n", G)
    ok = tr > 1e-12
    return (G[ok] / tr[ok, None, None]).mean(0)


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
