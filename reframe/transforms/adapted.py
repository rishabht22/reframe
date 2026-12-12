"""Basis-adapted pair-rotation maps (D-031): T' = Q T Q^T with the first k columns of the orthogonal matrix Q equal to a frozen basis U.

T acts in the rotated coordinates y = Q^T x, where the first k coordinates are the basis ("inside") and the rest complete it
("outside").  Pairs join an inside with an outside coordinate wherever possible, so that a rotation can carry nonlinear signal into
the basis.  Q is orthogonal, so T' preserves N(0, I) whenever T does; the objective, U and the controls are unchanged.
Two forms (exactly these two, D-031):
  adapted_parallel     4 layers; each layer rotates a block of 2*(D//4) coordinates holding k/2 inside coordinates, pairing as many
                       inside with outside coordinates as fit and the remaining outside coordinates among themselves; the context is
                       the complement.  Layers 1 and 2 use complementary blocks, layers 3 and 4 a freshly drawn (seeded) split.
  adapted_sequential   one pair per layer, 20 layers: pair l = (inside l mod k, outside k + l), all other coordinates as context;
                       every outside coordinate is paired exactly once (needs D - k <= 20 layers).
"""
from __future__ import annotations

import math
from typing import List, Optional

import numpy as np
import torch
from torch import nn

from .maps import Compose
from .pair_rotation import PairRotationLayer


def completion(U: np.ndarray, seed: int = 0) -> np.ndarray:
    """Orthogonal Q [D, D] whose first k columns are U (orthonormal [D, k]) and whose remaining columns are a seeded orthonormal
    completion (random rotation of any orthonormal basis of the complement)."""
    U = np.asarray(U, dtype=np.float64)
    D, k = U.shape
    if not np.allclose(U.T @ U, np.eye(k), atol=1e-8):
        raise ValueError("basis must have orthonormal columns")
    rng = np.random.default_rng(seed)
    G = rng.standard_normal((D, D - k))
    G = G - U @ (U.T @ G)
    C, _ = np.linalg.qr(G)
    C = C - U @ (U.T @ C)           # re-orthogonalise against U for numerical safety
    C, _ = np.linalg.qr(C)
    return np.concatenate([U, C], axis=1)


def adapted_parallel_schedule(dim: int, k: int, n_layers: int = 4, seed: int = 0) -> List[dict]:
    rng = np.random.default_rng(seed)
    na = max(2, 2 * (dim // 4))
    ins, outs = list(range(k)), list(range(k, dim))
    a = k // 2

    def split():
        i_a = rng.permutation(ins)[:a].tolist()
        o_a = rng.permutation(outs)[: na - a].tolist()
        A = i_a + o_a
        B = [c for c in range(dim) if c not in set(A)]
        return A, B

    def pair_block(R):
        Ri = [c for c in R if c < k]; Ro = [c for c in R if c >= k]
        rng.shuffle(Ri); rng.shuffle(Ro)
        m = min(len(Ri), len(Ro))
        pairs = [(Ri[p], Ro[p]) for p in range(m)]
        rest = Ri[m:] + Ro[m:]
        pairs += [(rest[2 * p], rest[2 * p + 1]) for p in range(len(rest) // 2)]
        return pairs

    sched = []
    blocks = []
    while len(blocks) < n_layers:
        A, B = split()
        blocks += [A, B]          # layers (1, 2) use complementary blocks; (3, 4) a freshly drawn split
    for l in range(n_layers):
        R = blocks[l]
        pairs = pair_block(R)
        used = {c for p in pairs for c in p}
        sched.append({"pairs": pairs, "cond": [c for c in range(dim) if c not in used]})
    return sched


def adapted_sequential_schedule(dim: int, k: int, n_layers: int = 20) -> List[dict]:
    if dim - k > n_layers:
        raise ValueError("not enough layers to pair every outside coordinate")
    sched = []
    for l in range(n_layers):
        i, o = l % k, k + (l % (dim - k))
        sched.append({"pairs": [(i, o)], "cond": [c for c in range(dim) if c not in (i, o)]})
    return sched


class BasisAdaptedMap(Compose):
    """x = Q T(Q^T z) (row convention: y = z Q).  ``form``: adapted_parallel | adapted_sequential."""

    def __init__(self, U, form: str = "adapted_parallel", seed: int = 0, hidden: int = 64, shared: bool = True,
                 zero_init: bool = True, last_scale: float = 1.0, angle_scale: float = math.pi, n_layers: Optional[int] = None):
        U = torch.as_tensor(U).detach().cpu().double().numpy()
        D, k = U.shape
        if form == "adapted_parallel":
            sched = adapted_parallel_schedule(D, k, n_layers or 4, seed)
        elif form == "adapted_sequential":
            sched = adapted_sequential_schedule(D, k, n_layers or max(20, D - k))
        else:
            raise ValueError(form)
        layers = [PairRotationLayer(D, s["pairs"], s["cond"], hidden=hidden, shared=shared, zero_init=zero_init,
                                    last_scale=last_scale, angle_scale=angle_scale, seed=seed * 1000 + l) for l, s in enumerate(sched)]
        super().__init__(layers)
        self.dim, self.k, self.form, self.schedule, self.shared, self.obs_dim = D, k, form, sched, shared, 0
        self.register_buffer("Q", torch.as_tensor(completion(U, seed + 17), dtype=torch.float64))

    def _in(self, z):
        return z @ self.Q.to(z.dtype)

    def _out(self, y):
        return y @ self.Q.t().to(y.dtype)

    def forward(self, z, obs=None, return_angles: bool = False):
        r = super().forward(self._in(z), obs, return_angles=return_angles)
        return (self._out(r[0]), r[1]) if return_angles else self._out(r)

    def inverse(self, x, obs=None, return_angles: bool = False):
        r = super().inverse(self._in(x), obs, return_angles=return_angles)
        return (self._out(r[0]), r[1]) if return_angles else self._out(r)

    def dependency_matrix(self, n_points: int = 4, seed: int = 0, tol: float = 1e-8) -> torch.Tensor:
        """Dependency pattern of the inner map T (rotated frame)."""
        g = torch.Generator().manual_seed(seed)
        pat = torch.zeros(self.dim, self.dim, dtype=torch.bool)
        inner = Compose(list(self.maps)).double()
        for _ in range(n_points):
            z = torch.randn(self.dim, generator=g, dtype=torch.float64)
            J = torch.autograd.functional.jacobian(lambda u: inner(u.unsqueeze(0))[0], z)
            pat |= J.abs() > tol
        return pat
