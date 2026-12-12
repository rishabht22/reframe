"""Composite invertible, Gaussian-preserving maps built from pair rotations,
fixed permutations and fixed orthogonal matrices.

Convention: ``forward`` is T (steering coordinates z -> native noise x),
``inverse`` is T^{-1} (native x -> steering coordinates).  Everything is a
``nn.Module`` operating on float32 [B, D] tensors (any float dtype works).
"""
from __future__ import annotations

import copy
import math
from typing import List, Optional, Sequence

import numpy as np
import torch
from torch import nn

from .pair_rotation import PairRotationLayer


# ----------------------------------------------------------------- schedule --
def parallel_schedule(dim: int, n_layers: int = 4, seed: int = 0) -> List[dict]:
    """Pairing schedule for parallel disjoint pairs with a fixed untouched block.

    A seeded permutation splits the coordinates into group A (size 2*(D//4),
    at least 2) and group B (the rest).  Layers alternate: odd layers rotate
    the pairs inside A conditioned on all of B; even layers rotate pairs inside
    B (plus one A coordinate if |B| is odd, so that every coordinate is rotated
    in some layer) conditioned on the remaining A coordinates.  Pairings inside
    a group are re-drawn from the seed in every layer.

    Dependency: after layer 1 an A output depends on its pair and all of B; after
    layer 2 every B output depends on all of A (which already depends on B) and
    thus on everything; after layer 3 every A output depends on all of B and so
    on everything.  Hence >= 3 layers give a dense dependency pattern (verified
    numerically in tests); the default of 4 leaves slack.  With 4 layers the
    final layer is a B-layer, so the last A rotation is already fully mixed.
    D = 2 has no untouched block: the single pair is rotated by an angle that
    depends on its radius only.
    """
    if dim < 2:
        raise ValueError("dim must be >= 2")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(dim).tolist()
    na = max(2, 2 * (dim // 4))
    na = min(na, dim - (dim % 2))
    A, B = perm[:na], perm[na:]
    if len(B) % 2 == 1:
        Brot = B + [A[-1]]
    else:
        Brot = list(B)
    sched = []
    for l in range(n_layers):
        grp_rot = A if (l % 2 == 0 or not B) else Brot
        rotset = set(grp_rot)
        cond = [i for i in range(dim) if i not in rotset]
        order = [grp_rot[i] for i in rng.permutation(len(grp_rot))]
        pairs = [(order[2 * p], order[2 * p + 1]) for p in range(len(order) // 2)]
        sched.append({"pairs": pairs, "cond": cond})
    return sched


def sequential_schedule(dim: int, n_layers: int, seed: int = 0) -> List[dict]:
    """One pair per layer.  Pair l uses a seeded permutation; cond block = all others.

    Pairs run through a seeded cyclic walk of the coordinates so that n_layers
    >= D-1 layers couple every coordinate (a path through all coordinates)."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(dim).tolist()
    sched = []
    for l in range(n_layers):
        i, j = order[l % dim], order[(l + 1) % dim]
        sched.append({"pairs": [(i, j)], "cond": [k for k in range(dim) if k not in (i, j)]})
    return sched


# -------------------------------------------------------------------- maps ---
class Permutation(nn.Module):
    def __init__(self, perm: Sequence[int]):
        super().__init__()
        p = torch.as_tensor(list(perm), dtype=torch.long)
        self.register_buffer("perm", p)
        self.register_buffer("inv_perm", torch.argsort(p))

    def forward(self, z, obs=None):
        return z[:, self.perm]

    def inverse(self, x, obs=None):
        return x[:, self.inv_perm]


class FixedOrthogonalMap(nn.Module):
    """x = z Q^T with Q a fixed Haar-random orthogonal matrix (seeded)."""

    def __init__(self, dim: int, seed: int = 0, Q: Optional[torch.Tensor] = None):
        super().__init__()
        if Q is None:
            rng = np.random.default_rng(seed)
            q, r = np.linalg.qr(rng.standard_normal((dim, dim)))
            q = q * np.sign(np.diag(r))
            Q = torch.as_tensor(q, dtype=torch.float64)   # kept in float64; cast to the input dtype on use
        self.register_buffer("Q", Q)

    def forward(self, z, obs=None):
        return z @ self.Q.t().to(z.dtype)

    def inverse(self, x, obs=None):
        return x @ self.Q.to(x.dtype)


class Compose(nn.Module):
    """T = T_n o ... o T_1.  ``inverse`` applies the inverses in reverse order."""

    def __init__(self, maps: Sequence[nn.Module]):
        super().__init__()
        self.maps = nn.ModuleList(maps)

    def forward(self, z, obs=None, return_angles: bool = False):
        angles = []
        for m in self.maps:
            if isinstance(m, PairRotationLayer):
                z, a = m(z, obs, return_angles=True)
                angles.append(a)
            else:
                z = m(z, obs)
        return (z, angles) if return_angles else z

    def inverse(self, x, obs=None, return_angles: bool = False):
        angles = []
        for m in reversed(self.maps):
            if isinstance(m, PairRotationLayer):
                x, a = m.inverse(x, obs, return_angles=True)
                angles.append(a)
            else:
                x = m.inverse(x, obs)
        return (x, angles) if return_angles else x


class GaussianPairMap(Compose):
    """Stack of pair-rotation layers (default: 4 alternating parallel layers).

    mode="parallel": see ``parallel_schedule``; mode="sequential": one pair per
    layer (``sequential_schedule``).  ``zero_init=True`` (default) gives T = id.
    ``obs_dim>0`` gives the optional observation-conditioned variant.
    """

    def __init__(self, dim: int, n_layers: int = 4, mode: str = "parallel", hidden: int = 64,
                 seed: int = 0, obs_dim: int = 0, shared: bool = True, zero_init: bool = True,
                 last_scale: float = 1.0, angle_scale: float = math.pi):
        sched = (parallel_schedule if mode == "parallel" else sequential_schedule)(dim, n_layers, seed)
        layers = [PairRotationLayer(dim, s["pairs"], s["cond"], obs_dim=obs_dim, hidden=hidden,
                                    shared=shared, zero_init=zero_init, last_scale=last_scale,
                                    angle_scale=angle_scale, seed=seed * 1000 + l)
                  for l, s in enumerate(sched)]
        super().__init__(layers)
        self.dim, self.obs_dim, self.schedule, self.shared = dim, obs_dim, sched, shared

    def dependency_matrix(self, n_points: int = 4, seed: int = 0, tol: float = 1e-8) -> torch.Tensor:
        """Boolean [D, D] pattern: entry (i, j) True if output i depends on input j
        (nonzero autodiff Jacobian at random points).  Only meaningful for a map
        with a non-zero last layer (use ``random_nonlinear_map``); a zero-initialized
        map is the identity and has a diagonal pattern."""
        g = torch.Generator().manual_seed(seed)
        pat = torch.zeros(self.dim, self.dim, dtype=torch.bool)
        m = copy.deepcopy(self).double()
        for _ in range(n_points):
            z = torch.randn(self.dim, generator=g, dtype=torch.float64)
            obs = torch.randn(1, self.obs_dim, generator=g, dtype=torch.float64) if self.obs_dim else None
            J = torch.autograd.functional.jacobian(lambda u: m(u.unsqueeze(0), obs)[0], z)
            pat |= J.abs() > tol
        return pat


def random_nonlinear_map(dim: int, n_layers: int = 4, seed: int = 0, last_scale: float = 0.5, **kw) -> GaussianPairMap:
    """Untrained but NON-identity nonlinear map (random last layer) for the
    'does arbitrary mixing suffice?' ablation.  Same architecture, same exactness.
    ``last_scale`` sets the steepness of the angle network (rms angle ~1.5 rad at 0.5, 2.1 at 1.0).
    Float32 inversion error grows with this steepness: <1e-5 (max over 2e5 draws) at 0.5, ~7e-5 at 1.0."""
    return GaussianPairMap(dim, n_layers=n_layers, seed=seed, zero_init=False, last_scale=last_scale, **kw)
