"""Exact Gaussian-preserving pair-rotation layers (PDF Sec. 6, eq. 6).

A layer splits the coordinates into
  * ``pairs``  [P, 2]  : disjoint index pairs that are rotated in place,
  * ``cond``   [C]     : a FIXED untouched block, never modified by this layer,
and rotates pair p by an angle

    alpha_p = angle_scale * tanh( MLP_p( [cond block, obs, ||v_p||^2] ) ).

The angle network sees only (i) the untouched block, (ii) optional observation
features, and (iii) the pair's own squared radius.  It never sees the pair's
angle, nor any coordinate that is modified in the same layer (not even the other
pairs' coordinates).  Because the squared radius of a rotated pair is unchanged
by the rotation, the inverse recomputes the *same* angle from the output and
rotates by -alpha.

Exactness: conditional on (cond block, obs, radii of the pairs) the angles of the
pairs of an isotropic Gaussian are i.i.d. uniform on the circle, and adding a
deterministic angle (function of the conditioning variables) preserves that
conditional law.  See docs/theory/DERIVATIONS.md.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import torch
from torch import nn


class _BatchedAngleMLP(nn.Module):
    """P independent two-hidden-layer MLPs evaluated in parallel (einsum).

    If ``shared`` the same weights are used for every pair and a fixed one-hot
    pair identifier is appended to the input (the identifier is not a data
    coordinate, so it does not break the conditioning rules).
    """

    def __init__(self, n_pairs: int, in_dim: int, hidden: int, shared: bool,
                 zero_init_last: bool, last_scale: float, generator: torch.Generator):
        super().__init__()
        self.n_pairs, self.shared = n_pairs, shared
        n_w = 1 if shared else n_pairs
        eff_in = in_dim + (n_pairs if shared else 0)
        self.in_dim = in_dim

        def init(shape, fan_in):
            bound = 1.0 / math.sqrt(fan_in)
            return (torch.rand(shape, generator=generator) * 2 - 1) * bound

        self.W1 = nn.Parameter(init((n_w, eff_in, hidden), eff_in))
        self.b1 = nn.Parameter(init((n_w, 1, hidden), eff_in))
        self.W2 = nn.Parameter(init((n_w, hidden, hidden), hidden))
        self.b2 = nn.Parameter(init((n_w, 1, hidden), hidden))
        if zero_init_last:
            self.W3 = nn.Parameter(torch.zeros(n_w, hidden, 1))
            self.b3 = nn.Parameter(torch.zeros(n_w, 1, 1))
        else:
            self.W3 = nn.Parameter(init((n_w, hidden, 1), hidden) * last_scale * math.sqrt(hidden))
            self.b3 = nn.Parameter(init((n_w, 1, 1), hidden) * last_scale)
        if shared:
            self.register_buffer("pair_id", torch.eye(n_pairs))

    def forward(self, ctx: torch.Tensor, r2: torch.Tensor) -> torch.Tensor:
        """ctx [B, in_dim-1], r2 [B, P] -> pre-activation [B, P]."""
        B, P = r2.shape
        # input for pair p: [ctx, r2_p]  -> [P, B, in_dim]
        x = torch.cat([ctx.unsqueeze(0).expand(P, B, ctx.shape[-1]), r2.t().unsqueeze(-1)], dim=-1)
        if self.shared:
            ident = self.pair_id.unsqueeze(1).expand(P, B, P)
            x = torch.cat([x, ident], dim=-1)
        h = torch.tanh(torch.baddbmm(self.b1, x, self.W1.expand(P, -1, -1) if self.shared else self.W1))
        h = torch.tanh(torch.baddbmm(self.b2, h, self.W2.expand(P, -1, -1) if self.shared else self.W2))
        o = torch.baddbmm(self.b3, h, self.W3.expand(P, -1, -1) if self.shared else self.W3)
        return o.squeeze(-1).t()  # [B, P]


class PairRotationLayer(nn.Module):
    """One layer T_l: rotate disjoint pairs, conditioned on a fixed untouched block.

    Args:
        dim: ambient dimension D.
        pairs: sequence of (i, j) index pairs (disjoint).  One pair = the
            "one pair per layer" variant; several = parallel disjoint pairs.
        cond: indices of the untouched conditioning block (disjoint from pairs).
            Defaults to *all* coordinates not in any pair is NOT assumed; pass it
            explicitly (use ``cond=None`` for an empty block).
        obs_dim: size of an optional observation vector ``obs`` (untouched).
        hidden: MLP width (two hidden layers).
        shared: share one MLP across the pairs of this layer.
        zero_init: zero the last layer so the layer starts as the identity.
        last_scale: scale of the random last layer when ``zero_init=False``.
        angle_scale: bound of the angle, pi by default (alpha = pi*tanh(.)).
    """

    def __init__(self, dim: int, pairs: Sequence[Sequence[int]], cond: Optional[Sequence[int]] = None,
                 obs_dim: int = 0, hidden: int = 64, shared: bool = False, zero_init: bool = True,
                 last_scale: float = 1.0, angle_scale: float = math.pi, seed: int = 0):
        super().__init__()
        pairs_t = torch.as_tensor(list(pairs), dtype=torch.long).reshape(-1, 2)
        cond_t = torch.as_tensor(list(cond) if cond is not None else [], dtype=torch.long)
        used = pairs_t.flatten().tolist()
        if len(set(used)) != len(used):
            raise ValueError("pairs must be disjoint")
        if set(used) & set(cond_t.tolist()):
            raise ValueError("conditioning block must be disjoint from rotated coordinates")
        if used and (min(used) < 0 or max(used) >= dim):
            raise ValueError("index out of range")
        self.dim, self.obs_dim, self.angle_scale = dim, obs_dim, angle_scale
        self.register_buffer("pairs", pairs_t)
        self.register_buffer("cond", cond_t)
        g = torch.Generator().manual_seed(seed)
        self.mlp = _BatchedAngleMLP(len(pairs_t), len(cond_t) + obs_dim + 1, hidden, shared,
                                    zero_init, last_scale, g)

    @property
    def n_pairs(self) -> int:
        return self.pairs.shape[0]

    def _context(self, z: torch.Tensor, obs: Optional[torch.Tensor]) -> torch.Tensor:
        parts = [z[:, self.cond]]
        if self.obs_dim:
            if obs is None:
                raise ValueError("this layer is observation-conditioned: obs required")
            parts.append(obs.to(z.dtype))
        return torch.cat(parts, dim=-1)

    def angles(self, z: torch.Tensor, obs: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Angle of every pair, [B, P].  Depends on z only through the untouched
        block and each pair's own squared radius (identical on input and output)."""
        v = z[:, self.pairs]                       # [B, P, 2]
        r2 = (v * v).sum(-1)                       # [B, P]
        return self.angle_scale * torch.tanh(self.mlp(self._context(z, obs), r2))

    def _rotate(self, z: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
        v = z[:, self.pairs]
        c, s = torch.cos(alpha), torch.sin(alpha)
        a, b = v[..., 0], v[..., 1]
        out = z.clone()
        out[:, self.pairs[:, 0]] = c * a - s * b
        out[:, self.pairs[:, 1]] = s * a + c * b
        return out

    def forward(self, z: torch.Tensor, obs: Optional[torch.Tensor] = None, return_angles: bool = False):
        alpha = self.angles(z, obs)
        out = self._rotate(z, alpha)
        return (out, alpha) if return_angles else out

    def inverse(self, x: torch.Tensor, obs: Optional[torch.Tensor] = None, return_angles: bool = False):
        alpha = self.angles(x, obs)                # same cond block, same radii as the input
        out = self._rotate(x, -alpha)
        return (out, alpha) if return_angles else out
