"""Closed-form reference maps used for verification (Experiment A)."""
from __future__ import annotations

import torch
from torch import nn


class TwistMap(nn.Module):
    """PDF Sec. 5 counterexample, D = 2:  T_kappa(r, a) = (r, a + kappa r^2 / 2).

    Counter-clockwise rotation by the (unbounded) radius-dependent angle
    kappa * r^2 / 2.  Gaussian-preserving, exactly invertible, and the angle depends
    only on the radius, which the rotation leaves unchanged.  With reward
    b(x) = x_1 the exact gradient g_T = E[T^{-1}(x) b(x)] is, as a complex number
    g_1 + i g_2,  (1 + i kappa)^(-2)  (note the sign: the PDF writes (1 - i kappa)^(-2),
    the complex conjugate; |g| = 1/(1+kappa^2) either way).
    """

    def __init__(self, kappa: float):
        super().__init__()
        self.kappa = float(kappa)

    def _rot(self, z, sign):
        r2 = (z * z).sum(-1, keepdim=True)
        a = sign * self.kappa * r2 / 2
        c, s = torch.cos(a), torch.sin(a)
        return torch.cat([c * z[..., :1] - s * z[..., 1:], s * z[..., :1] + c * z[..., 1:]], -1)

    def forward(self, z, obs=None):
        return self._rot(z, +1.0)

    def inverse(self, x, obs=None):
        return self._rot(x, -1.0)

    @staticmethod
    def exact_gradient(kappa: float):
        """Exact g_T for b(x) = x_1 as a (g1, g2) tuple."""
        c = 1.0 / (1.0 + 1j * kappa) ** 2
        return c.real, c.imag
