"""First-order accessible-energy geometry (PDF Sec. 4, 7, App. A.1).

Shapes follow PDF p.12: native noise ``x`` [G, N, D] (G state groups, N i.i.d.
draws each), advantages/rewards ``b`` [G, N, Q] (Q objectives), steering basis
``U`` [D, k] with orthonormal columns.

Definitions (population, per group g and objective q)
    g_T      = E_x[ T^{-1}(x) b(x) ]                       (eq. 4)
    energy   = || U^T g_T ||^2
    rho      = energy / (E b^2 + eps)                      (0 <= rho <= 1 in population)
    gain(d)  = sqrt(2 d) || U^T g_T ||                      (eq. 5)
Cross-fitted unbiased estimate of the energy (eq. 7), never clipped:
    e_hat    = (U^T gA)^T (U^T gB)   with gA, gB from disjoint samples A, B.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch


# ------------------------------------------------------------------ basics ---
def inverse_noise(T, x: torch.Tensor, obs: Optional[torch.Tensor] = None) -> torch.Tensor:
    """z_i = T^{-1}(x_i) for x [G, N, D]; obs [G, d_o] (per group) is repeated over N."""
    G, N, D = x.shape
    o = None if obs is None else obs.repeat_interleave(N, dim=0)
    return T.inverse(x.reshape(G * N, D), o).reshape(G, N, D)


def split_ab(N: int, shuffle: bool = False, generator: Optional[torch.Generator] = None,
             device=None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Disjoint sample index sets A, B of sizes N//2 (any odd leftover sample is dropped)."""
    idx = torch.randperm(N, generator=generator, device=device) if shuffle else torch.arange(N, device=device)
    h = N // 2
    return idx[:h], idx[h:2 * h]


def gradient_estimate(z: torch.Tensor, b: torch.Tensor, idx: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Unbiased estimate of g_T from z = T^{-1}(x) [G,N,D] and b [G,N,Q]; returns [G,Q,D]."""
    if idx is not None:
        z, b = z[:, idx], b[:, idx]
    return torch.einsum("gnd,gnq->gqd", z, b) / z.shape[1]


def crossfit_gradients(z, b, idx_a, idx_b):
    return gradient_estimate(z, b, idx_a), gradient_estimate(z, b, idx_b)


def project(g: torch.Tensor, U: Optional[torch.Tensor]) -> torch.Tensor:
    """U^T g along the last axis (g [..., D] -> [..., k]); U=None means U = I."""
    return g if U is None else g @ U


def cross_energy(gA: torch.Tensor, gB: torch.Tensor, U: Optional[torch.Tensor] = None) -> torch.Tensor:
    """(U^T gA)^T (U^T gB) per (group, objective): [G, Q].  NEVER clipped; may be negative."""
    return (project(gA, U) * project(gB, U)).sum(-1)


def second_moment(b: torch.Tensor, idx: Optional[torch.Tensor] = None) -> torch.Tensor:
    """v_q = E b_q^2 (native second moment; E b = 0 so this is the variance) [G, Q]."""
    if idx is not None:
        b = b[:, idx]
    return (b * b).mean(1)


def rho(energy: torch.Tensor, v: torch.Tensor, eps: float) -> torch.Tensor:
    """rho = energy / (v + eps) with a FIXED eps (pass the same eps everywhere)."""
    return energy / (v + eps)


def local_kl_gain(U: Optional[torch.Tensor], g: torch.Tensor, delta: float) -> torch.Tensor:
    """Best first-order gain under latent KL <= delta given a TRUE/plug-in gradient g [..., D]."""
    return math.sqrt(2.0 * delta) * project(g, U).norm(dim=-1)


def local_kl_gain_from_energy(energy: torch.Tensor, delta: float) -> torch.Tensor:
    """sqrt(2 delta * max(e, 0)).  The clamp is only for the square root in this
    plug-in; the energy itself is reported unclipped (a negative value means the
    estimate is not distinguishable from zero)."""
    return math.sqrt(2.0 * delta) * energy.clamp_min(0).sqrt()


def snr(z: torch.Tensor, b: torch.Tensor, U: Optional[torch.Tensor] = None,
        idx_a: Optional[torch.Tensor] = None, idx_b: Optional[torch.Tensor] = None) -> dict:
    """Per-group SNR of the projected gradient estimate from N samples.

    signal = unbiased cross-fitted ||U^T g||^2; noise = tr Cov(U^T z b) / N (the
    mean-square error of the full-sample mean, per objective), estimated with
    ddof=1.  Returns tensors [G, Q]: ``signal``, ``noise``, ``snr`` = signal/noise
    (negative possible), and ``snr_full`` = ||sample mean||^2/noise (biased up)."""
    G, N, _ = z.shape
    if idx_a is None:
        idx_a, idx_b = split_ab(N, device=z.device)
    gA, gB = crossfit_gradients(z, b, idx_a, idx_b)
    signal = cross_energy(gA, gB, U)
    h = torch.einsum("gnd,gnq->gnqd", z, b)
    h = project(h, U)                                  # [G, N, Q, k]
    mean = h.mean(1)
    tr_cov = ((h - mean.unsqueeze(1)) ** 2).sum((1, -1)) / (N - 1)   # [G, Q]
    noise = tr_cov / N
    return {"signal": signal, "noise": noise, "snr": signal / noise,
            "snr_full": (mean ** 2).sum(-1) / noise, "trace_cov": tr_cov}


# ------------------------------------------------------- linear comparator ---
def linear_matrix(gA: torch.Tensor, gB: torch.Tensor, v: torch.Tensor, eps: float,
                  weights: Optional[torch.Tensor] = None) -> torch.Tensor:
    """M_hat = sum_{g,q} w_gq * 0.5 (gA gB^T + gB gA^T) / (v_gq + eps)  [D, D].
    gA, gB [G, Q, D]; v [G, Q]; weights [G, Q] (default uniform, normalised to sum 1).
    Symmetrised cross-products are an unbiased estimate of E g g^T / (v + eps) (for
    fixed v) but the *matrix* may be indefinite."""
    if weights is None:
        weights = torch.full_like(v, 1.0 / v.numel())
    else:
        weights = weights / weights.sum()
    s = weights / (v + eps)
    C = torch.einsum("gq,gqi,gqj->ij", s, gA, gB)
    return 0.5 * (C + C.t())


@dataclass
class EigResult:
    U: torch.Tensor            # [D, k] top-k eigenvectors (orthonormal)
    eigvals: torch.Tensor      # all eigenvalues, descending
    k: int
    n_negative: int            # number of negative eigenvalues of the estimate
    indefinite: bool
    top_k_sum: float           # tr(U^T M U)
    min_eig: float


def top_k_eigh(M: torch.Tensor, k: int) -> EigResult:
    """Top-k eigenvectors of the symmetric estimate M.  Reports (does not repair) indefiniteness."""
    M = 0.5 * (M + M.t())
    w, V = torch.linalg.eigh(M.double())
    order = torch.argsort(w, descending=True)
    w, V = w[order], V[:, order]
    U = V[:, :k].to(M.dtype)
    return EigResult(U=U, eigvals=w.to(M.dtype), k=k, n_negative=int((w < 0).sum()),
                     indefinite=bool((w < 0).any()), top_k_sum=float(w[:k].sum()), min_eig=float(w[-1]))


def eig_bootstrap(gA, gB, v, eps, k, n_boot: int = 200, weights=None,
                  generator: Optional[torch.Generator] = None) -> dict:
    """Group-bootstrap (resample the G groups) uncertainty of the sorted eigenvalues of M_hat."""
    G = gA.shape[0]
    vals = []
    for _ in range(n_boot):
        idx = torch.randint(0, G, (G,), generator=generator)
        w = None if weights is None else weights[idx]
        M = linear_matrix(gA[idx], gB[idx], v[idx], eps, w)
        vals.append(torch.linalg.eigvalsh(M.double()).flip(0))
    vals = torch.stack(vals)
    return {"mean": vals.mean(0), "std": vals.std(0), "frac_negative_min": float((vals[:, -1] < 0).float().mean())}


# ------------------------------------------------------------- map training ---
def angle_penalty(angles, angle_scale: float = math.pi) -> torch.Tensor:
    """Mean squared normalised angle over layers (alpha / pi)^2."""
    if isinstance(angles, torch.Tensor):
        angles = [angles]
    if not angles:
        return torch.zeros(())
    return torch.stack([((a / angle_scale) ** 2).mean() for a in angles]).mean()


def fd_inverse_jacobian_penalty(T, x2d: torch.Tensor, obs2d=None, fd_eps: float = 1e-2,
                                generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """Finite-difference penalty on local stretching of T^{-1}:
    mean_i ( ||T^{-1}(x_i + eps u_i) - T^{-1}(x_i)|| / eps - 1 )^2, u_i random unit vectors.
    (For an orthogonal map this is exactly zero.)"""
    u = torch.randn(x2d.shape, generator=generator, dtype=x2d.dtype, device=x2d.device)
    u = u / u.norm(dim=-1, keepdim=True)
    d = T.inverse(x2d + fd_eps * u, obs2d) - T.inverse(x2d, obs2d)
    return ((d.norm(dim=-1) / fd_eps - 1.0) ** 2).mean()


def map_loss(T, x: torch.Tensor, b: torch.Tensor, U: Optional[torch.Tensor] = None,
             v_hat: Optional[torch.Tensor] = None, eps: float = 1e-3, lam: float = 1e-3,
             obs: Optional[torch.Tensor] = None, fd_weight: float = 0.0, fd_eps: float = 1e-2,
             idx_a=None, idx_b=None, generator: Optional[torch.Generator] = None):
    """Eq. 8:  L = - mean_{g,q} e_hat/(v_hat + eps) + lam * R(phi),
    R = angle regulariser (+ fd_weight * FD inverse-Jacobian penalty).

    x [G,N,D] native noise, b [G,N,Q] advantages.  The A/B halves come from
    ``idx_a``/``idx_b`` (default: first/second half of N).  ``v_hat`` [G,Q] should be
    an independent/fixed variance estimate; if None the (detached) in-batch second
    moment is used, which is slightly dependent on the same sample (reported in stats).
    Returns (loss, stats dict of detached scalars)."""
    G, N, D = x.shape
    o = None if obs is None else obs.repeat_interleave(N, dim=0)
    z2d, angles = T.inverse(x.reshape(G * N, D), o, return_angles=True)
    z = z2d.reshape(G, N, D)
    if idx_a is None:
        idx_a, idx_b = split_ab(N, device=x.device)
    gA, gB = crossfit_gradients(z, b, idx_a, idx_b)
    e = cross_energy(gA, gB, U)
    v = second_moment(b).detach() if v_hat is None else v_hat
    r = rho(e, v, eps)
    reg = angle_penalty(angles)
    fd = torch.zeros((), dtype=x.dtype)
    if fd_weight > 0:
        fd = fd_inverse_jacobian_penalty(T, x.reshape(G * N, D), o, fd_eps, generator)
    loss = -r.mean() + lam * (reg + fd_weight * fd)
    return loss, {"rho_hat": float(r.mean()), "energy": float(e.mean()), "angle_reg": float(reg),
                  "fd_pen": float(fd), "loss": float(loss)}
