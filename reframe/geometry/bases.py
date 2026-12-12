"""Linear steering bases for the source phase (PDF p.8, p.16 A.1 steps 3 and 5; D-004, D-017c).

  * ``reward_linear_basis``  U_R: top-k eigenvectors of the symmetrised cross-product matrix
                             M = sum w 0.5 (gA gB^T + gB gA^T) / (v + eps)   (reports indefiniteness)
  * ``eig_bootstrap_episodes`` eigenvalue uncertainty with whole EPISODES as resampling units
  * ``pss_response_basis``   PSS-style response Gram C = (1/N) sum_j R_j R_j^T on the same source states
                             (docs/literature/BASELINE_SPECS.md section 1), counted in decoder calls
  * ``random_k_basis``       seeded Haar-random orthonormal k-frame
  * ``agop_basis``           average gradient outer product of a fitted advantage model (D-017 c)
  * ``basis_energy``         cross-fitted per-(state, objective) energy of a basis U on given data
Only numpy/torch arrays are consumed: nothing here knows about reward IDs or splits.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from .energy import EigResult, linear_matrix, top_k_eigh

F64 = torch.float64


def _t(a):
    return torch.as_tensor(np.asarray(a), dtype=F64)


# ----------------------------------------------------------------------------- reward-linear
def reward_linear_basis(gA, gB, v, eps: float, k: int, weights=None) -> EigResult:
    """gA, gB [S, Q, D] cross-fit gradient estimates; v [S, Q] independent normaliser; fixed eps."""
    M = linear_matrix(_t(gA), _t(gB), _t(v), eps, None if weights is None else _t(weights))
    return top_k_eigh(M, k)


def linear_matrix_allpairs(x, b, v, eps: float, weights=None):
    """U_R estimator from ALL pairs of draws (D-033), eq. 8 weights 1/(v + eps) per state and objective, diagonal-corrected:

        M = (1/(S Q)) sum_{s,q} w_sq / (n (n-1)) * [ m_sq m_sq^T - sum_i x_i x_i^T b_isq^2 ],   m_sq = sum_i x_i b_isq,   w_sq = 1/(v_sq + eps),

    which has the same expectation as the cross-fitted A/B matrix (E g g^T / (v + eps)) without split noise.  x [S, n, D], b [S, n, Q],
    v [S, Q] (independent normaliser).  Returns the symmetric [D, D] float64 tensor.  ``reward_linear_basis`` (A/B) stays available
    to reproduce earlier runs."""
    x = np.asarray(x, dtype=np.float64); b = np.asarray(b, dtype=np.float64); v = np.asarray(v, dtype=np.float64)
    S, n, D = x.shape
    Q = b.shape[-1]
    w = 1.0 / (v + eps) if weights is None else np.asarray(weights, dtype=np.float64) / (v + eps)
    m = np.einsum("snd,snq->sqd", x, b)
    A = np.einsum("sqd,sqe,sq->de", m, m, w)
    h = np.einsum("snq,sq->sn", b ** 2, w)
    X = x.reshape(S * n, D)
    A = A - (X * h.reshape(-1, 1)).T @ X
    return torch.as_tensor(A / (n * (n - 1) * S * Q), dtype=F64)


def reward_linear_basis_allpairs(x, b, v, eps: float, k: int, weights=None) -> EigResult:
    return top_k_eigh(linear_matrix_allpairs(x, b, v, eps, weights), k)


def eig_bootstrap_episodes(gA, gB, v, eps: float, episodes, n_boot: int = 500, seed: int = 0, weights=None) -> dict:
    """Resample whole episodes (the independent units) and re-estimate the sorted eigenvalues of M."""
    episodes = np.asarray(episodes)
    ue = np.unique(episodes)
    groups = [np.flatnonzero(episodes == e) for e in ue]
    rng = np.random.default_rng(seed)
    gA, gB, v = _t(gA), _t(gB), _t(v)
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(ue), len(ue))
        idx = torch.as_tensor(np.concatenate([groups[i] for i in pick]))
        M = linear_matrix(gA[idx], gB[idx], v[idx], eps, None if weights is None else _t(weights)[idx])
        vals.append(torch.linalg.eigvalsh(M).flip(0))
    vals = torch.stack(vals).numpy()
    return dict(mean=vals.mean(0), std=vals.std(0), lo=np.quantile(vals, 0.025, 0), hi=np.quantile(vals, 0.975, 0),
                frac_min_negative=float((vals[:, -1] < 0).mean()), n_units=len(ue), vals=vals)


# ----------------------------------------------------------------------------- random
def random_k_basis(D: int, k: int, seed: int) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.standard_normal((D, D)))
    q = q * np.sign(np.diag(r))
    return torch.as_tensor(q[:, :k], dtype=F64)


# ----------------------------------------------------------------------------- PSS-style
@dataclass
class PSSResult:
    U: torch.Tensor
    eigvals: torch.Tensor
    gram: torch.Tensor
    decoder_calls: int          # number of single-sample decoder evaluations, N (D + 1)
    he_used: int


def pss_response_basis(gen, obs, k: int, he: int | None = None, delta: float = 0.05, seed: int = 0,
                       central: bool = False, batch: int = 4096) -> PSSResult:
    """C = (1/N) sum_j R_j R_j^T, R_j[i, :] = (f(s_j, w_j + delta e_i) - f(s_j, w_j)) / delta, f = normalised, decoder-
    clipped chunk BEFORE unnormalisation (decode_normalized).  ``he`` restricts f to the first he chunk steps (the
    executed prefix); he = None or H uses the full horizon.  With he = H (all released checkpoints, D-006) the
    prefix and horizon variants coincide.  ``central`` uses central differences (2 D N calls)."""
    sp = gen.spec
    D, H, da = sp.noise_dim, sp.horizon, sp.action_dim
    he = H if he is None else he
    g = torch.Generator().manual_seed(seed)
    obs = torch.as_tensor(np.asarray(obs), dtype=torch.float32)
    N = obs.shape[0]
    dev = gen.obs_min.device
    w = torch.randn(N, D, generator=g)
    eye = torch.eye(D)
    calls = 0

    def f(s_raw, x):
        nonlocal calls
        out = []
        for lo in range(0, x.shape[0], batch):
            sn = gen.normalize_obs(s_raw[lo:lo + batch].to(dev))
            out.append(gen.decode_normalized(sn, x[lo:lo + batch].to(dev)).cpu())
        calls += x.shape[0]
        return torch.cat(out)[:, :he].reshape(x.shape[0], -1)

    s_rep = obs.repeat_interleave(D, 0)
    if central:
        xp = (w[:, None] + delta * eye).reshape(N * D, D)
        xm = (w[:, None] - delta * eye).reshape(N * D, D)
        R = ((f(s_rep, xp) - f(s_rep, xm)) / (2 * delta)).reshape(N, D, -1)
    else:
        f0 = f(obs, w)
        x1 = (w[:, None] + delta * eye).reshape(N * D, D)
        R = ((f(s_rep, x1).reshape(N, D, -1) - f0[:, None]) / delta)
    R = R.to(F64)
    C = torch.einsum("nip,njp->ij", R, R) / N
    wv, V = torch.linalg.eigh(C)
    o = torch.argsort(wv, descending=True)
    return PSSResult(V[:, o][:, :k], wv[o], C, calls, he)


# ----------------------------------------------------------------------------- AGOP
class _AdvNet(torch.nn.Module):
    def __init__(self, ds, D, Q, h=128):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(ds + D, h), torch.nn.Tanh(), torch.nn.Linear(h, h), torch.nn.Tanh(),
                                       torch.nn.Linear(h, Q))

    def forward(self, s, x):
        return self.net(torch.cat([s, x], -1))


def agop_basis(obs, x, b, v, eps: float, k: int, seed: int = 0, epochs: int = 300, wd: float = 1e-2, h: int = 128,
               holdout_frac: float = 0.2, device="cpu", clusters=None) -> dict:
    """Fit b_hat(s, x) on the given source states (obs [S, ds]; x [S, n, D]; b [S, n, Q]; v [S, Q]) and return the top-k
    eigenvectors of  M = mean_{s,i,q} grad_x b_hat_q grad_x b_hat_q^T / (v_sq + eps).
    Early stopping uses a held-out 20% of the EPISODES (``clusters``); the AGOP is then averaged over all given states' draws."""
    S, n, D = x.shape
    Q = b.shape[-1]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    cl = np.arange(S) if clusters is None else np.asarray(clusters)
    ue = np.unique(cl)                                     # hold out WHOLE episodes (states of one episode are correlated)
    hold_eps = rng.choice(ue, max(1, int(round(holdout_frac * len(ue)))), replace=False)
    hold = np.isin(cl, hold_eps)
    mu, sd = obs.mean(0), obs.std(0) + 1e-6
    sT = torch.as_tensor((obs - mu) / sd, dtype=torch.float32, device=device)[:, None].expand(S, n, -1)
    xT = torch.as_tensor(x, dtype=torch.float32, device=device)
    scale = torch.as_tensor(np.sqrt(np.asarray(v) + eps), dtype=torch.float32, device=device)[:, None]   # [S,1,Q]
    bT = torch.as_tensor(b, dtype=torch.float32, device=device) / scale
    net = _AdvNet(sT.shape[-1], D, Q, h).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=wd)
    m = torch.as_tensor(hold, device=device)
    best, best_sd, bad = 1e30, None, 0
    for _ in range(epochs):
        opt.zero_grad()
        loss = ((net(sT[~m], xT[~m]) - bT[~m]) ** 2).mean()
        loss.backward(); opt.step()
        with torch.no_grad():
            hv = float(((net(sT[m], xT[m]) - bT[m]) ** 2).mean())
        if hv < best - 1e-5:
            best, bad, best_sd = hv, 0, {a: t.clone() for a, t in net.state_dict().items()}
        else:
            bad += 1
            if bad > 40:
                break
    net.load_state_dict(best_sd)
    with torch.no_grad():
        base_hold = float((bT[m] ** 2).mean())
    xg = xT.clone().requires_grad_(True)
    out = net(sT, xg) / 1.0
    M = torch.zeros(D, D, dtype=F64)
    w = (1.0 / torch.as_tensor(np.asarray(v) + eps, dtype=torch.float32, device=device))[:, None]   # [S,1,Q]
    for q in range(Q):
        gq, = torch.autograd.grad((out[..., q] * scale[..., q]).sum(), xg, retain_graph=True)   # grad of b_hat_q (unscaled)
        gq = gq.reshape(-1, D).to(F64).cpu()
        wq = w[..., q].expand(S, n).reshape(-1).to(F64).cpu()
        M += torch.einsum("n,ni,nj->ij", wq, gq, gq) / gq.shape[0]
    M = M / Q
    res = top_k_eigh(M, k)
    return dict(eig=res, matrix=M, holdout_mse=best, holdout_mse_zero_model=base_hold, epochs_run=_ + 1)


# ----------------------------------------------------------------------------- evaluation
def basis_energy(x, b, v, eps: float, U, idx_a, idx_b):
    """Cross-fitted e_hat = (U^T gA)^T (U^T gB) and rho_hat = e_hat / (v + eps) per (state, objective).

    x [S, n, D], b [S, n, Q] (estimation draws only), v [S, Q], U [D, k] or None (= I); idx_a/b [S, h]."""
    def g(idx):
        xs = np.take_along_axis(x, idx[..., None], 1)
        bs = np.take_along_axis(b, idx[..., None], 1)
        return np.einsum("snd,snq->sqd", xs, bs) / idx.shape[1]
    gA, gB = g(idx_a), g(idx_b)
    if U is not None:
        Un = np.asarray(U.cpu() if torch.is_tensor(U) else U, dtype=np.float64)
        gA, gB = gA @ Un, gB @ Un
    e = (gA * gB).sum(-1)
    return e, e / (np.asarray(v) + eps)


def cluster_boot(values: np.ndarray, clusters, fn=np.mean, n_boot: int = 2000, seed: int = 0):
    """Percentile 95% interval of fn(values) resampling whole clusters (episodes).  values [S, ...] -> (est, lo, hi)."""
    clusters = np.asarray(clusters)
    ue = np.unique(clusters)
    groups = [np.flatnonzero(clusters == e) for e in ue]
    rng = np.random.default_rng(seed)
    est = fn(values)
    bs = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(ue), len(ue))
        bs.append(fn(values[np.concatenate([groups[i] for i in pick])]))
    bs = np.asarray(bs)
    return est, np.quantile(bs, 0.025, 0), np.quantile(bs, 0.975, 0)


# ----------------------------------------------------------------------------- all-pairs estimator (D-023 item 2)
def allpairs_energy(z, b, U=None, mask=None):
    """All-pairs (U-statistic) version of the cross-product of eq. 7:

        e = 1 / (n (n - 1)) sum_{i != j} (U^T z_i b_i)^T (U^T z_j b_j)  =  ( |sum_i h_i|^2 - sum_i |h_i|^2 ) / (n (n - 1)),

    h_i = U^T z_i b_i.  Same expectation as the A/B estimator ||U^T g||^2 (it is the average of the A/B estimate over all
    splits), lower variance; never clipped, can be negative.  z [S, n, D] (= T^-1 x), b [S, n, Q], U [D, k] or None;
    returns [S, Q].  ``mask`` [S, n] (bool) keeps a subset of the draws per state.  Differentiable in z when given tensors."""
    z = torch.as_tensor(z) if not torch.is_tensor(z) else z
    b = torch.as_tensor(b, dtype=z.dtype) if not torch.is_tensor(b) else b.to(z.dtype)
    if U is not None:
        z = z @ (torch.as_tensor(U, dtype=z.dtype) if not torch.is_tensor(U) else U.to(z.dtype))
    h = torch.einsum("snk,snq->snqk", z, b)
    if mask is None:
        n = z.shape[1]
    else:       # D-029 sensitivity: dropped draws are removed and each state uses its own number of draws n_s
        m = torch.as_tensor(mask, dtype=h.dtype, device=h.device)
        h = h * m[:, :, None, None]
        n = m.sum(1)[:, None]
    s = h.sum(1)
    return ((s ** 2).sum(-1) - (h ** 2).sum((1, -1))) / (n * (n - 1))
