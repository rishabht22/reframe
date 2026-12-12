"""Source map fitting (PDF eq. 8, p.16 A.1 step 4, p.17) with D-004 / D-017(a) / D-019 controls.

``fit_map`` minimises  L = -mean_{g,q} e_hat / (v_hat + eps) + lam R(phi)  with Adam 3e-4, 2000 updates, group batch 16,
U frozen, identity initialisation by default.  Checkpoint selection uses ONLY the validation groups handed in as ``val``
(independent source-validation states); the training loss never sees them.  The function receives label ARRAYS, never a
reward registry, so it cannot load test labels.

Maps: any module with ``inverse(x, obs=None, return_angles=False)``.  If the module also has ``inverse_logdet`` it is
treated as NON-preserving (D-017 a) and the importance-weighted objective  E_x[ w(x) T^-1(x) b(x) ],
w = N(T^-1 x) |det J_{T^-1}(x)| / N(x),  is used instead (plain eq. 7 would be biased there).
"""
from __future__ import annotations

import copy
import hashlib
import math
import time
from dataclasses import dataclass, field, asdict

import numpy as np
import torch
from torch import nn

from ..geometry.energy import angle_penalty, cross_energy, crossfit_gradients, rho, second_moment, split_ab
from ..transforms import GaussianPairMap
from ..transforms.maps import parallel_schedule

F32 = torch.float32


@dataclass
class GroupData:
    x: torch.Tensor      # [G, n, D] native noise (estimation draws)
    b: torch.Tensor      # [G, n, Q] advantages
    v: torch.Tensor      # [G, Q] independent normaliser
    clusters: np.ndarray | None = None   # episode id per group (for uncertainty)

    def to(self, device):
        return GroupData(self.x.to(device), self.b.to(device), self.v.to(device), self.clusters)


@dataclass
class FitConfig:
    lam: float = 1e-3
    lr: float = 3e-4
    updates: int = 2000
    group_batch: int = 16
    eval_every: int = 100
    eps: float = 1e-3
    seed: int = 0
    n_val_splits: int = 8        # random A/B splits averaged in the validation score
    val_estimator: str = "ab"   # "allpairs": evaluation by the all-pairs U-statistic (D-023); training always uses the A/B split (eq. 7-8)
    fd_weight: float = 0.0
    weight_decay: float = 0.0    # D-024 tuning knobs (starting values: 0 / 64 / no early stop)
    hidden: int = 64
    shared: bool = True          # D-025: one angle network per layer shared by its pairs (p.7); False = separate-network capacity ablation
    patience: int = 0            # >0: stop after this many validation checks without a new best; the selected checkpoint is unchanged unless a later new best would have occurred after that many non-improving checks
    kinds: tuple | None = None   # map kinds fitted under this setting (None: the caller's default list); lets one selection mix e.g. standard and basis-adapted maps
    stop_frac: float = 0.0       # >0: stop when validation energy falls this fraction below its best (and best_update >= 1 eval ago)


# ------------------------------------------------------------------ maps
class ResidualAffineMap(nn.Module):
    """Non-preserving control (D-017 a): affine coupling layers with the same schedule, conditioning block and MLP width as
    GaussianPairMap.  Layer: y_R = x_R * exp(s(c)) + t(c), (s, t) from a 2x64 tanh MLP on the untouched block c; s bounded
    by ``s_max * tanh``.  Exact inverse and log-determinant; zero-initialised last layer gives the identity.  It does NOT
    preserve N(0, I) (scale and shift change the law)."""

    def __init__(self, dim, n_layers=4, hidden=64, seed=0, zero_init=True, last_scale=1.0, s_max=1.0):
        super().__init__()
        sched = parallel_schedule(dim, n_layers, seed)
        self.dim, self.s_max = dim, s_max
        g = torch.Generator().manual_seed(seed + 1)
        self.sched, self.nets = sched, nn.ModuleList()
        for s in sched:
            rot = [i for p in s["pairs"] for i in p]
            net = nn.Sequential(nn.Linear(len(s["cond"]), hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                                nn.Linear(hidden, 2 * len(rot)))
            for m in net:
                if isinstance(m, nn.Linear):
                    nn.init.uniform_(m.weight, -1 / math.sqrt(m.in_features), 1 / math.sqrt(m.in_features), generator=g)
                    nn.init.zeros_(m.bias)
            if zero_init:
                nn.init.zeros_(net[-1].weight)
            else:
                net[-1].weight.data *= last_scale
            self.nets.append(net)
        self.rots = [torch.as_tensor([i for p in s["pairs"] for i in p]) for s in sched]
        self.conds = [torch.as_tensor(s["cond"]) for s in sched]

    def _st(self, l, z):
        o = self.nets[l](z[:, self.conds[l]])
        n = o.shape[-1] // 2
        return self.s_max * torch.tanh(o[:, :n]), o[:, n:]

    def forward(self, z, obs=None):
        for l in range(len(self.nets)):
            s, t = self._st(l, z)
            y = z.clone()
            y[:, self.rots[l]] = z[:, self.rots[l]] * torch.exp(s) + t
            z = y
        return z

    def inverse_logdet(self, x, obs=None):
        """z = T^-1(x) and log |det dz/dx| per row; also returns the list of (s, t) for the regulariser."""
        logdet, params = torch.zeros(x.shape[0], dtype=x.dtype, device=x.device), []
        for l in reversed(range(len(self.nets))):
            s, t = self._st(l, x)           # depends only on the untouched block, unchanged by the layer
            y = x.clone()
            y[:, self.rots[l]] = (x[:, self.rots[l]] - t) * torch.exp(-s)
            logdet = logdet - s.sum(-1)
            params += [s, t]
            x = y
        return x, logdet, params

    def inverse(self, x, obs=None, return_angles=False):
        z, _, params = self.inverse_logdet(x, obs)
        return (z, params) if return_angles else z


def make_map(kind: str, D: int, seed: int = 0, hidden: int = 64, n_layers: int = 4, last_scale: float = 0.1, shared: bool = True, U=None):
    if kind == "identity":                    # primary (PDF p.7): zero-initialised last layer
        return GaussianPairMap(D, n_layers=n_layers, hidden=hidden, seed=seed, zero_init=True, shared=shared)
    if kind == "small_random":                # D-019 pre-registered variant: one fixed scale, fixed seed
        return GaussianPairMap(D, n_layers=n_layers, hidden=hidden, seed=seed, zero_init=False, last_scale=0.1, shared=shared)
    if kind.startswith("adapted_"):            # D-031: basis-adapted forms; suffix _rand = the small-random initialisation of D-019
        from ..transforms import BasisAdaptedMap
        base = kind[:-5] if kind.endswith("_rand") else kind
        return BasisAdaptedMap(U, base, seed=seed, hidden=hidden, shared=shared, zero_init=not kind.endswith("_rand"),
                               last_scale=last_scale, n_layers=n_layers if base == "adapted_parallel" else None)
    if kind == "residual":                    # D-017 a (identity start, non-preserving)
        # capacity matched to the shared-network pair map (D = 28, hidden 64: 22,788 vs 22,512 parameters at hidden 56); separate ablation keeps hidden
        return ResidualAffineMap(D, n_layers=n_layers, hidden=int(round(hidden * 0.875)) if shared else hidden, seed=seed)
    raise ValueError(kind)


@torch.no_grad()
def rms_angle(T, D: int, n: int = 20000, seed: int = 0) -> float:
    g = torch.Generator().manual_seed(seed)
    _, ang = T.inverse(torch.randn(n, D, generator=g), None, return_angles=True)
    return float(torch.sqrt(torch.cat([a.reshape(-1) for a in ang]).pow(2).mean()))


def random_matched_map(D: int, target_rms: float, seed: int = 1, n_layers: int = 4, hidden: int = 64, shared: bool = True) -> GaussianPairMap:
    """D-004 control: same architecture, random weights, last-layer scale bisected so that the RMS angle on N(0, I)
    equals ``target_rms`` (that of the trained map)."""
    lo, hi = 1e-4, 8.0
    mk = lambda sc: GaussianPairMap(D, n_layers=n_layers, hidden=hidden, seed=seed, zero_init=False, last_scale=sc, shared=shared)
    if not (rms_angle(mk(lo), D) <= target_rms <= rms_angle(mk(hi), D)):
        raise ValueError(f"target RMS angle {target_rms:.4f} outside the achievable bracket "
                         f"[{rms_angle(mk(lo), D):.4f}, {rms_angle(mk(hi), D):.4f}]")
    for _ in range(40):
        mid = math.sqrt(lo * hi)
        m = GaussianPairMap(D, n_layers=n_layers, hidden=hidden, seed=seed, zero_init=False, last_scale=mid, shared=shared)
        r = rms_angle(m, D)
        lo, hi = (mid, hi) if r < target_rms else (lo, mid)
    m = GaussianPairMap(D, n_layers=n_layers, hidden=hidden, seed=seed, zero_init=False, last_scale=math.sqrt(lo * hi), shared=shared)
    m.matched_rms = rms_angle(m, D)
    if abs(m.matched_rms - target_rms) > 0.01 * target_rms:
        raise RuntimeError(f"matched RMS angle {m.matched_rms:.4f} differs from target {target_rms:.4f} by more than 1%")
    return m


# ------------------------------------------------------------------ objective
def _project(g, U):
    return g if U is None else g @ U


def weighted_stats(T, x, b, U, v, eps, lam, idx_a, idx_b):
    """Non-preserving version: gA = mean_{i in A} w_i z_i b_i with importance weights w (gradient flows through w)."""
    G, n, D = x.shape
    z2d, logdet, params = T.inverse_logdet(x.reshape(G * n, D))
    z = z2d.reshape(G, n, D)
    logw = (-0.5 * (z2d ** 2).sum(-1) + 0.5 * (x.reshape(G * n, D) ** 2).sum(-1) + logdet).reshape(G, n)
    w = torch.exp(logw)
    zw = z * w.unsqueeze(-1)
    gA, gB = crossfit_gradients(zw, b, idx_a, idx_b)
    e = cross_energy(gA, gB, U)
    r = rho(e, v, eps)
    ess = (w.sum(1) ** 2 / (w ** 2).sum(1)).detach()
    reg = angle_penalty(params)
    return r, reg, ess


def batch_loss(T, x, b, v, U, cfg: FitConfig, idx_a, idx_b):
    if hasattr(T, "inverse_logdet"):
        r, reg, ess = weighted_stats(T, x, b, U, v, cfg.eps, cfg.lam, idx_a, idx_b)
        return -r.mean() + cfg.lam * reg, dict(rho=float(r.mean()), ess_frac=float((ess / x.shape[1]).mean()))
    G, n, D = x.shape
    z2d, ang = T.inverse(x.reshape(G * n, D), None, return_angles=True)
    z = z2d.reshape(G, n, D)
    gA, gB = crossfit_gradients(z, b, idx_a, idx_b)
    r = rho(cross_energy(gA, gB, U), v, cfg.eps)
    reg = angle_penalty(ang)
    return -r.mean() + cfg.lam * reg, dict(rho=float(r.mean()))


@torch.no_grad()
def evaluate(T, data: GroupData, U, cfg: FitConfig, seed: int = 123, per_group: bool = False):
    """Cross-fitted rho over fixed random A/B splits (averaged), per group & objective if requested."""
    G, n, D = data.x.shape
    if cfg.val_estimator == "allpairs" and not hasattr(T, "inverse_logdet"):
        from ..geometry.bases import allpairs_energy
        z = T.inverse(data.x.reshape(G * n, D)).reshape(G, n, D)
        e = allpairs_energy(z, data.b, U)
        r = rho(e, data.v, cfg.eps)
        return r if per_group else float(r.mean())
    gen = torch.Generator().manual_seed(seed)
    rs = []
    for _ in range(cfg.n_val_splits):
        ia, ib = split_ab(n, shuffle=True, generator=gen)
        if hasattr(T, "inverse_logdet"):
            r, _, _ = weighted_stats(T, data.x, data.b, U, data.v, cfg.eps, 0.0, ia, ib)
        else:
            z = T.inverse(data.x.reshape(G * n, D)).reshape(G, n, D)
            gA, gB = crossfit_gradients(z, data.b, ia, ib)
            r = rho(cross_energy(gA, gB, U), data.v, cfg.eps)
        rs.append(r)
    r = torch.stack(rs).mean(0)
    return r if per_group else float(r.mean())


def map_hash(T, extra: str = "") -> str:
    h = hashlib.sha256((extra + f"|shared={getattr(T, 'shared', None)}").encode())
    for k, v in sorted(T.state_dict().items()):
        h.update(k.encode()); h.update(v.detach().cpu().to(torch.float32).numpy().tobytes())
    return h.hexdigest()


@dataclass
class FitResult:
    state_dict: dict
    best_update: int
    best_val: float
    history: list
    step0: dict
    map_hash: str
    rms_angle: float
    wall_s: float
    cfg: dict = field(default_factory=dict)


def fit_map(train: GroupData, val: GroupData, U, cfg: FitConfig, T=None, kind: str = "identity", device="cpu",
            log=None) -> tuple:
    """Returns (T_selected, FitResult).  ``train`` and ``val`` are different groups (different episodes) by construction."""
    D = train.x.shape[-1]
    torch.manual_seed(cfg.seed)
    T = make_map(kind, D, seed=cfg.seed, hidden=cfg.hidden, shared=cfg.shared, U=U) if T is None else T
    T = T.to(device)
    train, val = train.to(device), val.to(device)
    U = None if U is None else torch.as_tensor(U, dtype=F32, device=device)
    opt = torch.optim.AdamW(T.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay) if cfg.weight_decay > 0 else torch.optim.Adam(T.parameters(), lr=cfg.lr)
    gen = torch.Generator().manual_seed(cfg.seed + 17)
    G, n, _ = train.x.shape
    t0 = time.time()

    def grad_norm_full():
        T.zero_grad()
        ia, ib = split_ab(n, shuffle=True, generator=torch.Generator().manual_seed(cfg.seed + 5))
        loss, _ = batch_loss(T, train.x, train.b, train.v, U, cfg, ia, ib)
        loss.backward()
        gn = math.sqrt(sum(float(p.grad.pow(2).sum()) for p in T.parameters() if p.grad is not None))
        T.zero_grad()
        return gn, float(loss)

    gn0, loss0 = grad_norm_full()
    v0 = evaluate(T, val, U, cfg)
    step0 = dict(grad_norm=gn0, train_loss=loss0, val_rho=v0, train_rho=evaluate(T, train, U, cfg))
    best, best_sd, best_u = v0, copy.deepcopy(T.state_dict()), 0
    stale = 0
    hist = [dict(update=0, val_rho=v0, grad_norm=gn0, train_loss=loss0)]
    for u in range(1, cfg.updates + 1):
        gi = torch.randperm(G, generator=gen)[: min(cfg.group_batch, G)].to(device)
        ia, ib = split_ab(n, shuffle=True, generator=gen)
        loss, st = batch_loss(T, train.x[gi], train.b[gi], train.v[gi], U, cfg, ia.to(device), ib.to(device))
        opt.zero_grad(); loss.backward(); opt.step()
        if u % cfg.eval_every == 0 or u == cfg.updates:
            vr = evaluate(T, val, U, cfg)
            row = dict(update=u, val_rho=vr, train_loss=float(loss), **{k: v for k, v in st.items()})
            hist.append(row)
            if log:
                log(row)
            if vr > best:
                best, best_sd, best_u, stale = vr, copy.deepcopy(T.state_dict()), u, 0
            else:
                stale += 1
            if cfg.patience > 0 and stale >= cfg.patience:
                break
            if cfg.stop_frac > 0 and vr < best - cfg.stop_frac * abs(best) and u > best_u:
                break
    T.load_state_dict(best_sd)
    T = T.cpu()
    res = FitResult(best_sd, best_u, best, hist, step0, map_hash(T, kind), rms_angle(T, D), time.time() - t0, asdict(cfg))
    return T, res
