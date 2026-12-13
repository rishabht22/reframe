"""Go / no-go analysis of the D-023 extension (arrays in, verdict out).

Pipeline (fixed in D-023 before any extension data exists):
  1. eps fixed from fit-state statistics; U_R (k = 8) from the A/B symmetrised cross-products on the fit states;
     optional AGOP basis; the stronger linear basis is chosen on VALIDATION states by the all-pairs energy.
  2. Maps (identity start and the D-019 small-random start) are fitted on the fit states with eq. 8 (A/B split); checkpoint and
     variant are selected on VALIDATION states only, evaluated with the all-pairs estimator.
  3. Everything is frozen (hashes returned).  Test states are then read once: relative gain of the map over the selected linear
     basis in mean normalised energy e / (v + eps), averaged over the evaluation objectives; episode-clustered bootstrap;
     sign of the gain in each draw block.
  4. Verdict.  GO: linear-energy 95% interval above 0, gain >= 15%, gain interval above 0, gain positive in >= 2 of 3 blocks.
     NO-GO: the gain interval lies below 15%.  Otherwise INCONCLUSIVE.  Estimates are never clipped.

Inputs are arrays only; the caller decides which labels it passes (real data: through load_source and its guards).
"""
from __future__ import annotations

import copy

import numpy as np
import torch

from ..geometry.bases import agop_basis, allpairs_energy, cluster_boot, reward_linear_basis, reward_linear_basis_allpairs
from .source_fit import FitConfig, GroupData, evaluate, fit_map, map_hash

GAIN_THRESHOLD = 0.15


def _ab_halves(S, n, seed):
    rng = np.random.default_rng(seed)
    perm = np.stack([rng.permutation(n) for _ in range(S)])
    return perm[:, : n // 2], perm[:, n // 2: 2 * (n // 2)]


def _grads(x, b, ia, ib):
    g = lambda idx: np.einsum("snd,snq->sqd", np.take_along_axis(x, idx[..., None], 1), np.take_along_axis(b, idx[..., None], 1)) / idx.shape[1]
    return g(ia), g(ib)


def _rho(T, x, b, v, U, eps, sl=None, mask=None, raw=False):
    """[S, Q] all-pairs normalised energy of the map T (None = identity) on draws ``sl`` (index array or None)."""
    xt = torch.as_tensor(x if sl is None else x[:, sl], dtype=torch.float32)
    bt = torch.as_tensor(b if sl is None else b[:, sl], dtype=torch.float32)
    S, n, D = xt.shape
    with torch.no_grad():
        z = xt if T is None else T.inverse(xt.reshape(S * n, D)).reshape(S, n, D)
        e = allpairs_energy(z, bt, None if U is None else torch.as_tensor(U, dtype=torch.float32), mask=mask)
    if raw:
        return e.numpy()
    return (e / (torch.as_tensor(v, dtype=torch.float32) + eps)).numpy()


def ratio_ci(num_den, clusters, n_boot=2000, seed=0):
    """Cluster-bootstrap interval of mean(num) / mean(den) - 1 style ratios; unbounded if the denominator is not stable."""
    num_den = np.asarray(num_den)                        # [S, 2]
    est = num_den[:, 0].mean() / num_den[:, 1].mean() - 1.0
    ue = np.unique(clusters)
    groups = [np.flatnonzero(clusters == e) for e in ue]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(ue), len(ue))])
        m = num_den[idx].mean(0)
        vals.append(m[0] / m[1] - 1.0 if m[1] > 1e-12 else np.nan)
    vals = np.asarray(vals)
    if np.isnan(vals).mean() > 0.025:
        return float(est), -np.inf, np.inf
    return float(est), float(np.nanquantile(vals, 0.025)), float(np.nanquantile(vals, 0.975))


def select_linear(fit: dict, val: dict, k: int = 8, use_agop: bool = False, seed: int = 0, U_fixed=None, extra_bases: dict | None = None,
                  ur_estimator: str = "allpairs"):
    """The linear part of the selection (fit and validation states only): eps, the candidate bases (U_R from the fit states, extra bases such as
    the PSS-style one), their validation energy, and the comparator.  Returns (cands, vscore, best_lin, eps)."""
    eps = float(0.1 * np.median(fit["v"]))
    S, n, D = fit["x"].shape
    ia, ib = _ab_halves(S, n, seed + 1)
    gA, gB = _grads(fit["x"], fit["b"], ia, ib)
    if ur_estimator == "allpairs":          # D-033 (default); "ab" reproduces the earlier runs
        cands = {"U_R": reward_linear_basis_allpairs(fit["x"], fit["b"], fit["v"], eps, k).U.numpy()}
    else:
        cands = {"U_R": reward_linear_basis(gA, gB, fit["v"], eps, k).U.numpy()}
    for name, Ue in (extra_bases or {}).items():      # e.g. the PSS-style basis built from fit states only (matched linear comparator)
        cands[name] = np.asarray(Ue, dtype=np.float64)
    if U_fixed is not None:          # synthetic calibration only: the true planted subspace instead of the estimated basis
        cands = {"U_true": np.asarray(U_fixed, dtype=np.float64)}
    if use_agop and U_fixed is None:
        cands["AGOP"] = agop_basis(fit["obs0"], fit["x"], fit["b"], fit["v"], eps, k, seed=seed, clusters=fit["ep"])["eig"].U.numpy()
    vscore = {name: float(_rho(None, val["x"], val["b"], val["v"], U, eps).mean()) for name, U in cands.items()}
    return cands, vscore, max(vscore, key=vscore.get), eps


def select_stage(fit: dict, val: dict, cfg: FitConfig | None = None, k: int = 8, use_agop: bool = True, seed: int = 0,
                 variants=("identity", "small_random"), oracle_map=None, settings: dict | None = None, device="cpu", log=None,
                 U_fixed=None, init_maps: dict | None = None, extra_bases: dict | None = None, ur_estimator: str = "allpairs"):
    """Everything that is chosen on fit and validation states: eps, basis, map candidates, selected map.  Returns (out, U, T, eps);
    nothing here reads test states.  The caller freezes (hashes) U and T before calling ``test_stage``."""
    # D-024 item 2: at most two training settings (p.8 starting values and the tuned one) x the two D-019 initialisations
    settings = settings or {"cfg": cfg or FitConfig()}
    cfg = next(iter(settings.values()))
    out = {}
    cands, vscore, best_lin, eps = select_linear(fit, val, k, use_agop, seed, U_fixed, extra_bases, ur_estimator)
    cfg = FitConfig(**{**cfg.__dict__, "eps": eps, "val_estimator": "allpairs"})   # cfg.seed is the MAP seed (fixed); `seed` seeds the splits and bootstraps
    U = cands[best_lin]
    others = [n_ for n_ in cands if n_ != best_lin]
    out_other = (others[0] if others else None)
    out.update(eps=eps, linear_candidates_val_rho=vscore, linear_basis=best_lin, other_basis=out_other,
               other_basis_array=(cands[out_other].tolist() if out_other else None), ur_estimator=ur_estimator)
    tr = GroupData(torch.as_tensor(fit["x"], dtype=torch.float32), torch.as_tensor(fit["b"], dtype=torch.float32),
                   torch.as_tensor(fit["v"], dtype=torch.float32), fit["ep"])
    va = GroupData(torch.as_tensor(val["x"], dtype=torch.float32), torch.as_tensor(val["b"], dtype=torch.float32),
                   torch.as_tensor(val["v"], dtype=torch.float32), val["ep"])
    fits = {}
    if oracle_map is not None:      # power-study only: skip fitting, use a known map (separates pipeline power from learnability)
        class _R:  # minimal stand-in for FitResult
            best_val = float(_rho(oracle_map, val["x"], val["b"], val["v"], U, eps).mean()); best_update = -1
            map_hash = "oracle"; step0 = {}
        fits["oracle"] = (oracle_map, _R)
    else:
        for sname, scfg in settings.items():
            scfg = FitConfig(**{**scfg.__dict__, "eps": eps, "val_estimator": "allpairs"})
            for kind in (tuple(scfg.kinds) if scfg.kinds else variants):
                T, r = fit_map(tr, va, U, scfg, kind=kind, T=copy.deepcopy(init_maps[kind]) if init_maps and kind in init_maps else None, device=device, log=(lambda row, _n=f"{sname}/{kind}": log(_n, row)) if log else None)
                fits[f"{sname}/{kind}"] = (T, r)
    sel = max(fits, key=lambda kd: fits[kd][1].best_val)
    T, res = fits[sel]
    out.update(map_variant=sel, map_best_update=res.best_update, map_val_rho=res.best_val, map_hash=res.map_hash,
               map_step0=res.step0, variant_val_rho={kd: fits[kd][1].best_val for kd in fits},
               map_identity_selected=bool(res.best_update == 0 and sel == "identity"))
    out["U_hash"] = map_hash_array(U)
    out["no_map_selected"] = bool(oracle_map is None and res.best_update == 0)
    return out, U, T, eps


def decide(fit: dict, val: dict, test: dict, cfg: FitConfig | None = None, k: int = 8, use_agop: bool = True, seed: int = 0,
           n_boot: int = 2000, variants=("identity", "small_random"), oracle_map=None, settings: dict | None = None, device="cpu",
           log=None, exclude_test=None, U_fixed=None, test_mask=None, init_maps: dict | None = None, extra_bases: dict | None = None,
           gate_passed: bool = True) -> dict:
    """fit: x [S, n, D], b [S, n, Qtr] (training objectives), v [S, Qtr], ep, obs0 (optional, for AGOP).
    val / test: x, b [S, n, Qe] (evaluation objectives), v [S, Qe], ep; test also block [n] (draw block index).
    ``select_stage`` then ``test_stage`` (the real-data script runs them separately, with the freeze in between)."""
    out, U, T, eps = select_stage(fit, val, cfg, k, use_agop, seed, variants, oracle_map, settings, device, log, U_fixed, init_maps, extra_bases)
    Uo = np.asarray(out["other_basis_array"]) if out.get("other_basis_array") is not None else None
    return test_stage(out, U, T, eps, test, seed, n_boot, exclude_test, test_mask, oracle=oracle_map is not None, gate_passed=gate_passed, U_other=Uo)


def pooled_stats(e_lin, e_map, v, ep, n_boot=2000, seed=0):
    """Pooled quantity beside the primary one (D-033): mean energy over mean variance (per objective, then averaged over objectives), for the
    linear energy and for the relative gain of the map, with episode-clustered intervals.  e_*, v: [S, Q] (v = independent E b^2)."""
    ep = np.asarray(ep); ue = np.unique(ep); groups = [np.flatnonzero(ep == e) for e in ue]
    def stat(ix):
        lin = (e_lin[ix].mean(0) / v[ix].mean(0)).mean(); mp = (e_map[ix].mean(0) / v[ix].mean(0)).mean() if e_map is not None else np.nan
        return lin, (mp / lin - 1.0 if (e_map is not None and lin > 1e-12) else np.nan)
    est = stat(np.arange(len(ep)))
    rng = np.random.default_rng(seed); bs = np.array([stat(np.concatenate([groups[i] for i in rng.integers(0, len(ue), len(ue))])) for _ in range(n_boot)])
    ci = lambda col: (float(np.nanquantile(bs[:, col], 0.025)), float(np.nanquantile(bs[:, col], 0.975))) if not np.isnan(bs[:, col]).all() else (float("nan"), float("nan"))
    return dict(linear=dict(est=float(est[0]), lo=ci(0)[0], hi=ci(0)[1]), gain=dict(est=float(est[1]), lo=ci(1)[0], hi=ci(1)[1]))


def _analyse(T, U, eps, test, n_boot, seed, state_keep=None, draw_mask=None, no_map=False):
    """Primary-style summary on a subset of the test states and/or draws (frozen U and map).  Everything, including the per-block
    differences, is recomputed on the kept states and draws."""
    S = len(test["x"])
    keep = np.ones(S, dtype=bool) if state_keep is None else np.asarray(state_keep, dtype=bool)
    dm = np.ones(test["x"].shape[:2], dtype=bool) if draw_mask is None else np.asarray(draw_mask, dtype=bool)
    dm = dm & keep[:, None]
    v = test.get("v_dedup", test["v"]) if draw_mask is not None else test["v"]
    lin = _rho(None, test["x"], test["b"], v, U, eps, mask=dm)
    ep = np.asarray(test["ep"])
    ok = keep & (dm.sum(1) >= 2)
    ls = lin.mean(1)
    le = cluster_boot(ls[ok], ep[ok], np.mean, n_boot, seed)
    res = dict(n_states=int(ok.sum()), n_draws=int(dm.sum()), linear_energy=dict(est=float(le[0]), lo=float(le[1]), hi=float(le[2])))
    e_lin = _rho(None, test["x"], test["b"], v, U, eps, mask=dm, raw=True)
    vv = np.asarray(v)
    if no_map:
        res["pooled"] = pooled_stats(e_lin[ok], None, vv[ok], ep[ok], max(n_boot, 200), seed)
    if no_map:
        res.update(gain=dict(est=float("nan"), lo=float("nan"), hi=float("nan")), blocks_positive=0, block_differences=[], per_objective=[],
                   verdict="no map selected")
        return res
    mp = _rho(T, test["x"], test["b"], v, U, eps, mask=dm)
    ms = mp.mean(1)
    ge = ratio_ci(np.stack([ms, ls], 1)[ok], ep[ok], n_boot, seed)
    pos = []
    for bk in np.unique(test["block"]):
        mb = dm & (np.asarray(test["block"]) == bk)[None, :]
        okb = keep & (mb.sum(1) >= 2)
        pos.append(float((_rho(T, test["x"], test["b"], v, U, eps, mask=mb) - _rho(None, test["x"], test["b"], v, U, eps, mask=mb)).mean(1)[okb].mean()))
    e_map = _rho(T, test["x"], test["b"], v, U, eps, mask=dm, raw=True)
    res["pooled"] = pooled_stats(e_lin[ok], e_map[ok], vv[ok], ep[ok], max(n_boot, 200), seed)
    res.update(gain=dict(est=float(ge[0]), lo=float(ge[1]), hi=float(ge[2])), block_differences=pos, blocks_positive=int(sum(p > 0 for p in pos)),
               per_objective=[dict(lin=float(lin[ok][:, q].mean()), map=float(mp[ok][:, q].mean())) for q in range(lin.shape[1])])
    res["verdict"] = _verdict(le[1], ge, res["blocks_positive"], res["pooled"]["gain"]["est"])
    return res


def test_stage(out: dict, U, T, eps: float, test: dict, seed: int = 0, n_boot: int = 2000, exclude_test=None, test_mask=None,
               oracle: bool = False, gate_passed: bool = True, U_other=None) -> dict:
    """Reads the test states once, with the frozen basis and map.  Fills the result dict ``out`` of ``select_stage``.
    ``gate_passed`` (frozen with the settings, D-028/D-031): when False, "no-go" and "no map selected" are REPORTED as inconclusive."""
    out = dict(out)
    no_map = bool(out["no_map_selected"]) and not oracle         # training never beat its own start on validation (D-024)
    prim = _analyse(T, U, eps, test, n_boot, seed, no_map=no_map)
    out.update(prim)
    out["gate_passed"] = bool(gate_passed)
    if U_other is not None and not no_map:      # D-033 item 2: the gain over the linear basis that was NOT selected (does not change the verdict)
        lo_ = _rho(None, test["x"], test["b"], test["v"], U_other, eps); mp_ = _rho(T, test["x"], test["b"], test["v"], U, eps)
        ge = ratio_ci(np.stack([mp_.mean(1), lo_.mean(1)], 1), np.asarray(test["ep"]), n_boot, seed)
        pl = pooled_stats(_rho(None, test["x"], test["b"], test["v"], U_other, eps, raw=True), _rho(T, test["x"], test["b"], test["v"], U, eps, raw=True),
                          np.asarray(test["v"]), test["ep"], max(n_boot, 200), seed)
        out["gain_over_unselected_basis"] = dict(basis=out.get("other_basis"), linear_energy_of_it=float(lo_.mean()),
                                                 gain=dict(est=float(ge[0]), lo=float(ge[1]), hi=float(ge[2])), pooled=pl)
    if exclude_test is not None and len(exclude_test):          # D-026: same frozen U and map, without the listed test states
        keep = ~np.isin(np.asarray(test["state_idx"]), np.asarray(exclude_test))
        s26 = _analyse(T, U, eps, test, n_boot, seed, state_keep=keep, no_map=no_map)
        out["sensitivity_without_states"] = dict(excluded=[int(i) for i in exclude_test], n_kept=int(keep.sum()), **s26,
                                                 verdict_rule_applied=s26["verdict"])
    reported = prim["verdict"]
    if test_mask is not None:       # D-029: first occurrence of each repeated noise vector, n_s draws per state, frozen U and map
        mk = np.asarray(test_mask, dtype=bool)
        s29 = _analyse(T, U, eps, test, n_boot, seed, draw_mask=mk, no_map=no_map)
        out["sensitivity_first_occurrence"] = dict(n_dropped=int((~mk).sum()), **s29, verdict_rule_applied=s29["verdict"],
                                                   same_verdict=s29["verdict"] == prim["verdict"])
        if s29["verdict"] != prim["verdict"]:
            reported = "inconclusive"                           # a verdict that differs under the sensitivity analysis
    if reported in ("no-go", "no map selected") and not gate_passed:
        reported = "inconclusive"                               # D-028 / D-031: a no-go counts only if the synthetic gate passed
    out["reported_verdict"] = reported
    return out


# ----------------------------------------------------------------------------- Hermite-2 diagnostic (D-024 item 4)
_IU = {}


def hermite2_features(x):
    """Orthonormal second-order Hermite features of x [n, D]: x_i x_j (i<j) and (x_i^2 - 1)/sqrt 2, [n, D(D+1)/2]."""
    D = x.shape[-1]
    if D not in _IU:
        _IU[D] = np.triu_indices(D)
    i, j = _IU[D]
    H = x[:, i] * x[:, j]
    d = i == j
    H[:, d] = (H[:, d] - 1) / np.sqrt(2)
    return H


def _h2_stats(Hs, b):
    C, E = [], []
    for H, bs in zip(Hs, b):
        c = bs - bs.mean(); n = len(c); m = H.T @ c / n
        C.append(m); E.append((n * n * (m @ m) - ((H * c[:, None]) ** 2).sum()) / (n * (n - 1)))
    C = np.array(C); S = len(C); t = C.sum(0)
    return C, np.array(E), float((t @ t - (C ** 2).sum()) / (S * (S - 1)))


def hermite2_coefficients(x, b):
    """Per-state coefficients c_s = mean_i h2(x_i)(b_i - mean b) [S, P] and per-state unbiased |c_s|^2 estimates [S]."""
    C, E, _ = _h2_stats([hermite2_features(np.asarray(xs, dtype=np.float64)) for xs in x], b)
    return C, E


def hermite2_energy(x, b, n_perm: int = 200, seed: int = 0) -> dict:
    """Second-order Hermite energy of one advantage channel b [S, n] on states x [S, n, D]: per-state mean and shared across states
    (mean over s != t of c_s . c_t), with a permutation null (b permuted over draws inside each state) for both.
    Shared energy near zero: no quadratic structure that one map common to all states could expose."""
    rng = np.random.default_rng(seed)
    Hs = [hermite2_features(np.asarray(xs, dtype=np.float64)) for xs in x]
    _, e, sh = _h2_stats(Hs, b); per = float(e.mean())
    null = []
    for _ in range(n_perm):
        bp = np.stack([bs[rng.permutation(len(bs))] for bs in b])
        _, e0, s0 = _h2_stats(Hs, bp); null.append((float(e0.mean()), s0))
    null = np.array(null)
    p = lambda v, nv: float((1 + (nv >= v).sum()) / (1 + len(nv)))
    return dict(per_state=per, shared=sh, null_per_state=(float(null[:, 0].mean()), float(null[:, 0].std())),
                null_shared=(float(null[:, 1].mean()), float(null[:, 1].std())),
                p_per_state=p(per, null[:, 0]), p_shared=p(sh, null[:, 1]))


def first_occurrence_masks(arrays: dict) -> dict:
    """arrays: name -> x [S, n, D] in the order of precedence (fit, validation, test).  Returns name -> bool [S, n], True for the first
    occurrence of every noise vector (exact float32 repeats), over all arrays together."""
    seen, out = set(), {}
    for name, x in arrays.items():
        x = np.ascontiguousarray(x, dtype=np.float32)
        m = np.ones(x.shape[:2], dtype=bool)
        for s_ in range(x.shape[0]):
            for i in range(x.shape[1]):
                k = x[s_, i].tobytes()
                if k in seen:
                    m[s_, i] = False
                else:
                    seen.add(k)
        out[name] = m
    return out


def _verdict(l_lo, g, blocks_positive, pooled_gain_est=None):
    """D-023 rule plus D-033: a go also needs a pooled gain with a point estimate above zero."""
    g_est, g_lo, g_hi = g
    if (l_lo > 0) and (g_est >= GAIN_THRESHOLD) and (g_lo > 0) and blocks_positive >= 2 and (pooled_gain_est is None or pooled_gain_est > 0):
        return "go"
    return "no-go" if (np.isfinite(g_hi) and g_hi < GAIN_THRESHOLD) else "inconclusive"


def map_hash_array(U) -> str:
    import hashlib
    return hashlib.sha256(np.ascontiguousarray(U, dtype=np.float32).tobytes()).hexdigest()
