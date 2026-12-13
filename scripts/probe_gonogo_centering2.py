"""Centering and normalisation check on FIT and VALIDATION states only (D-033 follow-up).  Options for b:
  baseline  b = G - V(s) with the fitted baseline (advantages(), what the analysis uses)
  centred   b = G - per-state mean of G over the estimation draws (what the coordinator's checks use)
Reports (i) the share of mean b^2 that is the squared per-state mean, (ii) the interval width of the all-pairs linear energy,
(iii) eq. 8 energy (mean e/(v+eps)) and pooled energy (mean e / mean v) of U_R (all-pairs and A/B estimators) and PSS on validation states.
The prepared arrays are cached in --cache so that reruns are instant.   python scripts/probe_gonogo_centering2.py --run R --out o.json --cache c.npz"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, torch
import probe_gonogo_real as real
from reframe.experiments.source_gonogo import _ab_halves, _grads, _rho, pooled_stats
from reframe.geometry.bases import reward_linear_basis, reward_linear_basis_allpairs, cluster_boot

ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--out", required=True); ap.add_argument("--cache", required=True)
a = ap.parse_args()
root, reg, tcfg, ids, ctr, cva, bl = real.setup(a.run) if not os.path.exists(a.cache) else (real.PROBE_ROOT / a.run, real.Registry.load(real.REPO / "configs/rewards/registry.yaml"), None, None, None, None, None)
ids = reg.ids("can", "validation"); ctr = [i for i, q in enumerate(ids) if reg.get(q, "validation").split == "train"]; cva = [i for i, q in enumerate(ids) if reg.get(q, "validation").split == "validation"]
allc = list(range(len(ids)))
if not os.path.exists(a.cache):
    D = {}
    for s in ("fit", "validation"):
        d = real.prepare(root, (s, "validation"), reg, ids, bl, tcfg, allc)
        D[s + "_x"], D[s + "_b"], D[s + "_v"], D[s + "_ep"] = d["x"], d["b"], d["v"], d["ep"]
    np.savez(a.cache, **D)
Z = np.load(a.cache)
cache = {s: np.load(real.Path("/ICONAS/users/rishabh/reframe/cache") / f"ext_can_e5000_v1_{s}_{reg.digest()[:12]}.npz") for s in ("fit", "validation")}
res = dict(ids=ids)
def opt_b(s, kind):
    if kind == "baseline":
        return Z[s + "_b"]
    G = cache[s]["G"][:, :256]; return G - G.mean(1, keepdims=True)
share = lambda b: ((b.mean(1) ** 2).mean(0) / (b ** 2).mean((0, 1))).tolist()
for kind in ("baseline", "centred"):
    b_fit, b_val = opt_b("fit", kind), opt_b("validation", kind)
    v_fit = Z["fit_v"]; v_val = Z["validation_v"]
    if kind == "centred":      # normaliser from the independent draws, centred the same way (per-state mean of the independent draws)
        Gn = {s: cache[s]["G"][:, 256:] for s in cache}; v_fit = ((Gn["fit"] - Gn["fit"].mean(1, keepdims=True)) ** 2).mean(1); v_val = ((Gn["validation"] - Gn["validation"].mean(1, keepdims=True)) ** 2).mean(1)
    eps = float(0.1 * np.median(v_fit[:, ctr]))
    x_fit, x_val = Z["fit_x"], Z["validation_x"]
    ia, ib = _ab_halves(len(x_fit), 256, 1); gA, gB = _grads(x_fit, b_fit[..., ctr], ia, ib)
    bases = {"U_R all-pairs": reward_linear_basis_allpairs(x_fit, b_fit[..., ctr], v_fit[:, ctr], eps, 8).U.numpy(),
             "U_R A/B": reward_linear_basis(gA, gB, v_fit[:, ctr], eps, 8).U.numpy(),
             "PSS": np.load(real.PSS_DIR / "U_pss.npy")}
    r = dict(eps=eps, share_val=dict(zip(ids, share(b_val))), share_fit=dict(zip(ids, share(b_fit))))
    ep = Z["validation_ep"]
    for name, U in bases.items():
        rho = _rho(None, x_val, b_val, v_val, U, eps); e = _rho(None, x_val, b_val, v_val, U, eps, raw=True)
        per = {}
        for grp, cols in (("validation objectives", cva), ("can_train_a", [ids.index("can_train_a")])):
            ci = cluster_boot(rho[:, cols].mean(1), ep, np.mean, 2000, 0); pl = pooled_stats(e[:, cols], None, v_val[:, cols], ep, 500, 0)
            per[grp] = dict(eq8=dict(est=float(ci[0]), lo=float(ci[1]), hi=float(ci[2]), width=float(ci[2] - ci[1])), pooled=pl["linear"])
        r[name] = per
    res[kind] = r
json.dump(res, open(a.out, "w"), indent=1)
for kind in ("baseline", "centred"):
    r = res[kind]; print(kind, "share of mean b^2 (validation states):", {k: round(v, 4) for k, v in r["share_val"].items()})
    for n in ("U_R all-pairs", "U_R A/B", "PSS"):
        for g, v in r[n].items():
            print(f"  {n:14s} {g:22s} eq8 {v['eq8']['est']:.4f} [{v['eq8']['lo']:.4f},{v['eq8']['hi']:.4f}] width {v['eq8']['width']:.4f} | pooled {v['pooled']['est']:.4f} [{v['pooled']['lo']:.4f},{v['pooled']['hi']:.4f}]")
