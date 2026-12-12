"""How much of E b^2 is the squared per-state mean of b (fit and validation states only; synthetic data)?  And what would per-state
centring of b do to the width of the all-pairs linear-energy interval?  Diagnostic only: the estimator is NOT changed.
  python scripts/probe_gonogo_centering.py --out centering.json [--run ext_can_e5000_v1]"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, torch
from reframe.geometry.bases import allpairs_energy, cluster_boot

def share(b):                      # b [S, n, Q] -> share of the mean of b^2 that is the squared per-state mean, per objective
    m = b.mean(1)
    return (m ** 2).mean(0) / (b ** 2).mean((0, 1))

def width(x, b, U, v, eps, ep, centre):
    bb = b - b.mean(1, keepdims=True) if centre else b
    e = allpairs_energy(torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(bb, dtype=torch.float32), torch.as_tensor(U, dtype=torch.float32)).numpy()
    r = (e / (v + eps)).mean(1)
    est, lo, hi = cluster_boot(r, ep, np.mean, 1000, 0)
    return dict(est=float(est), lo=float(lo), hi=float(hi), width=float(hi - lo))

ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--run", default=None)
a = ap.parse_args(); res = {}
import probe_gonogo_power as pg
for s in pg.STRUCTS:                                   # synthetic: planted 30% structures, fit-sized data
    fit, val, te = pg.datasets(s, 0.04, 0.0138, 3)
    U = np.eye(28)[:, [pg.A, pg.I, pg.J, 0, 2, 3, 4, 7]]; eps = float(0.1 * np.median(fit["v"]))
    res[f"synthetic/{s}"] = dict(share=share(fit["b"]).tolist(), raw=width(val["x"], val["b"], U, val["v"], eps, val["ep"], False),
                                 centred=width(val["x"], val["b"], U, val["v"], eps, val["ep"], True))
if a.run:
    import probe_gonogo_real as real
    from reframe.experiments.source_gonogo import _ab_halves, _grads
    from reframe.geometry.bases import reward_linear_basis
    root, reg, tcfg, ids, ctr, cva, bl = real.setup(a.run)
    fit = real.prepare(root, ("fit", "validation"), reg, ids, bl, tcfg, ctr); val = real.prepare(root, ("validation", "validation"), reg, ids, bl, tcfg, cva)
    eps = float(0.1 * np.median(fit["v"])); ia, ib = _ab_halves(len(fit["x"]), fit["x"].shape[1], 1); gA, gB = _grads(fit["x"], fit["b"], ia, ib)
    U = reward_linear_basis(gA, gB, fit["v"], eps, 8).U.numpy()
    res["real"] = dict(objectives_fit=[ids[i] for i in ctr], objectives_val=[ids[i] for i in cva], share_fit=share(fit["b"]).tolist(), share_val=share(val["b"]).tolist(),
                       raw=width(val["x"], val["b"], U, val["v"], eps, val["ep"], False), centred=width(val["x"], val["b"], U, val["v"], eps, val["ep"], True))
json.dump(res, open(a.out, "w"), indent=1); print(json.dumps(res, indent=1)[:3000])
