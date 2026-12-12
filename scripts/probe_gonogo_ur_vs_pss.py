"""D-034 item 5, information only (nothing is tuned on it): U_R (all-pairs and A/B estimators, fitted on FIT states) and the PSS-style basis,
scored on VALIDATION states with the D-034 baseline: eq. 8 energy on the validation objectives and the pooled energy.  Fit and validation only.
  python scripts/probe_gonogo_ur_vs_pss.py --run ext_can_e5000_v1 --out o.json"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import probe_gonogo_real as real
from reframe.experiments.source_gonogo import _ab_halves, _grads, _rho, pooled_stats
from reframe.geometry.bases import reward_linear_basis, reward_linear_basis_allpairs, cluster_boot

ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
root, reg, tcfg, ids, ctr, cva, _ = real.setup(a.run)
fit = real.prepare(root, ("fit", "validation"), reg, ids, None, tcfg, ctr)
val = real.prepare(root, ("validation", "validation"), reg, ids, None, tcfg, cva)
eps = float(0.1 * np.median(fit["v"]))
share = lambda b: float((b.mean(1) ** 2).mean() / (b ** 2).mean())
ia, ib = _ab_halves(len(fit["x"]), fit["b"].shape[1], 1); gA, gB = _grads(fit["x"], fit["b"], ia, ib)
bases = {"U_R all-pairs": reward_linear_basis_allpairs(fit["x"], fit["b"], fit["v"], eps, 8).U.numpy(),
         "U_R A/B": reward_linear_basis(gA, gB, fit["v"], eps, 8).U.numpy(), "PSS": real.load_pss(a.run)}
res = dict(estimator=real.ESTIMATOR_VERSION, eps=eps, validation_objectives=[ids[i] for i in cva], note="information only; D-033 rule is fixed")
for n, U in bases.items():
    rho = _rho(None, val["x"], val["b"], val["v"], U, eps); e = _rho(None, val["x"], val["b"], val["v"], U, eps, raw=True)
    ci = cluster_boot(rho.mean(1), val["ep"], np.mean, 2000, 0); pl = pooled_stats(e, None, val["v"], val["ep"], 500, 0)
    res[n] = dict(eq8=dict(est=float(ci[0]), lo=float(ci[1]), hi=float(ci[2])), pooled=pl["linear"])
    print(f"{n:14s} eq8 {ci[0]:.4f} [{ci[1]:.4f},{ci[2]:.4f}]  pooled {pl['linear']['est']:.4f} [{pl['linear']['lo']:.4f},{pl['linear']['hi']:.4f}]", flush=True)
json.dump(res, open(a.out, "w"), indent=1)
