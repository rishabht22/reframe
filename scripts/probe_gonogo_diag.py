"""Diagnosis of the random-layout failure (D-028 / coordinator message):
  proj       (a) squared projection of each planted direction (A, I, J) on the estimated basis U_R, with the rank of its eigenvalue;
             (b) oracle-map gain in the estimated U_R (versus the true subspace).  CPU only.
  noiseless  (c) can the fixed pairing represent the target?  Fit the map to NOISELESS advantages on random layouts, with the true
             subspace and with U_R, and report validation/test gain against the oracle.  Use a device.
Usage: python scripts/probe_gonogo_diag.py proj|noiseless --calib calib.json --out x.json [--reps 20] [--settings set.json --setting base]"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, torch
from probe_gonogo_power import one, STRUCTS, random_layout, datasets, TRUE_U
from reframe.experiments.source_gonogo import _ab_halves, _grads
from reframe.geometry.bases import reward_linear_basis

ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["proj", "noiseless"]); ap.add_argument("--calib", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--reps", type=int, default=20); ap.add_argument("--settings", default=None)
ap.add_argument("--setting", default="base"); ap.add_argument("--device", default="cpu"); ap.add_argument("--structs", nargs="+", default=list(STRUCTS))
ap.add_argument("--seed0", type=int, default=700000); ap.add_argument("--variants", nargs="+", default=["identity", "small_random"])
a = ap.parse_args()
cal = json.load(open(a.calib)); res = json.load(open(a.out)) if os.path.exists(a.out) else {}
for s in a.structs:
    rq = cal[f"{s}/0.3"]
    for r in range(a.reps):
        key = f"{s}/{r}"
        if key in res:
            continue
        seed = a.seed0 + 1000 * r + 17; L = random_layout(seed); row = {"layout": L}
        if a.cmd == "proj":
            fit, val, te = datasets(s, 0.04, rq, seed, L)
            eps = float(0.1 * np.median(fit["v"]))
            ia, ib = _ab_halves(128, 256, seed + 1); gA, gB = _grads(fit["x"], fit["b"], ia, ib)
            e = reward_linear_basis(gA, gB, fit["v"], eps, 8)
            U = e.U.numpy(); ev = e.eigvals.numpy()
            order = np.argsort(-ev)
            # projections of the planted directions; the rank is that of the eigenvector with the largest overlap
            row["proj"] = {n: float((U[c] ** 2).sum()) for n, c in zip("AIJ", L[:3])}
            row["energy_in_U_of_true_dirs_frac"] = float((U[list(L[:3])] ** 2).sum() / 3)
            row["eig_top"] = [float(v) for v in ev[:10]]
            for n, kw in (("oracle_estU", dict(oracle=True)), ("oracle_trueU", dict(oracle=True, true_U=True))):
                o = one(s, rq, seed, layout="random", n_boot=200, **kw); row[n] = dict(gain=o["gain"]["est"], verdict=o["verdict"])
        else:
            st = {a.setting: json.load(open(a.settings))[a.setting]}
            for n, kw in (("noiseless_estU", dict()), ("noiseless_trueU", dict(true_U=True))):
                t = time.time(); o = one(s, rq, seed, st, layout="random", n_boot=200, noise_scale=0.0, device=a.device, variants=tuple(a.variants), **kw)
                row[n] = dict(gain=o["gain"]["est"], verdict=o["verdict"], best_update=o["map_best_update"], sel=o["map_variant"], wall=time.time() - t)
            o = one(s, rq, seed, layout="random", n_boot=200, noise_scale=0.0, oracle=True, true_U=True); row["oracle_noiseless_trueU"] = dict(gain=o["gain"]["est"])
        res[key] = row; json.dump(res, open(a.out, "w"), indent=1); print(key, {k: v for k, v in row.items() if k != "layout"}, flush=True)
