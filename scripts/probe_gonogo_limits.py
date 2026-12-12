"""What limits the learned map? (D-028 item 5)  On random layouts at a 30% ideal gain, per structure:
  oracle_estU   ideal map in the ESTIMATED eight-dimensional basis (limit from the frozen basis)
  oracle_trueU  ideal map in the true subspace (reference, equals the target)
  more_data     the given setting fitted with 10x more fit and validation states (optimisation/overfitting: variance)
  oracle_init   fit started from a map distilled to the ideal one (optimisation; its residual shows whether the family can represent it)
Usage: python scripts/probe_gonogo_limits.py --calib calib.json --settings set.json --out limits.json --reps 6 [--device cuda]"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from probe_gonogo_power import one, STRUCTS, random_layout, distill_to_oracle

ap = argparse.ArgumentParser()
ap.add_argument("--calib", required=True); ap.add_argument("--settings", required=True); ap.add_argument("--setting", default="base")
ap.add_argument("--out", required=True); ap.add_argument("--reps", type=int, default=6); ap.add_argument("--device", default="cpu")
ap.add_argument("--seed0", type=int, default=0)
a = ap.parse_args()
cal = json.load(open(a.calib)); cfg = json.load(open(a.settings))[a.setting]; st = {a.setting: cfg}
res = json.load(open(a.out)) if os.path.exists(a.out) else {}
for s in STRUCTS:
    rq = cal[f"{s}/0.3"]
    for r in range(a.reps):
        key = f"{s}/{r}"
        if key in res:
            continue
        seed = a.seed0 + 1000 * r + 17; L = random_layout(seed); row = {"layout": L}
        for name, kw in (("oracle_estU", dict(oracle=True)), ("oracle_trueU", dict(oracle=True, true_U=True)),
                         ("fit", dict(settings=st, device=a.device)), ("more_data", dict(settings=st, device=a.device, data_scale=10))):
            t = time.time(); o = one(s, rq, seed, layout="random", n_boot=200, **kw)
            row[name] = dict(verdict=o["verdict"], gain=o["gain"]["est"], lo=o["gain"]["lo"], lin=o["linear_energy"]["est"] if o["linear_energy"] else None, wall=time.time() - t)
        T0, resid = distill_to_oracle(s, L, device=a.device)
        o = one(s, rq, seed, st, layout="random", n_boot=200, device=a.device, variants=("oracle_init",), init_maps={"oracle_init": T0})
        row["oracle_init"] = dict(verdict=o["verdict"], gain=o["gain"]["est"], distill_residual=resid, best_update=o["map_best_update"])
        res[key] = row; json.dump(res, open(a.out, "w"), indent=1)
        print(key, {k: (v["verdict"], round(v["gain"], 3)) for k, v in row.items() if k != "layout"}, "resid %.2f" % resid, flush=True)
