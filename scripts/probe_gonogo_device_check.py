"""CPU vs GPU check of the map fit on ONE synthetic dataset (D-027): same selected checkpoint (+-1 evaluation) and energy within tolerance.
Usage: python scripts/probe_gonogo_device_check.py --device cpu|cuda --out x.json   (GPU: REFRAME_GPU=2 scripts/run_gpu3.py --wait ...)"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, torch
from probe_gonogo_power import datasets, one
ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cpu"); ap.add_argument("--out", required=True)
ap.add_argument("--structure", default="flip"); ap.add_argument("--rq", type=float, default=0.026); ap.add_argument("--updates", type=int, default=400)
a = ap.parse_args()
st = {"start": dict(lr=1e-3, lam=1e-3, hidden=64, group_batch=16, updates=a.updates, eval_every=50, patience=0)}
t = time.time(); curves = {}
o = one(a.structure, a.rq, 17, st, variants=("identity",), device=a.device, n_boot=2, log=lambda n, r: curves.setdefault(n, []).append((r["update"], r["val_rho"])))
json.dump(dict(device=a.device, wall=time.time() - t, best_update=o["map_best_update"], best_val=o["map_val_rho"], step0=o["map_step0"]["val_rho"],
               curve=curves, gain=o["gain"]), open(a.out, "w"), indent=1)
print(a.device, "wall %.0fs" % (time.time() - t), "best_update", o["map_best_update"], "val %.5f" % o["map_val_rho"], flush=True)
