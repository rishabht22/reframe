"""Synthetic power study for the D-023 go/no-go analysis (reframe/experiments/source_gonogo.py), WITH map fitting.

Planted structure (per state s, objective q; v = 1 after normalisation):
    b = sqrt(rl) a_s (sqrt(.98) x_0 + sqrt(.02) x_1) + sqrt(qn) x_20 x_1 + sqrt(1 - rl a_s^2 - qn) eps,        x ~ N(0, I_28)
The linear energy of the best basis is rl (state-mean).  The pair rotation of (x_1, x_2) by pi when x_20 < 0 maps x_20 x_1 to
|x_20| x_1' and exposes 2/pi of the quadratic part qn as first-order energy, so the net relative gain of the ideal map is
(2/pi qn - 0.02 rl)/(0.98 rl) (x_1 carries 2% of the linear energy so that U_R includes it; the flip removes that part); qn is set so that this equals the planted gain (0, 0.15, 0.30).  The learned map must find this itself.
Sizes follow D-023: 128 fit / 64 validation / 128 test states, 256 estimation + 32 normaliser draws, 3 blocks.
Usage: python scripts/probe_gonogo_power.py --reps 20 --rl 0.04 --out <json>
"""
import argparse, json, os, time
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np, torch
torch.set_num_threads(1)
from reframe.experiments.source_fit import FitConfig
from reframe.experiments.source_gonogo import decide


def gen_split(S, n_est, n_norm, rl, gain, rng, D=28, Q=2, ep0=0):
    qn = (gain * 0.98 + 0.02) * rl / (2 / np.pi) if gain >= 0 else 0.0   # net of the 2% of linear energy on x_1 that the map flips away
    a = rng.uniform(0.5, 1.5, (S, 1, 1)); a = a / np.sqrt((a ** 2).mean())
    def draw(n):
        x = rng.standard_normal((S, n, D))
        res = np.clip(1 - rl * a ** 2 - qn, 0.05, None)
        noise = np.sqrt(res) * rng.standard_normal((S, n, Q))
        b = np.sqrt(rl) * a * (np.sqrt(0.98) * x[..., :1] + np.sqrt(0.02) * x[..., 1:2]) + np.sqrt(qn) * (x[..., 20] * x[..., 1])[..., None] * np.ones(Q) + noise
        return x, b
    x, b = draw(n_est)
    _, bn = draw(n_norm)
    v = (bn ** 2).mean(1)
    return dict(x=x, b=b, v=v, ep=np.arange(ep0, ep0 + S), block=(np.arange(n_est) * 3) // n_est)


class OracleMap:
    """The planted ideal map: rotate (x_1, x_2) by pi when x_20 < 0 (Gaussian preserving, self-inverse)."""
    def inverse(self, x):
        y = x.clone(); m = (x[:, 20] < 0).to(x.dtype) * -2 + 1
        y[:, 1] = x[:, 1] * m; y[:, 2] = x[:, 2] * m
        return y


def one(rl, gain, seed, updates, oracle=False):
    rng = np.random.default_rng(seed)
    fit = gen_split(128, 256, 32, rl, gain, rng); val = gen_split(64, 256, 32, rl, gain, rng, ep0=1000); te = gen_split(128, 256, 32, rl, gain, rng, ep0=2000)
    r = decide(fit, val, te, FitConfig(updates=updates), k=8, use_agop=False, seed=seed, n_boot=500, oracle_map=OracleMap() if oracle else None)
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=20); ap.add_argument("--rl", type=float, default=0.04)
    ap.add_argument("--gains", type=float, nargs="+", default=[0.0, 0.15, 0.30]); ap.add_argument("--updates", type=int, default=2000)
    ap.add_argument("--oracle", action="store_true"); ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for g in a.gains:
        rows = res.setdefault(str(g), [])
        for r in range(len(rows), a.reps):
            t = time.time(); o = one(a.rl, g, a.seed + 1000 * r + int(100 * g), a.updates, a.oracle)
            rows.append(dict(verdict=o["verdict"], gain=o["gain"], lin=o["linear_energy"], blocks_positive=o["blocks_positive"],
                             variant=o["map_variant"], best_update=o["map_best_update"], wall=time.time() - t))
            json.dump(res, open(a.out, "w"), indent=1)
            print(g, r, rows[-1]["verdict"], "gain %.3f [%.3f, %.3f]" % (o["gain"]["est"], o["gain"]["lo"], o["gain"]["hi"]), "%.0fs" % rows[-1]["wall"], flush=True)
    for g, rows in res.items():
        vs = [x["verdict"] for x in rows]
        print("planted", g, {k: sum(v == k for v in vs) / len(vs) for k in ("go", "no-go", "inconclusive")}, "n=%d" % len(vs))
