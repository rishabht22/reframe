"""Synthetic power study for the D-023/D-024 go/no-go analysis (reframe/experiments/source_gonogo.py), with map fitting.

Sizes follow D-023: 128 fit / 64 validation / 128 test states, 256 estimation + 32 normaliser draws, 3 blocks, D = 28.
The planted structure lives INSIDE the map family: coordinates are taken from the first layer of the pair schedule of map seed 0
(pair (I, J) = (6, 26) rotated by an angle that depends on the conditioning coordinate K = 1; A = 5 carries the linear signal).
    b = sqrt(rl) a_s x_A + sqrt(0.02 rl) x_I + sqrt(rq) u_s z_I + noise,   z_I = cos(th) x_I + sin(th) x_J,   th = sgn_s * th0(x_K)
(1% + 1% linear parts on x_I and x_J are there so that the reward-linear basis U_R can contain I and J; it cannot see a coordinate
without linear energy).  Structures:
  flip    th0 = pi 1[x_K < 0]                   (exact pair rotation by pi: z_I = sign(x_K) x_I; sgn_s = +1, u_s = 1)
  smooth  th0 = (pi/2)(1 - tanh(2 x_K))         (bounded smooth angle, inside the family: alpha = pi tanh(.)); sgn_s = +1, u_s = 1
  varying th0 as smooth, but sgn_s = +-1 (half each) and u_s ~ U(0.5, 1.5): the strength and the sign vary across states, so one
          global map exposes only part (the ideal GLOBAL map is th0, which fully exposes the sgn = +1 states only).
rq is calibrated per structure so that the gain of the IDEAL GLOBAL map (oracle map, through the same analysis, energy measured in the
TRUE planted subspace {A, I, J}) equals the target (0, 0.15, 0.30): this is what `ideal gain` means.  The study itself uses the
ESTIMATED basis U_R and learned maps.  A learned map can exceed the ideal gain only by exposing structure outside that definition.
Commands: calib | tune | power  (see --help).  Long jobs: run through scripts/run_gpu3.py --wait with --device cuda.
"""
import argparse, json, os, time
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np, torch
torch.set_num_threads(1)
from reframe.experiments.source_fit import FitConfig
from reframe.experiments.source_gonogo import decide
from reframe.probes.advantage import normalizer_baseline

I, J, K, A = 6, 26, 1, 5
ALIGNED = (A, I, J, K)      # the layout of the first layer of map seed 0: 'best case' (D-028); the main study draws a random layout


def random_layout(seed, D=28):
    """(A, I, J, K): distinct random coordinates from their own seed stream, independent of the map's pairing (D-028)."""
    return tuple(int(c) for c in np.random.default_rng([seed, 28]).permutation(D)[:4])
TRUE_U = np.eye(28)[:, [A, I, J]]      # the planted subspace: calibration of the ideal gain uses it, the study uses the estimated U_R
STRUCTS = ("flip", "smooth", "varying")
SETTINGS = {                       # "start" = p.8 values; "tuned" is filled in from tune results (see TUNED)
    "start": dict(lam=1e-3, lr=3e-4, hidden=64, group_batch=16, weight_decay=0.0, updates=2000),
}
TUNED = dict(lam=1e-3, lr=3e-4, hidden=64, group_batch=16, weight_decay=0.0, updates=2000, stop_frac=0.25)   # overwritten by --tuned json


def theta0(xk, structure):
    if structure == "flip":
        return np.pi * (xk < 0)
    return (np.pi / 2) * (1 - np.tanh(2 * xk))


OFFSET = 1.0                      # D-034: per-state offset sd of the synthetic returns


def gen_structured(S, n_est, n_norm, rl, rq, rng, structure="flip", D=28, Q=2, ep0=0, layout=ALIGNED, noise_scale=1.0, offset=None, pair_lin=0.01):
    """D-034: returns G = b + o_s with a per-state, per-objective offset o_s ~ N(0, offset^2) shared by the estimation and the normaliser draws of
    the state (offset = 1 makes the squared per-state mean about half of the mean of G^2, as on the real states).  b and v then come from the
    same function as the real data (normalizer_baseline).  offset=0 gives the old synthetic data (up to the normaliser baseline)."""
    offset = OFFSET if offset is None else offset
    A, I, J, K = layout
    a = rng.uniform(0.5, 1.5, (S, 1)); a = a / np.sqrt((a ** 2).mean())
    sg = np.where(rng.random((S, 1)) < 0.5, 1.0, -1.0) if structure == "varying" else np.ones((S, 1))
    u = rng.uniform(0.5, 1.5, (S, 1)) if structure == "varying" else np.ones((S, 1))
    if structure == "varying":
        u = u / np.sqrt((u ** 2).mean())

    def draw(n):
        x = rng.standard_normal((S, n, D))
        th = sg * theta0(x[..., K], structure)
        z = np.cos(th) * x[..., I] + np.sin(th) * x[..., J]
        sd = np.sqrt(np.clip(1 - rl * a ** 2 - 2 * pair_lin * rl - rq * u ** 2, 0.05, None))
        mean = np.sqrt(rl) * a * x[..., A] + np.sqrt(pair_lin * rl) * (x[..., I] + x[..., J]) + np.sqrt(rq) * u * z
        b = mean[..., None] + noise_scale * sd[..., None] * rng.standard_normal((S, n, Q))
        return x, b
    x, b = draw(n_est)
    _, bn = draw(n_norm)
    o = offset * rng.standard_normal((S, 1, Q))
    b, v = normalizer_baseline(np.concatenate([b + o, bn + o], 1), n_est)
    return dict(x=x, b=b, v=v, ep=np.arange(ep0, ep0 + S), block=(np.arange(n_est) * 3) // n_est)


def gen_split(S, n_est, n_norm, rl, gain, rng, D=28, Q=2, ep0=0):
    """LEGACY generator of the first synthetic study (kept because docs/design/checks/shared_quadratic_energy.py imports it):
    b = sqrt(rl) a_s (sqrt .98 x_0 + sqrt .02 x_1) + sqrt(qn) x_20 x_1 + noise."""
    qn = (gain * 0.98 + 0.02) * rl / (2 / np.pi) if gain >= 0 else 0.0
    a = rng.uniform(0.5, 1.5, (S, 1, 1)); a = a / np.sqrt((a ** 2).mean())

    def draw(n):
        x = rng.standard_normal((S, n, D))
        res = np.clip(1 - rl * a ** 2 - qn, 0.05, None)
        b = np.sqrt(rl) * a * (np.sqrt(0.98) * x[..., :1] + np.sqrt(0.02) * x[..., 1:2]) + np.sqrt(qn) * (x[..., 20] * x[..., 1])[..., None] \
            + np.sqrt(res) * rng.standard_normal((S, n, Q))
        return x, b
    x, b = draw(n_est)
    return dict(x=x, b=b, v=(draw(n_norm)[1] ** 2).mean(1), ep=np.arange(ep0, ep0 + S), block=(np.arange(n_est) * 3) // n_est)


class OracleMap:
    """Ideal global map: inverse(x) = pair rotation of (I, J) by th0(x_K) (Gaussian preserving)."""
    def __init__(self, structure, layout=ALIGNED):
        self.s, (self.A, self.I, self.J, self.K) = structure, layout

    def inverse(self, x):
        I, J, K = self.I, self.J, self.K
        th = torch.as_tensor(theta0(x[:, K].numpy(), self.s), dtype=x.dtype)
        y = x.clone(); c, s = torch.cos(th), torch.sin(th)
        y[:, I] = c * x[:, I] + s * x[:, J]; y[:, J] = -s * x[:, I] + c * x[:, J]
        return y


def datasets(structure, rl, rq, seed, layout=ALIGNED, scale=1, noise_scale=1.0, n_est=256, pair_lin=0.01):
    rng = np.random.default_rng(seed)
    kw = dict(layout=layout, noise_scale=noise_scale, pair_lin=pair_lin)
    return (gen_structured(128 * scale, n_est, 32, rl, rq, rng, structure, **kw), gen_structured(64 * scale, n_est, 32, rl, rq, rng, structure, ep0=100000, **kw),
            gen_structured(128, n_est, 32, rl, rq, rng, structure, ep0=200000, **kw))


def one(structure, rq, seed, settings=None, oracle=False, rl=0.04, n_boot=500, device="cpu", log=None, k=8, variants=("identity", "small_random"), exclude_test=None, true_U=False, layout="aligned", data_scale=1, init_maps=None, plant_repeats=0, use_mask=True, noise_scale=1.0, n_est=256, pair_lin=0.01, map_override=None):
    L = random_layout(seed) if layout == "random" else (layout if isinstance(layout, tuple) else ALIGNED)
    fit, val, te = datasets(structure, rl, rq, seed, L, data_scale, noise_scale, n_est, pair_lin)
    te["state_idx"] = np.arange(len(te["ep"]))
    masks = None
    if plant_repeats:      # D-029 test: copy the noise vectors of the first fit draws into test draws (value of b kept) and report the masks
        from reframe.experiments.source_gonogo import first_occurrence_masks
        for r_ in range(plant_repeats):
            te["x"][r_, 0] = fit["x"][r_, 0]
        masks = first_occurrence_masks({"fit": fit["x"], "val": val["x"], "test": te["x"]})["test"]
    st = {n: FitConfig(**c) for n, c in (settings or {"start": SETTINGS["start"]}).items()}
    return decide(fit, val, te, k=k, use_agop=False, seed=seed, n_boot=n_boot, settings=st, variants=variants, exclude_test=exclude_test, U_fixed=np.eye(28)[:, list(L[:3])] if true_U else None, init_maps=init_maps, test_mask=masks if use_mask else None, device=device, log=log,
                  oracle_map=(map_override if map_override is not None else OracleMap(structure, L)) if (oracle or map_override is not None) else None)


def calibrate(structure, target, reps=12, rl=0.04, pair_lin=0.01):
    """Secant search of rq so that the mean realized oracle gain equals ``target``."""
    if target == 0:
        return 0.0
    f = lambda rq: float(np.mean([one(structure, rq, 50000 + r, oracle=True, n_boot=2, true_U=True, layout="random", rl=rl, pair_lin=pair_lin)["gain"]["est"] for r in range(reps)])) - target
    x0, x1 = 0.3 * rl, 0.6 * rl; f0, f1 = f(x0), f(x1)
    for _ in range(6):
        if abs(f1) < 0.005 or f1 == f0:
            break
        x0, f0, x1 = x1, f1, max(1e-4, x1 - f1 * (x1 - x0) / (f1 - f0)); f1 = f(x1)
    return x1


def distill_to_oracle(structure, layout, steps=1500, lr=3e-3, seed=0, hidden=64, shared=True, device="cpu", kind="small_random", U=None):
    """A map of the fitted family trained to reproduce the ideal map's inverse (regression of T^-1(x) on the oracle's z).  Returns
    (map, relative residual).  A residual far from 0 means the family cannot represent the ideal map at this layout."""
    from reframe.experiments.source_fit import make_map
    T = make_map(kind, 28, seed=seed, hidden=hidden, shared=shared, U=U).to(device)
    orc, opt = OracleMap(structure, layout), torch.optim.Adam(T.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed + 5)
    for _ in range(steps):
        x = torch.randn(4096, 28, generator=g).to(device)
        with torch.no_grad():
            tgt = orc.inverse(x.cpu()).to(device)
        loss = ((T.inverse(x) - tgt) ** 2).sum(-1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        x = torch.randn(20000, 28, generator=g).to(device)
        res = float(((T.inverse(x) - orc.inverse(x.cpu()).to(device)) ** 2).sum(-1).mean() / ((x - orc.inverse(x.cpu()).to(device)) ** 2).sum(-1).mean())
    return T.cpu(), res


def classify(v):
    return {"go": "go", "no-go": "no-go", "inconclusive": "inconclusive", "no map selected": "no map"}[v]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["calib", "tune", "power"]); ap.add_argument("--out", required=True)
    ap.add_argument("--calib", default=None, help="calibration json (from `calib`)")
    ap.add_argument("--structs", nargs="+", default=list(STRUCTS)); ap.add_argument("--gains", nargs="+", type=float, default=[0.0, 0.15, 0.30])
    ap.add_argument("--reps", type=int, default=20); ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--settings", default=None, help="json dict name -> FitConfig overrides (tune: one or more; power: start and tuned)")
    ap.add_argument("--device", default="cpu"); ap.add_argument("--data-scale", type=int, default=1); ap.add_argument("--layout", default="random", choices=["random", "aligned"]); ap.add_argument("--per-setting", action="store_true", help="analyse every setting alone (own selection, own key)"); ap.add_argument("--variants", nargs="+", default=["identity", "small_random"])
    a = ap.parse_args()
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    cal = json.load(open(a.calib)) if a.calib and os.path.exists(a.calib) else {}
    save = lambda: json.dump(res, open(a.out, "w"), indent=1)
    if a.cmd == "calib":
        for s in a.structs:
            for g in a.gains:
                if f"{s}/{g}" not in res:
                    res[f"{s}/{g}"] = calibrate(s, g); save(); print(s, g, "rq=%.4f" % res[f"{s}/{g}"], flush=True)
    else:
        settings = json.load(open(a.settings)) if a.settings else {"start": SETTINGS["start"]}
        for s in a.structs:
            for g in a.gains:
                if g == 0 and s != a.structs[0]:
                    continue                                      # the 0% case does not depend on the structure's strength
                key0 = f"{s}/{g}"; rq = cal.get(key0, 0.0 if g == 0 else None)
                if rq is None:
                    raise SystemExit(f"no calibration for {key0}")
                groups = [(f"{key0}/{n}", {n: c}) for n, c in settings.items()] if a.per_setting else [(key0, settings)]
                for key, st_ in groups:
                    rows = res.setdefault(key, [])
                    for r in range(len(rows), a.reps):
                        t = time.time(); curves = {}
                        o = one(s, rq, a.seed0 + 1000 * r + 17, st_, device=a.device, variants=tuple(a.variants), layout=a.layout, data_scale=a.data_scale,
                                log=(lambda name, row: curves.setdefault(name, []).append({k: row[k] for k in ("update", "val_rho", "train_loss") if k in row})))
                        rows.append(dict(verdict=o["verdict"], gain=o["gain"], lin=o["linear_energy"], blocks_positive=o["blocks_positive"],
                                         selected=o["map_variant"], best_update=o["map_best_update"], cand_val=o["variant_val_rho"],
                                         step0_val=o["map_step0"].get("val_rho"), curves=curves, wall=time.time() - t))
                        save(); print(key, r, o["verdict"], o["map_variant"], o["map_best_update"], "gain %.3f" % o["gain"]["est"], "%.0fs" % rows[-1]["wall"], flush=True)
        for key, rows in res.items():
            vs = [classify(x["verdict"]) for x in rows]
            print(key, {k: round(sum(v == k for v in vs) / len(vs), 2) for k in ("go", "no-go", "inconclusive", "no map")}, "n=%d" % len(vs))
