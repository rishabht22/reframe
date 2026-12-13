"""Fit-failure study (D-037 item 4; design in docs/results/fit_failure_study.md).  Synthetic data only.
  python scripts/probe_fitfail.py jobs  --out configs/probes/fitfail_jobs.json        write the job list (cells a to e)
  python scripts/probe_fitfail.py calib                                               write configs/probes/fitfail_calib.json
  python scripts/probe_fitfail.py pool JOBS.json --procs 2 --dir DIR                  run (resumable, one process per dataset, nice 15)
  python scripts/probe_fitfail.py work JOB_JSON --dir DIR
  python scripts/probe_fitfail.py summary DIR                                         table of every cell"""
import argparse, json, os, subprocess, sys, time
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
HERE = Path(__file__).resolve(); REPO = HERE.parents[1]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(HERE.parent))
CALIB = REPO / "configs/probes/fitfail_calib.json"
GATE_CALIB = REPO / "configs/probes/gonogo_calib_d034.json"
STRUCTS = ("flip", "smooth", "varying")
SEED0 = 800000
BASE = dict(lr=3e-4, lam=1e-3, hidden=64, group_batch=16, weight_decay=0.0, updates=2000, eval_every=50, patience=5, shared=True)
SEQ = ["adapted_sequential", "adapted_sequential_rand"]
GAINS_E2 = (0.6, 1.2, 2.4); PAIR_E1 = (0.05, 0.2, 1.0)


def jid(j):
    return f"{j['cell']}__{j['struct']}__{j['rep']}"


def make_jobs():
    J = []
    def add(cell, n, **kw):
        for s in STRUCTS:
            for r in range(n):
                J.append(dict(cell=cell, struct=s, rep=r, **kw))
    for kind in ("small_random", "adapted_parallel", "adapted_sequential"):
        add(f"a1_regress_{kind}", 5, type="regress", kind=kind)
    add("a3_regress_standard_ALIGNED_pairing", 5, type="regress", kind="small_random", layout="aligned")      # control added after the smoke test (see the design file)
    add("a2_start_at_good_noiseless", 5, type="fit", basis="true", noise=0.0, init_from="adapted_sequential")
    add("a2_start_at_good_noisy", 5, type="fit", basis="true", noise=1.0, init_from="adapted_sequential")
    for st in (0, 1, 2):
        add(f"b1_noiseless_x8_start{st}", 4, type="fit", basis="true", noise=0.0, scale=8, start=st)
    add("b2_noiseless_x8_long", 4, type="fit", basis="true", noise=0.0, scale=8, long=True)
    add("c1_noiseless_128x256", 5, type="fit", basis="true", noise=0.0)
    add("c2_noisy_128x256", 5, type="fit", basis="true", noise=1.0)
    add("c3_noisy_1024x256", 5, type="fit", basis="true", noise=1.0, scale=8)
    add("c4_noisy_128x1024", 5, type="fit", basis="true", noise=1.0, n_est=1024)
    add("d1_UR8_noisy_128x256", 5, type="fit", basis="R", k=8, noise=1.0)
    add("d2_UR16_noisy_128x256", 5, type="fit", basis="R", k=16, noise=1.0)
    add("d3_UR8_noiseless_x8", 4, type="fit", basis="R", k=8, noise=0.0, scale=8)
    add("d4_UR16_noiseless_x8", 4, type="fit", basis="R", k=16, noise=0.0, scale=8)
    for pl in PAIR_E1:
        add(f"e1_pair{pl}_UR", 5, type="fit", basis="R", k=8, noise=1.0, pair_lin=pl)
        add(f"e1_pair{pl}_true", 3, type="fit", basis="true", noise=1.0, pair_lin=pl)
    for g in GAINS_E2:
        add(f"e2_gain{g}_UR", 5, type="fit", basis="R", k=8, noise=1.0, gain=g)
        add(f"e2_gain{g}_true", 3, type="fit", basis="true", noise=1.0, gain=g)
    return J


def feature_job_list():
    """a4 (added after the registered cells): direct fit of the planted feature; run after the main pool has finished."""
    return [dict(cell=f"a4_feature_corr_{kind}", struct=s, rep=r, type="regress_feature", kind=kind) for kind in ("small_random", "adapted_parallel", "adapted_sequential")
            for s in STRUCTS for r in range(5)]


def fit_feature(structure, L, kind, steps=1500, lr=3e-3, seed=0, hidden=64):
    """Maximise the squared correlation between the best unit combination of u = U^T T^{-1}(x) (true subspace, 3 coordinates) and the planted
    feature cos(th) x_I + sin(th) x_J.  Returns (map, R^2 on fresh draws, R^2 of the identity map on the same draws)."""
    import numpy as np, torch
    import probe_gonogo_power as pg
    from reframe.experiments.source_fit import make_map
    cols = list(L[:3]); U = np.eye(28)[:, cols]
    T = make_map(kind, 28, seed=seed, hidden=hidden, shared=True, U=U if kind != "small_random" else None)
    orc = pg.OracleMap(structure, L); opt = torch.optim.Adam(T.parameters(), lr=lr); g = torch.Generator().manual_seed(seed + 9)

    def feat(x):
        return orc.inverse(x)[:, L[1]]

    def r2(u, f):
        f = f - f.mean(); u = u - u.mean(0)
        w = torch.linalg.solve(u.T @ u + 1e-6 * torch.eye(u.shape[1]), u.T @ f)
        return (u @ w).pow(2).sum() / f.pow(2).sum()

    for _ in range(steps):
        x = torch.randn(4096, 28, generator=g)
        loss = -r2(T.inverse(x)[:, cols], feat(x)); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        x = torch.randn(20000, 28, generator=torch.Generator().manual_seed(seed + 99)); f = feat(x)
        return T, float(r2(T.inverse(x)[:, cols], f)), float(r2(x[:, cols], f))


def rq_for(j):
    gate = json.load(open(GATE_CALIB)); g = j.get("gain", 0.3); s = j["struct"]
    if g == 0.3 or "gain" not in j:
        return gate[f"{s}/0.3"]
    return json.load(open(CALIB))[f"{s}/{g}"]


def work(j, d):
    import numpy as np, torch
    torch.set_num_threads(1)
    import probe_gonogo_power as pg
    from reframe.experiments.source_fit import FitConfig
    d = Path(d); d.mkdir(parents=True, exist_ok=True); f = d / (jid(j) + ".json")
    if f.exists():
        return
    t = time.time(); seed = SEED0 + 1000 * j["rep"] + 17; L = pg.ALIGNED if j.get("layout") == "aligned" else pg.random_layout(seed)
    rq = rq_for(j); common = dict(layout=("random" if j.get("layout") != "aligned" else tuple(L)), n_boot=200, pair_lin=j.get("pair_lin", 0.01), n_est=j.get("n_est", 256), noise_scale=j.get("noise", 1.0), data_scale=j.get("scale", 1))
    row = dict(job=j, layout=L, rq=rq)
    ideal = pg.one(j["struct"], rq, seed, oracle=True, true_U=True, **common); row["ideal_gain"] = ideal["gain"]["est"]
    Utrue = np.eye(28)[:, list(L[:3])]
    if j["type"] == "regress_feature":
        T, c2, c2_id = fit_feature(j["struct"], L, j["kind"])
        o = pg.one(j["struct"], rq, seed, map_override=T, true_U=True, **common)
        row.update(feature_r2=c2, feature_r2_identity=c2_id, regressed_gain=o["gain"]["est"], verdict=o["verdict"], gain=o["gain"])
    elif j["type"] == "regress":
        T, res = pg.distill_to_oracle(j["struct"], L, kind=j["kind"], U=Utrue if j["kind"] != "small_random" else None)
        o = pg.one(j["struct"], rq, seed, map_override=T, true_U=True, **common)
        row.update(residual=res, regressed_gain=o["gain"]["est"], verdict=o["verdict"], gain=o["gain"])
    else:
        cfg = dict(BASE); kinds = list(SEQ); init = None
        if j.get("long"):
            cfg.update(patience=0, updates=6000)
        if j.get("start"):
            cfg["seed"] = j["start"]
        if j.get("init_from"):
            T, res = pg.distill_to_oracle(j["struct"], L, kind=j["init_from"], U=Utrue); init = {j["init_from"]: T}; kinds = [j["init_from"]]; row["init_residual"] = res
        cfg["kinds"] = kinds
        o = pg.one(j["struct"], rq, seed, {"cell": cfg}, true_U=(j["basis"] == "true"), k=j.get("k", 8), init_maps=init, **common)
        row.update(verdict=o["verdict"], gain=o["gain"], linear_energy=o["linear_energy"], selected=o["map_variant"], best_update=o["map_best_update"],
                   map_val_rho=o.get("map_val_rho"), lin_val_rho=o.get("linear_candidates_val_rho", {}).get(o.get("linear_basis")), cand_val=o["variant_val_rho"],
                   no_map_selected=o.get("no_map_selected"), step0=o["map_step0"].get("val_rho"))
    row["wall"] = time.time() - t
    tmp = f.with_suffix(".tmp"); tmp.write_text(json.dumps(row, indent=1, default=float)); tmp.rename(f)
    print("done", f.name, "ideal %.3f" % row["ideal_gain"], "gain %.3f" % row["gain"]["est"], "%.0fs" % row["wall"], flush=True)


def pool(jobs_file, d, procs):
    jobs = json.load(open(jobs_file)); d = Path(d)
    todo = [j for j in jobs if not (d / (jid(j) + ".json")).exists()]
    print(f"{len(jobs)} jobs, {len(todo)} to run, {procs} processes, nice 15", flush=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"); run = []
    while todo or run:
        run = [(p, j) for p, j in run if p.poll() is None]
        while todo and len(run) < procs:
            j = todo.pop(0)
            run.append((subprocess.Popen(["nice", "-n", "15", sys.executable, str(HERE), "work", json.dumps(j), "--dir", str(d)], env=env), j))
        time.sleep(3)


def calib():
    import probe_gonogo_power as pg
    out = {}
    for s in STRUCTS:
        for g in GAINS_E2:
            out[f"{s}/{g}"] = pg.calibrate(s, g); print(s, g, out[f"{s}/{g}"], flush=True)
    CALIB.write_text(json.dumps(out, indent=1))


def summary(d):
    import glob
    import numpy as np
    rows = [json.load(open(f)) for f in sorted(glob.glob(str(Path(d) / "*.json")))]
    cells = {}
    for r in rows:
        cells.setdefault((r["job"]["cell"], r["job"]["struct"]), []).append(r)
    print("cell | structure | n | ideal gain | fitted gain (no map = 0) | share of ideal | verdicts | mean best update")
    for (c, s), rr in sorted(cells.items()):
        ideal = np.mean([r["ideal_gain"] for r in rr])
        g = [r["gain"]["est"] if not r.get("no_map_selected") else 0.0 for r in rr] if rr[0]["job"]["type"] == "fit" else [r["regressed_gain"] for r in rr]
        extra = f" | feature R2 {np.mean([r['feature_r2'] for r in rr]):.3f} (identity {np.mean([r['feature_r2_identity'] for r in rr]):.3f})" if rr[0]["job"]["type"] == "regress_feature" else ""
        v = {}
        for r in rr:
            v[r["verdict"]] = v.get(r["verdict"], 0) + 1
        bu = np.mean([r["best_update"] for r in rr]) if rr[0]["job"]["type"] == "fit" else float("nan")
        print(f"{c} | {s} | {len(rr)} | {ideal:.3f} | {np.mean(g):.3f} | {np.mean(g) / ideal:.2f} | {v} | {bu:.0f}{extra}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["jobs", "calib", "pool", "pool_feature", "work", "summary"]); ap.add_argument("arg", nargs="?")
    ap.add_argument("--out"); ap.add_argument("--dir"); ap.add_argument("--procs", type=int, default=2)
    a = ap.parse_args()
    if a.cmd == "jobs":
        J = make_jobs(); Path(a.out).write_text(json.dumps(J, indent=0)); print(len(J), "jobs")
    elif a.cmd == "calib":
        calib()
    elif a.cmd == "pool_feature":
        Path(a.out).write_text(json.dumps(feature_job_list())); print(len(feature_job_list()), "jobs")
    elif a.cmd == "pool":
        pool(a.arg, a.dir, a.procs)
    elif a.cmd == "work":
        work(json.loads(a.arg), a.dir)
    else:
        summary(a.arg)
