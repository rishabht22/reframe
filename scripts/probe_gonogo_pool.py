"""One process per dataset for the synthetic gate study (CPU, one thread each).  Resumable: a dataset whose result file exists is skipped.
  worker:  python scripts/probe_gonogo_pool.py work KIND --dir D --struct S [--gain G] [--rep R] [--setting NAME] ...
  pool:    python scripts/probe_gonogo_pool.py pool JOBS.json --procs 5       (JOBS.json: list of argument lists for `work`)
KIND: calib | nl | tune | power.   Result file: D/<kind>__<struct>__<gain>__<setting>__<rep>.json  (rows have the same fields as probe_gonogo_power)."""
import argparse, json, os, subprocess, sys, time
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(__file__))
HERE = Path(__file__).resolve()


def work(a):
    import numpy as np, torch
    torch.set_num_threads(1)
    import probe_gonogo_power as pg
    d = Path(a.dir); d.mkdir(parents=True, exist_ok=True)
    name = f"{a.kind}__{a.struct}__{a.gain}__{a.setting or 'x'}__{a.rep}.json"
    f = d / name
    if f.exists():
        return
    t = time.time(); cal = json.load(open(a.calib)) if a.calib else {}
    variants = tuple(a.variants)
    # a setting may carry its own list of map kinds (`kinds`); JSON lists become tuples in FitConfig
    if a.kind == "calib":
        row = dict(rq=pg.calibrate(a.struct, a.gain))
    else:
        rq = 0.0 if a.gain == 0 else cal[f"{a.struct}/{a.gain}"]
        seed = a.seed0 + 1000 * a.rep + 17
        sets = json.load(open(a.settings)) if a.settings else {"start": pg.SETTINGS["start"]}
        if a.kind == "nl":
            L = pg.random_layout(seed); row = {"layout": L}; st = {a.setting: sets[a.setting]}
            for n, kw in (("noiseless_estU", dict()), ("noiseless_trueU", dict(true_U=True))):
                t1 = time.time(); o = pg.one(a.struct, rq, seed, st, layout="random", n_boot=200, noise_scale=0.0, variants=variants, **kw)
                row[n] = dict(gain=o["gain"]["est"], verdict=o["verdict"], best_update=o["map_best_update"], sel=o["map_variant"], wall=time.time() - t1,
                              gain_ci=[o["gain"]["lo"], o["gain"]["hi"]])
            o = pg.one(a.struct, rq, seed, layout="random", n_boot=200, noise_scale=0.0, oracle=True, true_U=True); row["oracle_noiseless_trueU"] = dict(gain=o["gain"]["est"])
        else:
            names = [a.setting] if a.setting and a.kind == "tune" else list(sets)
            st = {n: sets[n] for n in names}; curves = {}
            o = pg.one(a.struct, rq, seed, st, layout="random", variants=variants,
                       log=(lambda name_, r_: curves.setdefault(name_, []).append({k: r_[k] for k in ("update", "val_rho", "train_loss") if k in r_})))
            row = dict(verdict=o["verdict"], reported_verdict=o.get("reported_verdict"), gain=o["gain"], lin=o["linear_energy"], pooled=o.get("pooled"),
                       blocks_positive=o["blocks_positive"], selected=o["map_variant"], best_update=o["map_best_update"], cand_val=o["variant_val_rho"],
                       linear_basis=o.get("linear_basis"), map_val_rho=o.get("map_val_rho"), lin_val_rho=o.get("linear_candidates_val_rho", {}).get(o.get("linear_basis")), no_map_selected=o.get("no_map_selected"), step0_val=o["map_step0"].get("val_rho"), curves=curves)
    row.update(kind=a.kind, struct=a.struct, gain_target=a.gain, setting=a.setting, rep=a.rep, seed=a.seed0 + 1000 * a.rep + 17, wall=time.time() - t)
    tmp = f.with_suffix(".tmp"); tmp.write_text(json.dumps(row, indent=1, default=float)); tmp.rename(f)
    print("done", name, row.get("verdict", ""), "%.0fs" % row["wall"], flush=True)


def pool(a):
    jobs = json.load(open(a.jobs)); running = []; t0 = time.time(); n_done = 0
    def result_exists(args):
        p = parse(["work"] + args)
        return (Path(p.dir) / f"{p.kind}__{p.struct}__{p.gain}__{p.setting or 'x'}__{p.rep}.json").exists()
    todo = [j for j in jobs if not result_exists(j)]
    print(f"{len(jobs)} jobs, {len(jobs) - len(todo)} already done, {len(todo)} to run with {a.procs} processes", flush=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    while todo or running:
        running = [(p, j) for p, j in running if p.poll() is None or (print("finished", " ".join(map(str, j[-8:])), "rc", p.returncode, "t=%.0fs" % (time.time() - t0), flush=True) and False)]
        while todo and len(running) < a.procs:
            j = todo.pop(0)
            running.append((subprocess.Popen(["nice", "-n", "10", sys.executable, str(HERE), "work"] + j, env=env), j))
        time.sleep(3)


def parse(argv):
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["work", "pool"])
    ap.add_argument("kind", nargs="?", choices=["calib", "nl", "tune", "power"]); ap.add_argument("--dir"); ap.add_argument("--struct"); ap.add_argument("--gain", type=float, default=0.0)
    ap.add_argument("--rep", type=int, default=0); ap.add_argument("--setting"); ap.add_argument("--settings"); ap.add_argument("--calib"); ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--variants", nargs="+", default=["identity", "small_random"])
    return ap.parse_args(argv)


if __name__ == "__main__":
    if sys.argv[1] == "pool":
        ap = argparse.ArgumentParser(); ap.add_argument("mode"); ap.add_argument("jobs"); ap.add_argument("--procs", type=int, default=5)
        pool(ap.parse_args())
    else:
        work(parse(sys.argv[1:]))
