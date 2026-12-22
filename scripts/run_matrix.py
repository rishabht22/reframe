#!/usr/bin/env python3
"""Run an experiment matrix: methods x seeds, a few processes at a time, resumable.

  python scripts/run_matrix.py --config configs/redesign/<name>.json [more configs] [--workers 4] [--status]

Config: {"name", "train": {TrainConfig fields}, "methods": {method: {overrides}}, "seeds": [...]}.  Runs are ordered seed by
seed, so an interrupted matrix has complete seeds; a method may name fewer "seeds" of its own.  Working files go to artifacts/runs/steer/<name>/<method>_s<seed>; when a
run ends, its summary and manifest are written to results/<name>/ for committing.  Start the same command again to resume.
With "learner": "ppo" the fields of "train" are those of AdaptConfig, and "basis" names an interface of the folder "interfaces"
("raw_k4"; null = all noise directions).
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from reframe.paths import RUNS_ROOT  # noqa: E402


def jobs(cfg):
    for seed in cfg["seeds"]:
        for m, over in cfg["methods"].items():
            over = dict(over)
            if seed not in over.pop("seeds", cfg["seeds"]):
                continue
            if over.get("learner") == "ticket":                # constant-noise search: no networks, no learner settings
                c = cfg["train"]
                yield f"{m}_s{seed}", dict(learner="ticket", ckpt=c["ckpt"], seed=seed, reward_id=c["reward_id"], job_role=c["job_role"],
                                           budget_steps=c["budget_steps"], eval_episodes=c["final_eval_episodes"], ddim_steps=c["ddim_steps"])
                continue
            t = {**cfg["train"], **over, "method": m, "seed": seed}
            if cfg.get("learner") == "ppo":
                t |= {"learner": "ppo", "interfaces": cfg["interfaces"], "ppo": {**cfg["train"]["ppo"], **over.get("ppo", {})}}
            yield f"{m}_s{seed}", t


def child_ppo(train, run_dir):
    from reframe.paths import ROOT
    from reframe.phase.interface import SteeringInterface
    from reframe.phase.ppo_run import fixed_basis, residual_basis_file, run_ppo
    train.pop("learner")
    folder, basis = train.pop("interfaces"), train.pop("basis")
    if train.get("residual_scale"):
        train["U_path"] = residual_basis_file(ROOT / "bases" / "residual.npy")
    elif basis:
        train["U_path"] = fixed_basis(ROOT / "interfaces" / folder / f"{basis}.npz", ROOT / "bases" / folder / f"{basis}.npy")
    s, m = run_ppo(train, run_dir, SteeringInterface.load(ROOT / "interfaces" / folder / "full_k28.npz").rule)
    m["config"]["U_path"] = m["steering"]["U_file"] = f"interfaces/{folder}/{basis}.npz" if basis else "residual actions" if train.get("residual_scale") else "identity"
    return s, m


def child_ticket(train, export):
    import time as _t
    from reframe.experiments.adapt import code_state
    from reframe.phase.ticket import ticket_run
    train.pop("learner")
    t0, code = _t.time(), code_state()
    s = ticket_run(**train)
    s["wall_seconds"] = _t.time() - t0
    Path(export).parent.mkdir(parents=True, exist_ok=True)
    Path(export).write_text(json.dumps(dict(summary=s, manifest=dict(code=code, config=train)), indent=1))


def child(train, run_dir, export):
    import torch
    torch.set_num_threads(1)
    if train.get("learner") == "ticket":
        return child_ticket(train, export)
    if train.get("learner") == "ppo":
        s, m = child_ppo(train, run_dir)
    else:
        from reframe.paths import ROOT
        from reframe.phase.train import SteeringRun, TrainConfig
        train["interface"] = str(ROOT / "interfaces" / train["interface"])
        s = SteeringRun(TrainConfig(**train), run_dir).run()
        m = json.loads((Path(run_dir) / "manifest.json").read_text())
        for d in (s["config"], m["config"]):
            d["interface"] = str(Path(d["interface"]).relative_to(ROOT))
    for k in ("checkpoint", "normalization"):
        m["generator"][k] = Path(m["generator"][k]).name
    Path(export).parent.mkdir(parents=True, exist_ok=True)
    Path(export).write_text(json.dumps(dict(summary=s, manifest=m), indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", nargs="+"); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--status", action="store_true")
    ap.add_argument("--child", nargs=3, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.child:
        return child(json.loads(a.child[0]), a.child[1], a.child[2])
    cfgs = [json.loads(Path(c).read_text()) for c in a.config]
    plan = [(cfg, n, t) for cfg in cfgs for n, t in jobs(cfg)]
    work, out = (lambda cfg, n: RUNS_ROOT / "steer" / cfg["name"] / n), (lambda cfg, n: REPO / "results" / cfg["name"] / f"{n}.json")
    if a.status:
        for cfg, n, t in plan:
            e = work(cfg, n) / ("eval_summary.jsonl" if cfg.get("learner") == "ppo" else "evals.jsonl")
            ev = [json.loads(x) for x in e.read_text().splitlines()] if e.exists() else []
            print(f"{cfg['name']:26s} {n:22s} {'done' if out(cfg, n).exists() else 'open':5s}",
                  " ".join(f"{r.get('train_steps', r.get('steps')) // 1000}k:{r.get('rate', r.get('success')):.2f}" for r in ev))
        return
    todo, running, failed = [j for j in plan if not out(*j[:2]).exists()], {}, []
    while todo or running:
        while todo and len(running) < a.workers:
            cfg, n, t = todo.pop(0)
            run = work(cfg, n)
            run.parent.mkdir(parents=True, exist_ok=True)
            p = subprocess.Popen(["nice", "-n", "5", sys.executable, __file__, "--child", json.dumps(t), str(run), str(out(cfg, n))],
                                 stdout=open(f"{run}.log", "a"), stderr=subprocess.STDOUT)
            running[p] = (cfg, n)
        time.sleep(1)
        for p, (cfg, n) in list(running.items()):
            if p.poll() is not None:
                del running[p]
                ok = p.returncode == 0
                failed += [] if ok else [n]
                s = json.loads(out(cfg, n).read_text())["summary"] if ok else {}
                print(time.strftime("%H:%M:%S"), cfg["name"], n, f"done auc {s.get('success_auc', float('nan')):.3f} final {s['final_success']:.2f}"
                      + (f" objective {s['final_objective']:.2f}" if "final_objective" in s else "") if ok else f"FAILED, see {work(cfg, n)}.log", flush=True)
    sys.exit(f"failed: {failed}" if failed else 0)

if __name__ == "__main__":
    main()
