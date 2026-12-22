#!/usr/bin/env python3
"""Run an experiment matrix: methods x seeds, a few processes at a time, resumable.

  python scripts/run_matrix.py --config configs/redesign/<name>.json [--workers 4] [--status]

Config: {"name", "train": {TrainConfig fields}, "methods": {method: {overrides}}, "seeds": [...]}.  Runs are ordered seed by
seed, so an interrupted matrix has complete seeds.  Working files go to artifacts/runs/steer/<name>/<method>_s<seed>; when a
run ends, its summary and manifest are written to results/<name>/ for committing.  Start the same command again to resume.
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
            yield f"{m}_s{seed}", {**cfg["train"], **over, "method": m, "seed": seed}


def child(train, run_dir, export):
    import torch
    torch.set_num_threads(1)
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
    ap.add_argument("--config"); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--status", action="store_true")
    ap.add_argument("--child", nargs=3, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.child:
        return child(json.loads(a.child[0]), a.child[1], a.child[2])
    cfg = json.loads(Path(a.config).read_text())
    root, out = RUNS_ROOT / "steer" / cfg["name"], REPO / "results" / cfg["name"]
    todo = [(n, t) for n, t in jobs(cfg) if not (out / f"{n}.json").exists()]
    if a.status:
        for n, t in jobs(cfg):
            f, e = out / f"{n}.json", root / n / "evals.jsonl"
            ev = [json.loads(x) for x in e.read_text().splitlines()] if e.exists() else []
            print(f"{n:28s} {'done' if f.exists() else 'open':5s}", " ".join(f"{r['steps'] // 1000}k:{r['success']:.2f}" for r in ev))
        return
    root.mkdir(parents=True, exist_ok=True)
    running, failed = {}, []
    while todo or running:
        while todo and len(running) < a.workers:
            n, t = todo.pop(0)
            log = open(root / f"{n}.log", "a")
            running[n] = subprocess.Popen(["nice", "-n", "5", sys.executable, __file__, "--child", json.dumps(t), str(root / n), str(out / f"{n}.json")],
                                          stdout=log, stderr=subprocess.STDOUT)
        time.sleep(1)
        for n, p in list(running.items()):
            if p.poll() is not None:
                del running[n]
                ok = p.returncode == 0
                if not ok:
                    failed.append(n)
                s = json.loads((out / f"{n}.json").read_text())["summary"] if ok else {}
                print(time.strftime("%H:%M:%S"), n, f"done auc {s['success_auc']:.3f} final {s['final_success']:.2f}" if ok else f"FAILED, see {root / n}.log", flush=True)
    sys.exit(f"failed: {failed}" if failed else 0)


if __name__ == "__main__":
    main()
