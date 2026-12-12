#!/usr/bin/env python3
"""Train one target-adaptation run (mean-shift PPO on a frozen generator).

  train_target.py run --ckpt can_dppo_e5000 --seed 0 --name can_full_s0 [--config configs/rl/default.yaml]
                      [--set budget_steps=100000 --set ppo.epochs=4] [--device cpu|cuda] [--resume] [--nice 10]
  train_target.py summarize RUN_DIR [RUN_DIR ...]

GPU use only through:  scripts/run_gpu3.py [--wait] python scripts/train_target.py run --device cuda ...
Run directories live under /ICONAS/users/rishabh/reframe/runs/adapt/<name>; an existing directory is never
overwritten (use --resume to continue an interrupted run).
"""
import argparse, json, os, sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def cmd_run(a):
    if a.nice:
        os.nice(a.nice)
    from reframe.experiments.adapt import AdaptRun, RUNS_ROOT, load_config
    cfg = load_config(a.config, [f"ckpt={a.ckpt}", f"seed={a.seed}", f"device={a.device}", *( [f"n_envs={a.workers}"] if a.workers else []),
                                 *(["backend=serial"] if a.serial else []), *a.set])
    run_dir = Path(a.out_root) / a.name
    run = AdaptRun(cfg, run_dir, resume=a.resume, log=lambda m: print(m, flush=True))
    print(json.dumps(run.run(max_updates=a.max_updates)))


def cmd_summarize(a):
    from reframe.experiments.stats import load_eval_curve, normalized_auc
    for d in a.dirs:
        c = load_eval_curve(d)
        tl = [json.loads(l) for l in Path(d, "train_log.jsonl").read_text().splitlines()]
        print(f"== {d}")
        for s, r, w, n in zip(c["steps"], c["rate"], c["wilson95"], c["n"]):
            print(f"  eval step {s:7d}  success {r:.3f}  [{w[0]:.3f},{w[1]:.3f}]  n={n}")
        for r in tl:
            print(f"  upd {r['update']:3d} steps {r['steps']:7d} kl {r['kl_update']:.4f} prior_kl {r['prior_kl_new']:.4f} "
                  f"|mu| {r['mu_norm_new']:.3f} train_succ {r['train_ep_success']}")


if __name__ == "__main__":
    from reframe.experiments.adapt import RUNS_ROOT
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--ckpt", required=True); r.add_argument("--seed", type=int, default=0); r.add_argument("--name", required=True)
    r.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "configs/rl/default.yaml"))
    r.add_argument("--set", action="append", default=[]); r.add_argument("--device", default="cpu")
    r.add_argument("--workers", type=int, default=0, help="simulator slots (n_envs); must divide decisions_per_update")
    r.add_argument("--serial", action="store_true"); r.add_argument("--resume", action="store_true")
    r.add_argument("--nice", type=int, default=0); r.add_argument("--max-updates", type=int, default=None)
    r.add_argument("--out-root", default=str(RUNS_ROOT))
    s = sp.add_parser("summarize"); s.add_argument("dirs", nargs="+")
    a = ap.parse_args()
    {"run": cmd_run, "summarize": cmd_summarize}[a.cmd](a)
