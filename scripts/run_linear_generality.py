#!/usr/bin/env python3
"""Resumable driver of the linear-generality RL runs (D-037 item 3, D-038): full mean, PSS-style, reward-linear and random bases,
three new seeds, on one policy per invocation, plain success (`success_original`), 100,000 steps, kl_mode target, seeding version 2,
8 workers at nice 10.  Predictions: docs/results/linear_generality.md (written before any run).

  run_linear_generality.py --policy can_e8000    --u-pss P.npy --u-reward-linear R.npy [--u-random-dir DIR]
  run_linear_generality.py --policy square_e3000 --u-pss P.npy --u-reward-linear R.npy [--u-random-dir DIR]

The bases come from the probe agent and are given as paths (hashed in every run manifest).  Random bases are read from
DIR/U_rand_s{seed}.npy when --u-random-dir is given, otherwise generated here (Haar, numpy seed 3000 + seed, saved next to the
run directories, never overwritten).  Phase 1 creates every run with --max-updates 0 (initial evaluation only) and checks, episode by
episode, that the three linear methods equal full mean (zero shift => identical behaviour); any difference stops the driver (exit
code 3) before training.  Phase 2 trains seed by seed, all methods of a seed in turn.  Finished runs are skipped.  --init-only stops
after phase 1.
"""
import argparse, json, os, subprocess, sys, time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from reframe.geometry.bases import random_k_basis

RUNS = Path("/ICONAS/users/rishabh/reframe/runs/adapt")
LOGS = Path("/ICONAS/users/rishabh/reframe/logs/adapt")
PY = "/home/rishabh/.conda/envs/reframe/bin/python"
POLICIES = {"can_e8000": ("can_dppo_e8000", (20, 21, 22)), "square_e3000": ("square_dsrl_td100_e3000", (30, 31, 32))}
METHODS = ("full_mean", "pss", "reward_linear", "random")
KEYS = ("episode", "seed", "success", "ret", "length", "decisions")


def initial(d):
    return [r for r in map(json.loads, open(d / "eval_episodes.jsonl")) if r["eval_label"] == "initial"]


def same(a, b):
    return len(a) == len(b) == 50 and all(
        all(x[k] == y[k] for k in KEYS) and x["prior_kl_mean"] == y["prior_kl_mean"] == 0.0
        for x, y in zip(a, b)
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True, choices=sorted(POLICIES))
    ap.add_argument("--u-pss", required=True); ap.add_argument("--u-reward-linear", required=True)
    ap.add_argument("--u-random-dir", default=None); ap.add_argument("--init-only", action="store_true")
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--budget", type=int, default=100000)
    a = ap.parse_args()
    ckpt, seeds = POLICIES[a.policy]
    name = lambda m, s: f"lg_{a.policy}_{m}_s{s}_{a.budget // 1000}k"
    LOGS.mkdir(parents=True, exist_ok=True)
    k = np.load(a.u_pss).shape[1]
    assert np.load(a.u_reward_linear).shape == np.load(a.u_pss).shape, "the two informed bases must have the same shape"
    rdir = Path(a.u_random_dir) if a.u_random_dir else RUNS / "bases" / f"generality_{a.policy}"
    if not a.u_random_dir:
        rdir.mkdir(parents=True, exist_ok=True)
    for s in seeds:
        p = rdir / f"U_rand_s{s}.npy"
        expected = random_k_basis(28, k, 3000 + s).numpy()
        if not p.exists() and not a.u_random_dir:
            np.save(p, expected)
        if not p.is_file() or not np.array_equal(np.load(p), expected):
            sys.exit(f"{p} must contain the registered random frame for seed {s}")
    U = {"pss": a.u_pss, "reward_linear": a.u_reward_linear}
    path = lambda m, s: {} if m == "full_mean" else dict(U_path=(U[m] if m in U else rdir / f"U_rand_s{s}.npy"))

    def run(m, s, extra):
        cmd = [PY, str(REPO / "scripts/train_target.py"), "run", "--ckpt", ckpt, "--seed", str(s), "--name", name(m, s), "--workers", str(a.workers),
               "--nice", str(max(0, 10 - os.nice(0))), "--set", "torch_threads=1",
               "--set", f"budget_steps={a.budget}", "--set", f"method={m}"]
        for kk, v in path(m, s).items():
            cmd += ["--set", f"{kk}={v}"]
        with open(LOGS / f"{name(m, s)}.log", "a") as f:
            r = subprocess.run(cmd + extra, stdout=f, stderr=subprocess.STDOUT, cwd=REPO)
        if r.returncode:
            sys.exit(f"{name(m, s)} failed with code {r.returncode}")

    print("start", time.ctime(), a.policy, ckpt, "k =", k, flush=True)
    bad = []
    for s in seeds:
        for m in METHODS:
            if not (RUNS / name(m, s)).exists():
                run(m, s, ["--max-updates", "0"])
        ref = initial(RUNS / name("full_mean", s))
        for m in METHODS[1:]:
            ok = same(initial(RUNS / name(m, s)), ref)
            print(f"initial evaluation {m} s{s} vs full mean: {'IDENTICAL' if ok else 'DIFFERENT'} (start success {sum(r['success'] for r in ref)}/{len(ref)})", flush=True)
            if not ok:
                bad.append((m, s))
    if bad:
        print("STOP: identity checks failed:", bad, flush=True)
        sys.exit(3)
    if a.init_only:
        print("init only: done", time.ctime(), flush=True)
        return
    for s in seeds:
        for m in METHODS:
            if (RUNS / name(m, s) / "done.json").exists():
                continue
            print("training", name(m, s), time.ctime(), flush=True)
            run(m, s, ["--resume"])
    print("all done", time.ctime(), flush=True)


if __name__ == "__main__":
    main()
