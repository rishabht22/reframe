#!/usr/bin/env python3
"""Resumable driver of the linear-baseline RL pilot (D-032): reward-linear, PSS-style and random k=8, seeds 0-2.

Phase 1 creates every run with --max-updates 0 (the initial evaluation only) and checks, episode by episode, that it equals
the initial evaluation of the finished full-mean run with the same seed: at zero mean shift every method must act
identically.  Any difference stops the driver (exit code 3) before any training.  Phase 2 resumes the runs one after
another until done.  Finished runs are skipped, so the driver can simply be started again after an interruption.
"""
import json, os, subprocess, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RUNS = Path("/ICONAS/users/rishabh/reframe/runs/adapt")
LOGS = Path("/ICONAS/users/rishabh/reframe/logs/adapt")
BASES = RUNS / "bases/can_e5000_v1"
METHODS = {"reward_linear": lambda s: BASES / "U_R.npy", "pss": lambda s: BASES / "U_pss.npy", "random": lambda s: BASES / f"U_rand_s{s}.npy"}
SEEDS = (0, 1, 2)
PY = "/home/rishabh/.conda/envs/reframe/bin/python"


def name(m, s): return f"lin_can_{m}_s{s}_100k"


def run(m, s, extra):
    cmd = [PY, str(REPO / "scripts/train_target.py"), "run", "--ckpt", "can_dppo_e5000", "--seed", str(s), "--name", name(m, s),
           "--workers", "8", "--set", "budget_steps=100000", "--set", f"method={m}", "--set", f"U_path={METHODS[m](s)}", *extra]
    with open(LOGS / f"{name(m, s)}.log", "a") as f:
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=REPO)
    if r.returncode:
        sys.exit(f"{name(m, s)} failed with code {r.returncode}")


def initial(d):
    return [json.loads(l) for l in open(d / "eval_episodes.jsonl") if json.loads(l)["eval_label"] == "initial"]


def check_initial(m, s):
    a, b = initial(RUNS / name(m, s)), initial(RUNS / f"ppo_can_full_s{s}_100k")
    keys = ("episode", "seed", "success", "ret", "length", "decisions")
    ok = len(a) == len(b) and all(all(x[k] == y[k] for k in keys) and x["prior_kl_mean"] == 0.0 for x, y in zip(a, b))
    print(f"initial evaluation {m} s{s} vs full mean: {'IDENTICAL' if ok else 'DIFFERENT'} ({len(a)} episodes)", flush=True)
    return ok


def main():
    print("start", time.ctime(), flush=True)
    bad = []
    for s in SEEDS:
        for m in METHODS:
            d = RUNS / name(m, s)
            if not d.exists():
                run(m, s, ["--max-updates", "0"])
            if not (d / "done.json").exists() and not check_initial(m, s):
                bad.append((m, s))
    if bad:
        print("STOP: initial evaluations differ from the full-mean runs:", bad, flush=True)
        sys.exit(3)
    for s in SEEDS:
        for m in METHODS:
            if (RUNS / name(m, s) / "done.json").exists():
                continue
            print("training", name(m, s), time.ctime(), flush=True)
            run(m, s, ["--resume"])
    print("all done", time.ctime(), flush=True)


if __name__ == "__main__":
    main()
