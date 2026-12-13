#!/usr/bin/env python3
"""Resumable driver of the KL-matched source check (D-035, D-037): five methods x seeds 10, 11, 12 on can_dppo_e5000,
plain success, 100,000 steps, kl_mode target, seeding version 2, 8 workers.  Question and predictions:
docs/results/kl_matched_check.md (written before any run).

Phase 0 builds one new random 8-frame per seed.  Phase 1 creates every run with --max-updates 0 (initial evaluation only)
and checks, episode by episode, that the four linear methods equal full mean (zero shift => identical behaviour), and that
the trained map evaluated with z = T^{-1}(x) (scripts/map_inverse_initial.py) is identical as well.  The ordinary initial
evaluation of the trained map is NOT expected to be identical (same distribution, different draws) and is only reported.
Any failed identity stops the driver (exit code 3) before training.  Phase 2 trains seed by seed, all methods of a seed in turn.
Finished runs are skipped, so the driver can be started again after an interruption.
"""
import json, subprocess, sys, time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
RUNS = Path("/ICONAS/users/rishabh/reframe/runs/adapt")
LOGS = Path("/ICONAS/users/rishabh/reframe/logs/adapt")
BASES = RUNS / "bases/can_e5000_v1"
SEL = Path("/ICONAS/users/rishabh/reframe/runs/gonogo_real/selection")
SEEDS = (10, 11, 12)
METHODS = ("full_mean", "pss", "reward_linear", "random", "trained_map")
PY = "/home/rishabh/.conda/envs/reframe/bin/python"
KEYS = ("episode", "seed", "success", "ret", "length", "decisions")


def name(m, s): return f"kl_can_{m}_s{s}_100k"


def paths(m, s):
    return {"full_mean": {}, "pss": dict(U_path=BASES / "U_pss.npy"), "reward_linear": dict(U_path=SEL / "U_other.npy"),
            "random": dict(U_path=BASES / f"U_rand_s{s}.npy"), "trained_map": dict(U_path=SEL / "U.npy", T_path=SEL / "map.pt")}[m]


def build_random_bases():
    from reframe.geometry.bases import random_k_basis
    for s in SEEDS:
        p = BASES / f"U_rand_s{s}.npy"
        if not p.exists():
            q, r = np.linalg.qr(random_k_basis(28, 8, 2000 + s).numpy())
            np.save(p, q * np.sign(np.diag(r)))


def sh(cmd, log):
    with open(LOGS / f"{log}.log", "a") as f:
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=REPO)
    if r.returncode:
        sys.exit(f"{log} failed with code {r.returncode}")


def run(m, s, extra):
    cmd = [PY, str(REPO / "scripts/train_target.py"), "run", "--ckpt", "can_dppo_e5000", "--seed", str(s), "--name", name(m, s), "--workers", "8",
           "--nice", "10", "--set", "budget_steps=100000", "--set", f"method={m}"]
    for k, v in paths(m, s).items():
        cmd += ["--set", f"{k}={v}"]
    sh(cmd + extra, name(m, s))


def initial(d):
    return [r for r in map(json.loads, open(d / "eval_episodes.jsonl")) if r["eval_label"] == "initial"]


def same(a, b):
    return len(a) == len(b) and all(all(x[k] == y[k] for k in KEYS) and x["prior_kl_mean"] == y["prior_kl_mean"] == 0.0 for x, y in zip(a, b))


def main():
    print("start", time.ctime(), flush=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    build_random_bases()
    bad = []
    for s in SEEDS:
        for m in METHODS:
            if not (RUNS / name(m, s)).exists():
                run(m, s, ["--max-updates", "0"])
        inv = f"kl_can_trained_map_invinit_s{s}"
        if not (RUNS / inv).exists():
            sh([PY, str(REPO / "scripts/map_inverse_initial.py"), "--seed", str(s), "--name", inv], inv)
        ref = initial(RUNS / name("full_mean", s))
        for m in METHODS[1:-1]:
            ok = same(initial(RUNS / name(m, s)), ref)
            print(f"initial evaluation {m} s{s} vs full mean: {'IDENTICAL' if ok else 'DIFFERENT'}", flush=True)
            if not ok and not (RUNS / name(m, s) / "done.json").exists():
                bad.append((m, s))
        ok = same(initial(RUNS / inv), ref)
        print(f"initial evaluation trained_map with z = T^-1(x) s{s} vs full mean: {'IDENTICAL' if ok else 'DIFFERENT'}", flush=True)
        if not ok:
            bad.append(("trained_map_inverse", s))
        tm = initial(RUNS / name("trained_map", s))
        print(f"initial evaluation trained_map (z = x) s{s}: success {sum(r['success'] for r in tm)}/{len(tm)}, full mean {sum(r['success'] for r in ref)}/{len(ref)}, "
              f"episodes with the same outcome {sum(a['success'] == b['success'] for a, b in zip(tm, ref))}/{len(tm)}", flush=True)
    if bad:
        print("STOP: identity checks failed:", bad, flush=True)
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
