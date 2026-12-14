"""Audit matched-KL generality runs using only their raw records and frozen bases."""

import argparse
from collections import defaultdict
import hashlib
from itertools import combinations, pairwise
import json
from pathlib import Path
from statistics import mean, NormalDist


ROOT = Path("/ICONAS/users/rishabh/reframe/runs/adapt")
BUDGET = 100_000
METHODS = ("full_mean", "pss", "reward_linear", "random")
POLICIES = {
    "can_e8000": ("can_dppo_e8000", (20, 21, 22), (0.03, 0.15)),
    "square_e3000": ("square_dsrl_td100_e3000", (30, 31, 32), (0.05, 0.25)),
}


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def auc(curve, budget):
    if curve[0][0] != 0 or curve[-1][0] < budget:
        raise ValueError("Recorded evaluations must bracket the budget")
    area = 0
    for (left, p), (right, q) in pairwise(curve):
        if right <= left:
            raise ValueError("Evaluation steps must strictly increase")
        if left >= budget:
            break
        width = min(right, budget) - left
        area += width * (p + (q - p) * width / (2 * (right - left)))
    return area / budget


def wilson(successes, n):
    z = NormalDist().inv_cdf(0.975)
    p = successes / n
    midpoint = p + z ** 2 / (2 * n)
    halfwidth = z * (p * (1 - p) / n + z ** 2 / (4 * n ** 2)) ** 0.5
    scale = 1 + z ** 2 / n
    return (max(0, (midpoint - halfwidth) / scale), min(1, (midpoint + halfwidth) / scale))


def read_run(path, checkpoint, method, seed):
    manifest = json.loads((path / "run_start.json").read_text())
    done = json.loads((path / "done.json").read_text())
    cfg = manifest["config"]
    expected = dict(ckpt=checkpoint, method=method, seed=seed, budget_steps=BUDGET, ddim_steps=8,
                    n_envs=8, eval_episodes=50, final_eval_episodes=100, eval_every=10_000,
                    reward_id="success_original", seed_version=2, torch_threads=1, T_path=None)
    assert all(cfg[k] == v for k, v in expected.items()), (path, {k: cfg[k] for k in expected if cfg[k] != expected[k]})
    assert cfg["ppo"]["kl_mode"] == "target" and cfg["ppo"]["target_kl"] == 0.01
    assert cfg["ppo"]["max_actor_epochs"] == 20 and cfg["ppo"]["decisions_per_update"] == 2048
    steering = manifest["steering"]
    assert steering["D"] == 28 and steering["k"] == (28 if method == "full_mean" else 8)
    assert steering["T_sha256"] == "identity"
    if cfg["U_path"]:
        basis = Path(cfg["U_path"])
        assert hashlib.sha256(basis.read_bytes()).hexdigest() == steering["U_sha256"], path
    else:
        assert method == "full_mean" and steering["U_sha256"] == "identity"
    protocol = {k: v for k, v in cfg.items() if k not in ("seed", "method", "U_path")}

    train = records(path / "train_log.jsonl")
    steps = 0
    next_eval = 10_000
    schedule = [(0, "initial", 0)]
    for update, row in enumerate(train, 1):
        assert steps < BUDGET and row["steps_this_update"] > 0
        steps += row["steps_this_update"]
        assert (row["update"], row["steps"], row["decisions"]) == (update, steps, update * 2048)
        if steps >= BUDGET or steps >= next_eval:
            schedule.append((update, "final" if steps >= BUDGET else "periodic", steps))
            next_eval = (steps // 10_000 + 1) * 10_000
    assert steps >= BUDGET and done == {"steps": steps, "updates": len(train)}

    episodes = defaultdict(list)
    for row in records(path / "eval_episodes.jsonl"):
        episodes[(row["update"], row["eval_label"], row["train_steps"])].append(row)
    evaluations = records(path / "eval_summary.jsonl")
    assert [(r["update"], r["eval_label"], r["train_steps"]) for r in evaluations] == schedule
    assert set(episodes) == set(schedule)
    curve = []
    eval_steps = 0
    for row, key in zip(evaluations, schedule, strict=True):
        batch = episodes[key]
        n = 100 if key[1] == "final" else 50
        assert len(batch) == n and {r["episode"] for r in batch} == set(range(n))
        assert sum(r["length"] for r in batch) == row["low_level_steps_eval"]
        successes = sum(r["success"] for r in batch)
        rate = successes / n
        assert (row["n"], row["successes"], row["rate"]) == (n, successes, rate)
        curve.append((key[2], rate))
        eval_steps += row["low_level_steps_eval"]

    initial, final = episodes[schedule[0]], episodes[schedule[-1]]
    initial_seeds = {r["seed"]: r["success"] for r in initial}
    final_seeds = {r["seed"]: r["success"] for r in final}
    assert len(initial_seeds) == 50 and len(final_seeds) == 100 and initial_seeds.keys() <= final_seeds.keys()
    assert all(r["prior_kl_mean"] == 0.0 for r in initial)
    comparisons = [(a, final_seeds[s]) for s, a in initial_seeds.items()]
    gains = sum(not a and b for a, b in comparisons)
    losses = sum(a and not b for a, b in comparisons)
    kl = [r["kl_update"] for r in train]
    policy_pairing = dict(
        protocol=protocol, streams=manifest["seeds"],
        checkpoint=manifest["generator"]["checkpoint_sha256"],
        eval_seeds=tuple(tuple(r["seed"] for r in episodes[key]) for key in schedule),
        initial=initial,
    )
    metrics = dict(
        method=method, seed=seed, auc=auc(curve, BUDGET), initial=curve[0][1], final=curve[-1][1],
        final_ci=wilson(sum(final_seeds.values()), len(final_seeds)), steps=steps, updates=len(train),
        eval_steps=eval_steps, kl=(min(kl), mean(kl), max(kl)),
        actor_steps=mean(r["n_actor_steps"] for r in train), cap=sum(r["kl_epoch_cap_hit"] for r in train),
        scaled=sum(r["kl_step_scaled"] for r in train), prior_kl=train[-1]["prior_kl_new"],
        explained_variance=mean(r["explained_var"] for r in train[1:]),
        clip=mean(r["clip_fraction"] for r in train), gains=gains, losses=losses, curve=curve,
        commit=manifest["code"]["commit"], basis_sha256=steering["U_sha256"],
    )
    return metrics, policy_pairing


def render(policy, runs, seeds, gain_band):
    title = ("| Method | Seed | AUC | Start | Final [95% Wilson] | Steps (train / eval) | Updates | "
             "KL mean [min, max] | Actor steps | Cap hits | Scaled | Prior KL | Explained variance | "
             "Clip fraction | Gains / losses |")
    print(f"## {policy}\n\n{title}\n|" + "---|" * 15)
    for method in METHODS:
        for seed in seeds:
            r = runs[method, seed]
            if isinstance(r, str):
                print(f"| {method} | {seed} | {r} |" + " — |" * 12)
                continue
            lo, avg, hi = r["kl"]
            print(f"| {method} | {seed} | {r['auc']:.4f} | {r['initial']:.2f} | {r['final']:.2f} "
                  f"[{r['final_ci'][0]:.2f}, {r['final_ci'][1]:.2f}] | {r['steps']} / {r['eval_steps']} | "
                  f"{r['updates']} | {avg:.6f} [{lo:.6f}, {hi:.6f}] | {r['actor_steps']:.1f} | "
                  f"{r['cap']} | {r['scaled']} | {r['prior_kl']:.4f} | {r['explained_variance']:.3f} | "
                  f"{r['clip']:.3f} | +{r['gains']} / −{r['losses']} |")
    if any(isinstance(r, str) for r in runs.values()):
        return
    print("\nMean AUC " + ", ".join(f"{m} {mean(runs[m, s]['auc'] for s in seeds):.4f}" for m in METHODS))
    print("\nPaired AUC differences in seed order " + ", ".join(map(str, seeds)))
    for a, b in combinations(METHODS, 2):
        diff = [runs[a, s]["auc"] - runs[b, s]["auc"] for s in seeds]
        print(f"- {a} minus {b}, " + ", ".join(f"{d:+.4f}" for d in diff) + f" (mean {mean(diff):+.4f})")

    def outside(value, lo, hi):
        return value < lo - 1e-8 or value > hi + 1e-8

    print("\nRegistered RL predictions\n")
    for method in ("pss", "reward_linear"):
        diffs = [runs[method, s]["auc"] - runs["full_mean", s]["auc"] for s in seeds]
        missed = [s for s, d in zip(seeds, diffs) if abs(d) > 0.07]
        print(f"- P1 {method}, mean {mean(diffs):+.4f} within ±0.05 {abs(mean(diffs)) <= 0.05}. "
              f"Seeds outside ±0.07 {missed}.")
    missed = [s for s in seeds if abs(runs["pss", s]["auc"] - runs["reward_linear", s]["auc"]) > 0.05]
    print(f"- P2, seeds outside ±0.05 {missed}. Whole prediction holds {len(missed) <= 1}.")
    slower = [s for s in seeds if runs["random", s]["auc"] < min(runs[m, s]["auc"] for m in ("pss", "reward_linear"))]
    print(f"- P3, random below both informed bases in {len(slower)}/3 seeds {slower}.")
    for (m, s), r in runs.items():
        expected = {
            "actor_steps": (15, 25) if m == "full_mean" else (45, 80),
            "clip": (0.04, 0.05) if m == "full_mean" else (0.06, 0.09),
            "explained_variance": (0.7, 0.85),
        }
        missed = [k for k, (lo, hi) in expected.items() if outside(r[k], lo, hi)]
        large = [k for k in missed if outside(r[k], expected[k][0] / 1.5, expected[k][1] * 1.5)]
        if outside(r["kl"][0], 0.0100, 0.0110) or outside(r["kl"][2], 0.0100, 0.0110):
            missed.append("update KL")
        if r["cap"]:
            missed.append("epoch cap")
        print(f"- P4 {m} s{s}, outside registered bands {missed}. More than a factor of 1.5 outside {large}.")
    for m in ("pss", "reward_linear"):
        for s in seeds:
            r = runs[m, s]
            gain = r["final"] - r["initial"]
            print(f"- P5 {m} s{s}, gain {gain:+.2f} inside registered band {not outside(gain, *gain_band)}.")
    if policy == "can_e8000":
        print("- P5 Can AUC outside 0.75–0.85 " +
              str([(m, s) for (m, s), r in runs.items() if outside(r["auc"], 0.75, 0.85)]) + ".")
    print("- P6, all paired initial episodes identical.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--policy", choices=POLICIES, action="append", help="omit to audit both policies")
    parser.add_argument("--json", type=Path, help="write audited records with learning curves")
    args = parser.parse_args()
    report = {}
    for policy in args.policy or POLICIES:
        checkpoint, seeds, gain_band = POLICIES[policy]
        runs, pairing = {}, {}
        for s in seeds:
            for m in METHODS:
                path = args.root / f"lg_{policy}_{m}_s{s}_100k"
                if (path / "done.json").is_file():
                    runs[m, s], pairing[m, s] = read_run(path, checkpoint, m, s)
                else:
                    runs[m, s] = "incomplete" if path.is_dir() else "missing"
        for (_, s), facts in pairing.items():
            reference = pairing.get(("full_mean", s))
            if reference is not None:
                # Evaluation steps can differ across methods. Episode seeds and initial episodes must agree.
                assert facts == reference, (policy, s, "pairing mismatch")
        render(policy, runs, seeds, gain_band)
        report[policy] = [r if isinstance(r, dict) else dict(method=m, seed=s, status=r) for (m, s), r in runs.items()]
    if args.json:
        with args.json.open("x") as f:
            json.dump(report, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
