#!/usr/bin/env python3
"""Per-seed table of the KL-matched source check (D-035/D-037) from the run directories; prints markdown."""
import json, math, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reframe.experiments.stats import load_eval_curve, normalized_auc, wilson_interval

RUNS = Path("/ICONAS/users/rishabh/reframe/runs/adapt")
SEEDS = (10, 11, 12)
METHODS = ("full_mean", "pss", "reward_linear", "random", "trained_map")


def rows(p): return [json.loads(l) for l in open(p) if l.strip()]


def summarize(m, s):
    d = RUNS / f"kl_can_{m}_s{s}_100k"
    if not (d / "done.json").exists():
        return None
    c = load_eval_curve(d)
    tl = rows(d / "train_log.jsonl")
    ev = rows(d / "eval_episodes.jsonl")
    ini = {r["episode"]: r["success"] for r in ev if r["eval_label"] == "initial"}
    fin = {r["episode"]: r["success"] for r in ev if r["eval_label"] == "final"}
    shared = sorted(set(ini) & set(fin))
    gain = sum(fin[e] and not ini[e] for e in shared); loss = sum(ini[e] and not fin[e] for e in shared)
    kf = sum(fin.values()); lo, hi = wilson_interval(kf, len(fin))
    return dict(auc=normalized_auc(c["steps"], c["rate"], 100000, 0.0, 1.0), start=c["rate"][0], final=kf / len(fin), final_ci=(lo, hi), steps=tl[-1]["steps"],
                updates=len(tl), kl=float(np.mean([r["kl_update"] for r in tl])), kl_min=min(r["kl_update"] for r in tl), kl_max=max(r["kl_update"] for r in tl),
                actor_steps=float(np.mean([r["n_actor_steps"] for r in tl])), cap=sum(r["kl_epoch_cap_hit"] for r in tl),
                scaled=sum(r["kl_step_scaled"] for r in tl), mu2=tl[-1]["prior_kl_new"], explvar=float(np.mean([r["explained_var"] for r in tl[1:]])),
                clip=float(np.mean([r["clip_fraction"] for r in tl])), gain=gain, loss=loss, n_shared=len(shared), ini=ini, fin=fin)


def main():
    S = {(m, s): summarize(m, s) for m in METHODS for s in SEEDS}
    print("| method | seed | AUC | start | final (n=100) | updates | update KL mean [min,max] | actor steps | cap hits | scaled | ||mu||^2/2 end | expl. var | clip frac | gains / losses (50 shared) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for m in METHODS:
        for s in SEEDS:
            r = S[(m, s)]
            if r is None:
                print(f"| {m} | {s} | not finished |"); continue
            print(f"| {m} | {s} | {r['auc']:.3f} | {r['start']:.2f} | {r['final']:.2f} [{r['final_ci'][0]:.2f},{r['final_ci'][1]:.2f}] | {r['updates']} | {r['kl']:.4f} [{r['kl_min']:.4f},{r['kl_max']:.4f}] | "
                  f"{r['actor_steps']:.1f} | {r['cap']} | {r['scaled']} | {r['mu2']:.3f} | {r['explvar']:.2f} | {r['clip']:.3f} | +{r['gain']} / -{r['loss']} |")
    print("\nMean over seeds: " + ", ".join(f"{m} AUC {np.mean([S[(m, s)]['auc'] for s in SEEDS]):.3f}" for m in METHODS if all(S[(m, s)] for s in SEEDS)))
    print("\nPaired AUC differences (same seed), per seed s10 / s11 / s12 and mean:")
    for a, b in (("full_mean", "pss"), ("trained_map", "pss"), ("reward_linear", "pss"), ("random", "pss"), ("random", "reward_linear"), ("random", "full_mean")):
        if all(S[(a, s)] and S[(b, s)] for s in SEEDS):
            d = [S[(a, s)]["auc"] - S[(b, s)]["auc"] for s in SEEDS]
            print(f"- {a} minus {b}: " + " / ".join(f"{x:+.3f}" for x in d) + f"  mean {np.mean(d):+.3f}")
    if all(S[("trained_map", s)] and S[("full_mean", s)] for s in SEEDS):
        k1 = sum(S[("trained_map", s)]["start"] * 50 for s in SEEDS); k2 = sum(S[("full_mean", s)]["start"] * 50 for s in SEEDS)
        p = (k1 + k2) / 300; z = (k1 - k2) / 150 / math.sqrt(p * (1 - p) * 2 / 150)
        pv = math.erfc(abs(z) / math.sqrt(2))
        print(f"\nInitial success, trained map (z = x draw) vs full mean, pooled over 3 seeds: {k1:.0f}/150 vs {k2:.0f}/150, two-proportion z = {z:.2f}, two-sided p = {pv:.2f}")


if __name__ == "__main__":
    main()
