"""Summarise branching data: how much of the outcome the current noise decides, by order, and which directions carry it.

    python scripts/luck_analysis.py x2_branching can_dppo_e5000
"""
import json
import sys
from pathlib import Path

import numpy as np

from reframe.fastsim.rollout import rng
from reframe.luck import anatomy as an

ROOT = Path(__file__).resolve().parents[1]
LARGE = ROOT / "artifacts" / "phase3"


def load(name, policy):
    fs = sorted((LARGE / name / policy).glob("[0-9]*.npz"))
    return [dict(np.load(f)) for f in fs if ".tmp" not in f.name]


def bases(policy, S, D, k_list=(4,), da=7):
    """Response rankings from the branching states themselves: raw (PSS rule) and balanced."""
    from reframe.generators.registry import load_generator
    from reframe.phase.response import ranking_matrix, responses, top_basis
    gen = load_generator(policy)
    R = responses(gen, np.stack([s["obs"] for s in S]), np.stack([s["x"][0] for s in S]))
    return {(m, k): top_basis(ranking_matrix(R, m, da), k) for m in ("raw", "balanced", "arm", "gripper") for k in k_list}


def main(name, policy):
    S = load(name, policy)
    D = S[0]["x"].shape[1]
    out = [an.state_summary(s["x"], s["y"]) for s in S]
    G = np.mean([o["gram"] for o in out], 0)
    print(f"{policy}: {len(S)} states, mean value {np.mean([o['value'] for o in out]):.3f}")
    for q in ("noise_var", "first", "second", "size"):
        m, se = an.mean_and_se([o[q] for o in out]); print(f"  {q:10s} {m:+.5f} +- {se:.5f}")
    ks = [k for k in (1, 2, 4, 8, 14) if k < D]
    B = bases(policy, S, D, ks)
    E1 = np.trace(G)
    for m in ("raw", "balanced", "arm", "gripper"):
        print(f"  captured {m:9s}", {k: f"{np.mean([an.captured(B[m, k], o['gram']) for o in out]) / E1:.2f}" for k in ks})
    # value ranking: chosen on one half of the states, scored on the other half
    h = np.arange(len(S)) % 2 == 0
    cv = {}
    for k in ks:
        v = []
        for tr in (h, ~h):
            w, V = np.linalg.eigh(np.mean([o["gram"] for o, t in zip(out, tr) if t], 0))
            v.append(np.mean([an.captured(V[:, ::-1][:, :k], o["gram"]) for o, t in zip(out, tr) if not t]))
        cv[k] = f"{np.mean(v) / E1:.2f}"
    print("  captured value (cross-fitted)", cv)
    print("  random expectation", {k: f"{k / D:.2f}" for k in ks})
    const = np.mean([o["g"] for o in out], 0); print("  constant shift energy", float(const @ const) / E1)
    ph = np.array([o["value"] for o in out]); fi = np.array([o["first"] for o in out]); nv = np.array([o["noise_var"] for o in out])
    t = np.array([int(s["t0"]) for s in S])
    for lo, hi in ((0, 40), (40, 80), (80, 120), (120, 160), (160, 220), (220, 999)):
        q = (t >= lo) & (t < hi)
        if q.sum() > 3: print(f"  step {lo}-{hi}: n {q.sum()} value {ph[q].mean():.2f} noise_var {nv[q].mean():.4f} first {fi[q].mean():.4f}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
