"""Summarise branching data: how much of the outcome the current noise decides, by order, and which directions carry it (results/<name>/<policy>.json).

    python scripts/luck_analysis.py x2_branching can_dppo_e5000
"""
import json
import sys
from pathlib import Path

import numpy as np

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


def interval(boot):
    return [round(float(q), 5) for q in np.quantile(boot, [.025, .975])]


def main(name, policy):
    S = load(name, policy)
    n, D = len(S), S[0]["x"].shape[1]
    out = [an.state_summary(s["x"], s["y"]) for s in S]
    G = np.stack([o["gram"] for o in out])
    C = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), 4000) / n                  # bootstrap over states
    tot = np.einsum("nii->n", G)
    res = dict(policy=policy, states=n, draws=int(S[0]["x"].shape[0]), continuations=int(S[0]["y"].shape[1]), mean_value=float(np.mean([o["value"] for o in out])))
    for q in ("noise_var", "first", "second", "size"):
        v = np.array([o[q] for o in out])
        res[q] = dict(mean=float(v.mean()), ci=interval(C @ v))
    ks, share, boot = [k for k in (1, 2, 4, 8, 14) if k < D], {}, {}
    for (m, k), U in bases(policy, S, D, ks).items():
        e = np.einsum("ij,nik,kj->n", U, G, U)
        boot[m, k] = (C @ e) / (C @ tot)
        share[f"{m}{k}"] = dict(share=float(e.mean() / tot.mean()), ci=interval(boot[m, k]))
    res["captured"] = share
    res["balanced_minus_raw"] = {str(k): dict(mean=share[f"balanced{k}"]["share"] - share[f"raw{k}"]["share"], ci=interval(boot["balanced", k] - boot["raw", k])) for k in ks}
    res["random_share"] = {str(k): k / D for k in ks}
    h, cv = np.arange(n) % 2 == 0, {}                                                          # value ranking, chosen on one half and scored on the other
    for k in ks:
        v = [np.mean(np.einsum("ij,nik,kj->n", U, G[~t], U)) for t in (h, ~h) for U in [np.linalg.eigh(G[t].mean(0))[1][:, ::-1][:, :k]]]
        cv[str(k)] = float(np.mean(v) / tot.mean())
    res["value_ranking_cross_fitted"] = cv
    t0, nv = np.array([int(s["t0"]) for s in S]), np.array([o["noise_var"] for o in out])
    val = np.array([o["value"] for o in out])
    res["by_step"] = [dict(steps=[lo, hi], states=int(q.sum()), value=float(val[q].mean()), noise_var=float(nv[q].mean()), first=float(tot[q].mean()))
                      for lo, hi in ((0, 40), (40, 80), (80, 120), (120, 160), (160, 220), (220, 999)) for q in [(t0 >= lo) & (t0 < hi)] if q.sum() > 3]
    f = ROOT / "results" / name / f"{policy}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
