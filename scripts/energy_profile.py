"""Steering energy of a policy from its own recorded episodes (the ones of scripts/start_luck.py).

    python scripts/energy_profile.py x3_start_luck can_dppo_e5000 [--features 32]

Prints the energy of all directions and the share captured by each ranking; intervals resample starts.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from reframe.generators.registry import load_generator
from reframe.luck.critic import SuccessCritic
from reframe.luck.energy import Gradient, energy, random_features, whiten
from reframe.phase.response import ranking_matrix, responses, top_basis

ROOT = Path(__file__).resolve().parents[1]


def episodes(name, policy):
    fs = sorted(f for f in (ROOT / "artifacts" / "phase3" / name / policy).glob("*.npz") if ".tmp" not in f.name)
    d = [dict(np.load(f)) for f in fs]
    out = {k: np.concatenate([q[k] for q in d]) for k in d[0] if k != "end"}
    out.setdefault("score", out["success"].astype(float))
    ids, inv = np.unique(out["episode"], return_inverse=True)          # episodes are stored in order, so ids index success/start/length
    assert len(ids) == len(out["success"])
    first = np.r_[0, np.flatnonzero(np.diff(inv)) + 1]
    out["row"], out["step"] = inv, np.arange(len(inv)) - first[inv]
    return out


def profile(name, policy, features=32, ks=(1, 2, 4, 8, 14), boots=200, seed=0):
    gen = load_generator(policy)
    d = episodes(name, policy)
    he, da, D = gen.spec.execute, gen.spec.action_dim, gen.spec.noise_dim
    t, y = d["step"] * he, d["success"][d["row"]].astype(float)
    # the baseline is always a critic that did not see the start: folds are made of starts, not of episodes
    c = SuccessCritic(seed=seed).fit(d["obs"], t, d["start"][d["row"]], y, horizon=int(t.max() + he), epochs=6)
    b = c(d["obs"], t, d["start"][d["row"]])
    O = gen.normalize_obs(__import__("torch").as_tensor(d["obs"])).numpy()
    phi = whiten(random_features(np.c_[O, t / t.max() * 2 - 1], features, seed))
    G = Gradient(phi, d["noise"].reshape(len(t), -1), y - b, d["start"][d["row"]])     # pairs of different starts only
    i = np.random.default_rng(seed).choice(len(t), min(1024, len(t)), replace=False)
    R = responses(gen, d["obs"][i], d["noise"].reshape(len(t), -1)[i])
    B = {(m, k): top_basis(ranking_matrix(R, m, da), k) for m in ("raw", "balanced", "arm", "gripper") for k in ks if k < D}
    r = np.random.default_rng(seed + 1)
    M = [G.gram()] + [G.resample(r) for _ in range(boots)]
    tot = np.array([energy(m) for m in M])
    out = dict(policy=policy, decisions=int(G.N), per_episode=G.N / len(d["success"]), residual=G.noise, features=int(G.m), success=float(d["success"].mean()), energy=float(tot[0]),
               energy_sd=float(tot[1:].std()), critic_error=float(np.mean((y - b) ** 2)), base_error=float(y.var()), shares={})
    for (m, k), U in B.items():
        e = np.array([energy(q, U) for q in M])
        out["shares"][f"{m}{k}"] = [float(e[0] / tot[0]), float(e[1:].std() / abs(tot[0]))]
    return out, M[0], B


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name"); ap.add_argument("policy"); ap.add_argument("--features", type=int, default=32)
    a = ap.parse_args()
    o, _, _ = profile(a.name, a.policy, a.features)
    print(json.dumps({k: v for k, v in o.items() if k != "shares"}))
    for k, v in o["shares"].items():
        print(f"  {k:12s} {v[0]:+.2f} +- {v[1]:.2f}")
