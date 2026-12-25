"""How the efficiency of learned noise shifts grows with the number of training episodes, against eta^2 / (eta + d / N).

    python scripts/data_curve.py x3_start_luck can_dppo_e5000 [--out x9_data]

Shifts in all, four raw, four balanced and four random directions are fitted on N episodes of one half of the starts and scored on the whole other half; both halves are used
in turn and every N is repeated on disjoint subsets where possible.  ``eta`` (efficiency with unlimited data) and ``d`` (effective parameters) are fitted per family.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from energy_profile import episodes
from scipy.optimize import least_squares

from reframe.fastsim.loco import SPEC as LOCOMOTION
from reframe.generators.registry import load_generator, task_of
from reframe.luck.judge import Logs, Shift
from reframe.luck.law import efficiency, episode_scores
from reframe.phase.response import ranking_matrix, responses, top_basis

ROOT = Path(__file__).resolve().parents[1]


def curve(N, eta, d):
    return eta ** 2 / (eta + d / np.asarray(N, float))


def main(name, policy, out, repeats=4, seed=0):
    torch.set_num_threads(1)
    gen, r = load_generator(policy), np.random.default_rng(seed)
    e = episodes(name, policy)
    L = Logs(gen, e, seed=seed)
    D, y, n = L.x.shape[1], e["score"].astype(float), len(e["score"])
    i = r.choice(len(L.y), 1024, replace=False)
    R = responses(gen, L.obs[i], L.x[i])
    U = {"all": None} | {f"{m}4": top_basis(ranking_matrix(R, m, gen.spec.action_dim), 4) for m in (("raw",) if task_of(policy) in LOCOMOTION else ("raw", "balanced"))}
    U["random4"] = np.linalg.qr(r.standard_normal((D, 4)))[0]
    half = e["start"] % 2
    top = min((half == 0).sum(), (half == 1).sum())
    sizes = [int(top / 2 ** q) for q in range(5) if top / 2 ** q >= 96]
    rows = []
    for f in (0, 1):
        te = np.flatnonzero(half != f)
        for N in sizes:
            order = r.permutation(np.flatnonzero(half == f))
            for q in range(min(repeats, top // N)):
                eps = np.zeros(n, bool); eps[order[q * N:(q + 1) * N]] = True
                tr = np.flatnonzero(eps[L.row])
                fit = L.residual(tr)
                for fam, B in U.items():
                    # the same number of gradient steps for every N, so that small samples are not simply trained less
                    m = Shift(L, fit, rows=tr, U=B, seed=seed, epochs=int(np.ceil(4 * top / N)))
                    Z = episode_scores((m(L.S) * L.x).sum(1), L.row, n)
                    r2, _ = efficiency(y[te], Z[te], boots=1)
                    rows.append(dict(family=fam, N=N, fold=f, repeat=q, r2=r2))
        print(policy, "fold", f, "done", flush=True)
    res = dict(policy=policy, rows=rows, fit={})
    for fam in U:
        N = np.array([q["N"] for q in rows if q["family"] == fam]); v = np.array([q["r2"] for q in rows if q["family"] == fam])
        s = least_squares(lambda p: curve(N, *np.exp(p)) - v, [np.log(0.05), np.log(50)])
        eta, d = np.exp(s.x)
        res["fit"][fam] = dict(eta=float(eta), d=float(d))
        print(f"  {fam:10s} eta {eta:.4f} d {d:7.1f}  " + "  ".join(f"{k}: {v[N == k].mean():+.4f} (fit {curve(k, eta, d):.4f})" for k in sizes[::-1]), flush=True)
    p = ROOT / "results" / out / f"{policy}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name"); ap.add_argument("policy"); ap.add_argument("--out", default="x9_data")
    a = ap.parse_args()
    main(a.name, a.policy, a.out)
