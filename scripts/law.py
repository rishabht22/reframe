"""Efficiency of different judges on a policy's recorded episodes, and what they should achieve at a given cost, before anything is deployed.

    python scripts/law.py x3_start_luck can_dppo_e5000

Judges are fitted on one half of the starts and scored on the other.  Writes results/<out>/<policy>.json.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from energy_profile import episodes

from reframe.fastsim.loco import SPEC as LOCOMOTION
from reframe.generators.registry import load_generator, task_of
from reframe.luck.judge import Judge, Logs, Shift
from reframe.luck.law import efficiency, episode_scores, predicted, predicted_score, replayed
from reframe.phase.response import ranking_matrix, responses, top_basis

ROOT = Path(__file__).resolve().parents[1]
COSTS = (0.1, 0.3, 1.0, 3.0)


def dose(logw, cost, hi=1e4):
    """The strength whose estimated cost on the frozen policy's episodes is ``cost`` (second order: strength^2 * variance / 2)."""
    return float(np.sqrt(2 * cost / logw))


def main(name, policy, M=8, seed=0, out_name="x7_law"):
    torch.set_num_threads(1)
    gen, t0 = load_generator(policy), time.time()
    d = episodes(name, policy)
    y, row, start = d["score"].astype(float), d["row"], d["start"]
    binary = bool(np.isin(y, (0, 1)).all())
    expect = (lambda r2, c: predicted(y.mean(), r2, c)) if binary else (lambda r2, c: predicted_score(y.mean(), y.var(), r2, c))
    L = Logs(gen, d, seed=seed)
    n, D, N = len(y), L.x.shape[1], len(L.y)
    r = np.random.default_rng(seed)
    alt = r.standard_normal((N, M, D)).astype(np.float32)
    print(f"{policy}: {n} episodes, {N} decisions, recordings ready {time.time() - t0:.0f} s", flush=True)
    a_alt = L.actions(np.repeat(d["obs"], M, 0), alt.reshape(-1, D)).reshape(N, M, -1)
    print(f"  candidates decoded {time.time() - t0:.0f} s", flush=True)
    d_loco = task_of(policy) in LOCOMOTION                                       # no gripper to separate from the arm
    i = r.choice(N, min(1024, N), replace=False)
    R = responses(gen, d["obs"][i], L.x[i])
    bases = {f"shift_{m}4": top_basis(ranking_matrix(R, m, gen.spec.action_dim), 4) for m in (("raw",) if d_loco else ("raw", "balanced", "gripper"))}
    bases["shift_random4"] = np.linalg.qr(r.standard_normal((D, 4)))[0]
    fold = np.unique(L.start, return_inverse=True)[1] % 2
    r_fit = {f: L.residual(np.flatnonzero(fold == f)) for f in (0, 1)}
    assert not any(np.isfinite(r_fit[f][fold != f]).any() for f in (0, 1))
    out = dict(policy=policy, episodes=n, decisions_per_episode=N / n, score=float(y.mean()), variance=float(y.var()), binary=binary, judges={})
    v0 = np.array([y[start == s].mean() for s in np.unique(start)])
    for j in ("action", "noise", "shift", *bases, "constant"):
        A, sq = np.empty(N, np.float32), np.zeros((N, M), np.float32)          # score of the noise that was used, scores of M other draws
        for f in (0, 1):
            tr, te = np.flatnonzero(fold == f), np.flatnonzero(fold != f)
            if j in ("action", "noise"):
                q = Judge(L, j, r_fit[f], rows=tr, seed=seed)
                z, za = (L.a, a_alt) if j == "action" else (L.x, alt)
                sq[te] = np.concatenate([q(L.S[b], za[b]) for b in np.array_split(te, max(len(te) // 8192, 1))])
                A[te] = q(L.S[te], z[te][:, None])[:, 0]
            else:
                mu = np.repeat((r_fit[f][tr, None] * L.x[tr]).mean(0)[None], len(te), 0) if j == "constant" else Shift(L, r_fit[f], rows=tr, seed=seed, U=bases.get(j))(L.S[te])
                A[te] = (mu * L.x[te]).sum(1)
                sq[te] = np.einsum("nmd,nd->nm", alt[te], mu)
        m = sq.mean(1)
        Z = episode_scores(A - m, row, n)
        var = episode_scores(sq.var(1, ddof=1), row, n).mean()                 # variance of the summed score: sum over the episode of its conditional variances
        r2, ci = efficiency(y, Z, start)
        res = dict(r2=r2 * (1 + 1 / M), ci=[q * (1 + 1 / M) for q in ci], variance=float(var), doses={})
        for c in COSTS:
            lam = dose(var, c)
            g = lam * sq
            top = g.max(1)
            lz = np.log(np.exp(g - top[:, None]).mean(1)) + top
            J, se, ess, nats = replayed(y, episode_scores(lam * A - lz, row, n))
            res["doses"][str(c)] = dict(strength=lam, law=expect(res["r2"], c), replay=J, replay_se=se, effective_episodes=ess, replay_cost=nats)
        out["judges"][j] = res
        print(f"  {j:16s} R2 {res['r2']:+.4f} [{res['ci'][0]:+.4f}, {res['ci'][1]:+.4f}]  " +
              "  ".join(f"{c}: law {v['law']:.2f} replay {v['replay']:.2f}±{v['replay_se']:.2f} (n {v['effective_episodes']:.0f}, {v['replay_cost']:.2f} nats)" for c, v in res["doses"].items()), flush=True)
    w0 = np.array([y[start == s].var(ddof=1) for s in np.unique(start)])
    out["ceiling_r2"] = float(w0.mean() / (w0.mean() + v0.var(ddof=1) - w0.mean() * len(v0) / n))
    f = ROOT / "results" / out_name / f"{policy}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out, indent=1))
    print(f"  ceiling (share of the variance that is not the start) {out['ceiling_r2']:.2f}   {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name"); ap.add_argument("policy"); ap.add_argument("--out", default="x7_law")
    a = ap.parse_args()
    main(a.name, a.policy, out_name=a.out)
