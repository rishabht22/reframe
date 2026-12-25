"""From recordings alone: fit every controller family, score its efficiency, and predict its result at a given dose.

    python scripts/measure.py configs/phase3/<name>.json --workers 4 [--policies ...]

The starts are split in two halves.  Each family is fitted on one half and scored on the other, both ways, which gives two controllers per family.  They are saved
(artifacts/phase3/<name>/) and scripts/deploy.py runs exactly these.  Writes results/<name>/<policy>.json.
"""
import argparse
import json
import os
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from energy_profile import episodes

from reframe.generators.registry import load_generator
from reframe.luck import families
from reframe.luck.judge import Logs
from reframe.luck.law import efficiency, episode_scores, predicted, predicted_score

ROOT = Path(__file__).resolve().parents[1]
AHEAD = 16                       # the training target looks this many simulator steps ahead


def candidates(L, y, start, fold, D, M, limit, r):
    """M other noise draws, and their actions, for whole episodes of both halves, at most ``limit`` decisions."""
    first = np.r_[0, np.flatnonzero(np.diff(L.row)) + 1]
    length = np.diff(np.r_[first, len(L.row)])
    order = np.arange(len(first))
    # episodes are ordered by start; take the same number of repeats of every start until the limit is reached
    rep = np.zeros(len(order), int)
    for s in np.unique(start):
        rep[start == s] = np.arange((start == s).sum())
    take = order[np.argsort(rep, kind="stable")]
    take = np.sort(take[np.cumsum(length[take]) <= limit])
    rows = np.flatnonzero(np.isin(L.row, take))
    alt = r.standard_normal((len(rows), M, D)).astype(np.float32)
    return rows, take, alt, L.actions(np.repeat(L.obs[rows], M, 0), alt.reshape(-1, D)).reshape(len(rows), M, -1)


def one(job):
    policy, cfg = job
    out = ROOT / "results" / cfg["name"] / f"{policy}.json"
    if out.exists():
        return f"{policy}: present"
    torch.set_num_threads(1)
    gen, t0, r, M = load_generator(policy), time.time(), np.random.default_rng(0), cfg.get("draws", 8)
    d = episodes(cfg["logs"], policy)
    L = Logs(gen, d)
    y, start, n, D, N = d["score"].astype(float), d["start"], len(d["score"]), L.x.shape[1], len(L.y)
    fold = np.unique(start, return_inverse=True)[1] % 2                   # of episodes
    rf = fold[L.row]                                                     # of decisions
    later = max(1, round(AHEAD / gen.spec.execute))
    target = {f: L.residual(np.flatnonzero(rf == f), later=later) for f in (0, 1)}
    fams = families.available(policy, cfg["families"])
    if {"action", "noise"} & set(fams):
        cr, ce, alt, a_alt = candidates(L, y, start, fold, D, M, cfg.get("candidate_decisions", 160000), r)
    binary = bool(np.isin(y, (0, 1)).all())
    v = np.array([y[start == s].mean() for s in np.unique(start)]); w = np.array([y[start == s].var(ddof=1) for s in np.unique(start)])
    R = n / len(v)
    out_d = dict(policy=policy, episodes=n, decisions_per_episode=N / n, score=float(y.mean()), variance=float(y.var()), binary=binary,
                 start_share=float((v.var(ddof=1) - w.mean() / R) / (v.var(ddof=1) - w.mean() / R + w.mean())), families={})
    folder = ROOT / "artifacts" / "phase3" / cfg["name"]
    folder.mkdir(parents=True, exist_ok=True)
    keep = []
    for fam in fams:
        Z, used, var, per_fold = np.zeros(n), np.zeros(n, bool), {}, {}
        for f in (0, 1):
            m = families.fit(fam, gen, L, target[f], np.flatnonzero(rf == f))
            if fam in ("action", "noise"):
                q = rf[cr] != f
                te, eps = cr[q], ce[fold[ce] != f]
                z, za = (L.a, a_alt) if fam == "action" else (L.x, alt)
                idx = np.array_split(np.arange(len(te)), max(len(te) // 8192, 1))
                sq = np.concatenate([m(L.S[te[b]], za[q][b]) for b in idx])
                A = np.concatenate([m(L.S[te[b]], z[te[b]][:, None])[:, 0] for b in idx]) - sq.mean(1)
                Z[eps] = np.bincount(L.row[te], A, minlength=n)[eps]
                var[f], fix = float(np.bincount(L.row[te], sq.var(1, ddof=1), minlength=n)[eps].mean()), 1 + 1 / M      # centring with M draws adds noise to A
            else:
                te, eps = np.flatnonzero(rf != f), np.flatnonzero(fold != f)
                mu = m(L.S[te])
                Z[eps] = np.bincount(L.row[te], (mu * L.x[te]).sum(1), minlength=n)[eps]
                var[f], fix = float(np.bincount(L.row[te], (mu ** 2).sum(1), minlength=n)[eps].mean()), 1.0
            used[eps] = True
            Z[eps] /= np.sqrt(var[f])                                    # both halves on the scale of one nat^(1/2)
            per_fold[f] = efficiency(y[eps], Z[eps], start[eps], boots=1)[0] * fix
            keep.append((fam, f, m, var[f]))
        r2, ci = efficiency(y[used], Z[used], start[used])
        r2, ci = r2 * fix, [q * fix for q in ci]
        law = {str(c): predicted(y.mean(), r2, c) if binary else predicted_score(y.mean(), y.var(), r2, c) for c in cfg["doses"]}
        out_d["families"][fam] = dict(r2=r2, ci=ci, r2_halves=[per_fold[0], per_fold[1]], law=law)
    # total energy of the noise of an episode, centred: if it goes along with failure, quieter noise should help
    Z = np.bincount(L.row, ((L.x ** 2).sum(1) - D) / np.sqrt(2 * D), minlength=n)
    b = np.random.default_rng(1)
    ids = [np.flatnonzero(start == s) for s in np.unique(start)]
    boot = [np.corrcoef(y[i], Z[i])[0, 1] for i in (np.concatenate([ids[j] for j in b.integers(len(ids), size=len(ids))]) for _ in range(1000))]
    out_d["noise_energy"] = dict(correlation=float(np.corrcoef(y, Z)[0, 1]), ci=[float(q) for q in np.percentile(boot, [2.5, 97.5])])
    # average price of certain success, over the starts that succeeded at least once
    if binary:
        out_d["price"] = dict(mean=float(-np.log(v[v > 0]).mean()) if (v > 0).any() else None, starts_never=float((v == 0).mean()), starts_always=float((v == 1).mean()))
    sha = L.gen.checkpoint_sha256
    families.slim(L)
    for fam, f, m, v_ in keep:
        tmp = folder / f"{policy}__{fam}__f{f}.{os.getpid()}.tmp"
        torch.save(dict(judge=m, variance=v_, checkpoint_sha256=sha), tmp)
        os.replace(tmp, folder / f"{policy}__{fam}__f{f}.pt")
    out_d["seconds"] = round(time.time() - t0)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(out_d, indent=1))
    return f"{policy:26s} start {out_d['start_share']:.2f}  " + "  ".join(f"{k} {v['r2']:+.4f}" for k, v in out_d["families"].items()) + f"  {out_d['seconds']} s"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--policies", nargs="*")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    with get_context("spawn").Pool(a.workers, maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(one, [(p, cfg) for p in a.policies or cfg["policies"]], chunksize=1):
            print(r, flush=True)


if __name__ == "__main__":
    main()
