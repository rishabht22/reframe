#!/usr/bin/env python3
"""Steer, record, fit again: does the efficiency law predict every step of a longer improvement?

    python scripts/path.py configs/phase3/<name>.json run [--workers 4] [--policies ...]
    python scripts/path.py configs/phase3/<name>.json judge

Round r runs E new episodes with noise eps + lam_1 mu_1(s) + ... + lam_r mu_r(s) and records eps.  For these episodes the steered policy is simply a frozen policy with Gaussian noise, so the
law applies to the next step from there.  Its efficiency is measured by cross-validation over episodes: K judges, each fitted (with its own success predictor) without one fold and scored on it.
The step itself uses the judge fitted on all episodes of the round, scaled to a fixed dose.  The prediction of round r is therefore written down before round r + 1 runs, and the gain of
round r + 1 is measured on new starts.  Every round is saved, so a stopped run goes on where it was.  "judge" compares predictions and gains.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import numpy as np  # noqa: E402
from rounds import Stack, run_block  # noqa: E402

AHEAD = 16                                                          # simulator steps, as in scripts/measure.py


def table(rows):
    """Recorded episodes as one table of decisions; "noise" is the fresh noise, without the shifts."""
    n = [len(r["obs"]) for r in rows]
    y = np.array([r["score"] for r in rows], float)
    return dict(obs=np.concatenate([r["obs"] for r in rows]).astype(np.float32), noise=np.concatenate([r["fresh"] for r in rows]).astype(np.float32), reward=np.concatenate([r["reward"] for r in rows]),
                row=np.repeat(np.arange(len(rows)), n), step=np.concatenate([np.arange(k) for k in n]), start=np.arange(len(rows)), score=y, success=y)


def fitted(a):
    """Judge fitted without fold ``k`` (None: on everything).  Returns what is needed to use it, and the summed scores of the episodes left out."""
    import torch
    from reframe.generators.registry import load_generator
    from reframe.luck import families
    from reframe.luck.judge import Logs
    torch.set_num_threads(1)
    policy, file, family, seed, k, K = a
    gen, d = load_generator(policy), dict(np.load(file))
    L, n = Logs(gen, d, seed=seed), len(d["score"])
    out = np.zeros(len(L.y), bool) if k is None else L.row % K == k
    fit = np.flatnonzero(~out)
    m = families.fit(family, gen, L, L.residual(fit, later=max(1, round(AHEAD / gen.spec.execute))), fit, seed=seed)
    if k is None:
        var = float((m(L.S) ** 2).sum() / n)
        families.slim(L)
        return m, var
    mu = m(L.S[out])
    eps = np.arange(n) % K == k
    z = np.bincount(L.row[out], (mu * L.x[out]).sum(1), minlength=n)
    return z / np.sqrt(np.bincount(L.row[out], (mu ** 2).sum(1), minlength=n)[eps].mean())


def spread(f, jobs, workers):
    """New processes for every use.  On 26 Dec a multiprocessing.Pool that replaces its workers (maxtasksperchild=8) hung in round 2 of the first policy; its workers were idle and part of the jobs had
    no result.  An executor raises an error when a worker is lost instead of waiting forever.  The seeds are in the jobs, so the results do not depend on who runs them."""
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        return list(pool.map(f, jobs))


def path(cfg, policy, seed, workers):
    import torch

    from reframe.luck.law import efficiency, predicted, predicted_score
    out = ROOT / "results" / cfg["name"] / f"{policy}__s{seed}.json"
    if out.exists():
        return
    folder = ROOT / "artifacts" / "phase3" / cfg["name"]
    folder.mkdir(parents=True, exist_ok=True)
    base, E, K, dose = folder / f"{policy}__s{seed}", cfg["episodes"], cfg["folds"], cfg["dose"]
    hist, state, t0 = [], None, time.time()
    for q in range(cfg["rounds"], 0, -1):                           # go on after the last round that was finished
        f = Path(f"{base}__r{q}.pt")
        if f.exists():
            hist, state = json.loads(f.with_suffix(".json").read_text()), str(f)
            break
    for q in range(len(hist), cfg["rounds"] + 1):
        blocks = [(policy, seed * 100 + q, b, state, 1) for b in np.array_split(np.arange(E), 4 * workers)]
        res = spread(run_block, blocks, workers)
        rows = sum((r for r, _ in res), [])
        y = np.array([r["score"] for r in rows], float)
        binary = bool(np.isin(y, (0, 1)).all())
        h = dict(round=q, score=float(y.mean()), sd=float(y.std()), se=float(y.std(ddof=1) / np.sqrt(E)), nats=sum(s for _, s in res) / E, steps=int(sum(r["length"] for r in rows)), binary=binary)
        if q < cfg["rounds"]:
            f = Path(f"{base}__now.npz")
            np.savez(f, **table(rows))
            res = spread(fitted, [(policy, str(f), cfg["family"], seed, k, K) for k in [None, *range(K)]], workers)
            (m, var), Z = res[0], sum(res[1:])
            r2, ci = efficiency(y, Z)
            h |= dict(r2=r2, ci=ci, predicted=predicted(y.mean(), r2, dose) if binary else predicted_score(y.mean(), y.var(), r2, dose))
            stack = torch.load(state, weights_only=False) if state else Stack()
            stack.parts.append((m, float(np.sqrt(2 * dose / var))))
            state = f"{base}__r{q + 1}.pt"
            tmp = Path(state).with_suffix(f".{os.getpid()}.tmp")
            torch.save(stack, tmp)
            Path(state).with_suffix(".json").write_text(json.dumps([*hist, h]))
            os.replace(tmp, state)                                  # last, because it marks the round as finished
            f.unlink()
        hist.append(h)
        print(f"{policy} s{seed} round {q}: score {h['score']:.3f} ± {h['se']:.3f}, {h['nats']:.1f} nats from the frozen policy"
              + (f", efficiency {h['r2']:.4f}, predicts {h['predicted']:.3f}" if "r2" in h else "") + f"  [{(time.time() - t0) / 60:.0f} min]", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(dict(policy=policy, seed=seed, family=cfg["family"], dose=dose, episodes=E, folds=K, rounds=hist), indent=1))
    os.replace(tmp, out)


def points(runs):
    """One point per step: predicted and measured gain in standard deviations of the score before the step."""
    P = []
    for r in runs:
        for a, b in zip(r["rounds"], r["rounds"][1:]):
            P.append(dict(policy=r["policy"], seed=r["seed"], step=b["round"], r2=a["r2"], predicted_gain=(a["predicted"] - a["score"]) / a["sd"], gain=(b["score"] - a["score"]) / a["sd"],
                          se=float(np.hypot(a["se"], b["se"]) / a["sd"])))
    return P


def judge(cfg):
    from law_table import summary
    runs = [json.loads(f.read_text()) for f in sorted((ROOT / "results" / cfg["name"]).glob("*.json"))]
    assert len(runs) == len(cfg["policies"]) * len(cfg["seeds"]), "not all runs are finished"
    P = points(runs)
    s = summary(P)
    total = {r["policy"]: dict(first=(r["rounds"][1]["score"] - r["rounds"][0]["score"]) / r["rounds"][0]["sd"], all=(r["rounds"][-1]["score"] - r["rounds"][0]["score"]) / r["rounds"][0]["sd"]) for r in runs}
    g, one = (np.array([v[k] for v in total.values()]) for k in ("all", "first"))
    i = np.random.default_rng(0).integers(len(g), size=(10000, len(g)))
    ci = lambda v: [float(q) for q in np.percentile(v[i].mean(1), [2.5, 97.5])]  # noqa: E731
    out = dict(law=s | dict(passed=bool(s["correlation"] >= 0.7 and 0.6 <= s["slope"] <= 1.4)), later_steps=summary([p for p in P if p["step"] > 1]),
               gain=dict(value=float(g.mean()), ci=ci(g), first_step=float(one.mean()), beyond_first=float((g - one).mean()), beyond_first_ci=ci(g - one), by_policy=total), points=P)
    (ROOT / "results" / f"{cfg['name']}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "points"}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config"); ap.add_argument("stage", choices=("run", "judge")); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--policies", nargs="*")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    if a.stage == "judge":
        return judge(cfg)
    for seed in cfg["seeds"]:
        for p in a.policies or cfg["policies"]:
            path(cfg, p, seed, a.workers)


if __name__ == "__main__":
    main()
