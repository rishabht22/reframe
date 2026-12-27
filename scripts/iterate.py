#!/usr/bin/env python3
"""Iterative noise steering with reuse of all rollouts (reframe/luck/iterate.py).

    python scripts/iterate.py configs/phase3/<name>.json run [--workers 4] [--policies ...] [--settings ...]
    python scripts/iterate.py configs/phase3/<name>.json test [--workers 4]        # the final controllers on new initial states

Iteration k: collect ``rollouts`` rollouts with the current controller, estimate the efficiency of the next change by cross-validation over these rollouts (all older ones are always used for fitting),
write down the predicted score, fit the change on everything, and scale it to ``nats`` (at most).  Every iteration is saved, so a stopped run continues where it was.
Results: results/<name>/<policy>__<setting>__s<seed>.json, and results/<name>_test/ for the test.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import numpy as np  # noqa: E402
from path import spread, table  # noqa: E402


def block(a):
    """Some rollouts with a saved controller."""
    import torch

    from reframe.fastsim import rollout as ro
    policy, seed, episodes, state = a
    gen, sim = ro.make(policy, 8)
    rule = torch.load(state, weights_only=False)
    rule.gen, rule.spent = gen, 0.0
    rows = ro.run_episodes(gen, sim, seed, episodes, rule, record=True)
    return [{k: r[k] for k in ("episode", "score", "success", "length", "obs", "noise", "reward", "fresh")} for r in rows], rule.spent


def fitted(a):
    """The next change, fitted without fold ``k`` of the newest rollouts (None: on everything)."""
    import torch

    from reframe.generators.registry import load_generator
    from reframe.luck import iterate as it
    torch.set_num_threads(1)
    policy, folder, q, settings, seed, k, K = a
    c, gen = it.Settings(**settings), load_generator(policy)
    he = gen.spec.execute
    first = 0 if c.reuse else q
    states = [torch.load(f"{folder}/controller_{j:02d}.pt", weights_only=False) for j in range(first, q + 1)]
    for s in states:
        s.gen = gen
    d = it.Rollouts([dict(np.load(f"{folder}/rollouts_{j:02d}.npz")) for j in range(first, q + 1)], states[-1].state, states[-1].horizon, he)
    d.behaviour(states)
    new = np.arange(d.episodes - d.sizes[-1], d.episodes)
    if k is None:
        net = it.fit(d, states[-1], c, he, seed)
        w = d.current(states[-1], c)[1]
        return net, it.scores(d, net, c, new)[1], float(w.sum() ** 2 / (w ** 2).sum() / (d.iteration == d.new).sum())
    out = new[np.arange(len(new)) % K == k]
    Z, var = it.scores(d, it.fit(d, states[-1], c, he, seed, out=out), c, out)
    return Z / np.sqrt(var)


def run(cfg, policy, setting, seed, workers):
    import torch

    from reframe.generators.registry import max_episode_steps
    from reframe.luck.iterate import Steering
    from reframe.luck.law import efficiency, predicted, predicted_score
    s = {**cfg["common"], **cfg["settings"][setting]}
    name = f"{policy}__{setting}__s{seed}"
    out, folder = ROOT / "results" / cfg["name"] / f"{name}.json", ROOT / "artifacts/phase3" / cfg["name"] / name
    if out.exists():
        return
    folder.mkdir(parents=True, exist_ok=True)
    N, K, Q, nats, t0 = s["rollouts"], s["folds"], s["iterations"], s["nats"], time.time()
    log = folder / "history.json"
    hist = json.loads(log.read_text()) if log.exists() else []
    if not hist:
        torch.save(Steering(max_episode_steps(policy)), folder / "controller_00.pt")
    for q in range(len(hist), Q + 1):
        state = folder / f"controller_{q:02d}.pt"
        res = spread(block, [(policy, seed * 100 + q, b, str(state)) for b in np.array_split(np.arange(N), 4 * workers)], workers)
        rows = [r for part, _ in res for r in part]
        y = np.array([r["score"] for r in rows], float)
        binary = bool(np.isin(y, (0, 1)).all())
        h = dict(iteration=q, score=float(y.mean()), sd=float(y.std()), se=float(y.std(ddof=1) / np.sqrt(N)), nats=sum(z for _, z in res) / N, steps=int(sum(r["length"] for r in rows)), binary=binary)
        if q < Q:
            d = table(rows) | dict(noise=np.concatenate([r["noise"] for r in rows]).astype(np.float32), fresh=np.concatenate([r["fresh"] for r in rows]).astype(np.float32))
            np.savez(folder / f"rollouts_{q:02d}.npz", **d)
            res = spread(fitted, [(policy, str(folder), q, s["learner"], seed * 1000 + q, k, K) for k in [None, *range(K)]], workers)
            net, var, ess = res[0]
            Z = np.empty(N)
            for k in range(K):
                Z[np.arange(N) % K == k] = res[1 + k]
            r2, ci = efficiency(y, Z)
            h |= dict(r2=r2, ci=ci, predicted=predicted(y.mean(), r2, nats) if binary else predicted_score(y.mean(), y.var(), r2, nats), usable=ess)
            st = torch.load(state, weights_only=False)
            st.parts.append((net, float(np.sqrt(2 * nats / var))))
            st.spent = 0.0
            tmp = folder / f"next.{os.getpid()}.tmp"
            torch.save(st, tmp)
            os.replace(tmp, folder / f"controller_{q + 1:02d}.pt")
        hist.append(h)
        tmp = folder / f"history.{os.getpid()}.tmp"
        tmp.write_text(json.dumps(hist))
        os.replace(tmp, log)                                        # last, because it marks the iteration as finished
        print(f"{name} iteration {q}: score {h['score']:.3f} ± {h['se']:.3f}, {h['nats']:.1f} nats" + (f", efficiency {h['r2']:.4f}, predicts {h['predicted']:.3f}, data worth {h['usable']:.1f} iterations" if "r2" in h else "")
              + f"  [{(time.time() - t0) / 60:.0f} min]", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(policy=policy, setting=setting, seed=seed, **s, history=hist), indent=1))


def test(cfg, policy, setting, seed, workers):
    """The final controller on the initial states (and the fresh noise) of ``reference``: {"seed", "rollouts"}."""
    name, ref = f"{policy}__{setting}__s{seed}", cfg["reference"]
    out = ROOT / "results" / f"{cfg['name']}_test" / f"{name}.json"
    if out.exists() or not (ROOT / "results" / cfg["name"] / f"{name}.json").exists():
        return
    Q = {**cfg["common"], **cfg["settings"][setting]}["iterations"]
    state = ROOT / "artifacts/phase3" / cfg["name"] / name / f"controller_{Q:02d}.pt"
    res = spread(block, [(policy, ref["seed"], b, str(state)) for b in np.array_split(np.arange(ref["rollouts"]), 4 * workers)], workers)
    y = np.array([r["score"] for part, _ in res for r in part], float)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(policy=policy, setting=setting, seed=seed, rollouts=len(y), score=float(y.mean()), se=float(y.std(ddof=1) / len(y) ** 0.5), nats=sum(z for _, z in res) / len(y)), indent=1))
    print(f"{name}: test {y.mean():.3f} ± {y.std() / len(y) ** 0.5:.3f}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config"); ap.add_argument("stage", choices=("run", "test")); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--policies", nargs="*"); ap.add_argument("--settings", nargs="*")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    for seed in cfg["seeds"]:
        for p in a.policies or cfg["policies"]:
            for s in a.settings or cfg["settings"]:
                (run if a.stage == "run" else test)(cfg, p, s, seed, a.workers)


if __name__ == "__main__":
    main()
