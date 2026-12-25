"""Test of the efficiency law: run controllers at fixed doses on fresh starts and compare with what the recordings predicted (results/x7_law).

    python scripts/deploy.py configs/phase3/x8_deploy.json --workers 4 [--policies ...]

A controller is a judge fitted on all recorded starts; its strength is set so that its expected cost on the recordings equals the dose (nats per episode).
Results: results/<name>/<policy>__<judge>__c<dose>.json.  Finished files are skipped.
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def fit(policy, judge, cfg):
    """Judge, and the variance of its summed score per frozen episode; kept in artifacts/."""
    import torch
    from energy_profile import episodes
    from reframe.generators.registry import load_generator
    from reframe.luck.judge import Judge, Logs, Shift
    from reframe.phase.response import ranking_matrix, responses, top_basis
    torch.set_num_threads(1)
    f = ROOT / "artifacts" / "phase3" / cfg["name"] / f"{policy}__{judge}.pt"
    if f.exists():
        return
    gen, r = load_generator(policy), np.random.default_rng(0)
    L = Logs(gen, episodes(cfg["logs"], policy))
    N, D, E = len(L.y), L.x.shape[1], L.row.max() + 1
    target = L.residual()
    if judge in ("action", "noise"):
        m = Judge(L, judge, target)
        i = r.choice(N, min(12000, N), replace=False)
        alt = r.standard_normal((len(i), 16, D)).astype(np.float32)
        z = alt if judge == "noise" else L.actions(np.repeat(L.obs[i], 16, 0), alt.reshape(-1, D)).reshape(len(i), 16, -1)
        var = float(m(L.S[i], z).var(1, ddof=1).mean() * N / E)
    else:
        U = None
        if judge != "shift":
            i = r.choice(N, min(1024, N), replace=False)
            kind = judge.split("_")[1][:-1]
            U = np.linalg.qr(r.standard_normal((D, 4)))[0] if kind == "random" else top_basis(ranking_matrix(responses(gen, L.obs[i], L.x[i]), kind, gen.spec.action_dim), 4)
        m = Shift(L, target, U=U)
        var = float((m(L.S) ** 2).sum() / E)
    for k in ("gen", "x", "a", "S", "y", "start", "t", "obs", "row", "end"):
        L.__dict__.pop(k)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(f".{os.getpid()}.tmp")
    torch.save(dict(judge=m, variance=var), tmp); os.replace(tmp, f)


def one(job):
    import torch
    from reframe.fastsim import rollout as ro
    from reframe.generators.registry import task_of
    policy, judge, dose, cfg = job
    out = ROOT / "results" / cfg["name"] / (f"{policy}__frozen.json" if judge == "frozen" else f"{policy}__{judge}__c{dose}.json")
    if out.exists():
        return None
    t = time.time()
    if judge == "fit":
        fit(policy, dose, cfg)
        return f"{policy:26s} fitted {dose:16s} {time.time() - t:.0f} s"
    gen, sim = ro.make(policy, 8)
    if judge == "frozen":
        rule = ro.scale(1.0)
    else:
        d = torch.load(ROOT / "artifacts" / "phase3" / cfg["name"] / f"{policy}__{judge}.pt", weights_only=False)
        m, lam = d["judge"], float(np.sqrt(2 * dose / d["variance"]))
        m.logs.gen = gen
        rule = m.chooser(cfg["candidates"], np.random.default_rng([cfg["seed"], int(dose * 1000)]), lam) if judge in ("action", "noise") else m.rule(lam * m.size)
    n = cfg["episodes"].get(task_of(policy), cfg["episodes"]["default"])
    rows = ro.run_episodes(gen, sim, cfg["seed"], range(n), rule)
    y = [r["success"] for r in rows]
    res = dict(policy=policy, judge=judge, dose=dose, seed=cfg["seed"], episodes=n, success=float(np.mean(y)), cost=getattr(rule, "spent", 0.0) / n, outcomes="".join("1" if v else "0" for v in y))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res))
    return f"{policy:26s} {judge:16s} dose {dose}  success {res['success']:.3f}  cost {res['cost']:.2f} nats  {time.time() - t:.0f} s"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--policies", nargs="*")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    pol = a.policies or cfg["policies"]
    with get_context("spawn").Pool(a.workers, maxtasksperchild=1) as pool:
        for jobs in ([(p, "fit", j, cfg) for p in pol for j in cfg["judges"]], [(p, "frozen", 0, cfg) for p in pol] + [(p, j, c, cfg) for p in pol for c in cfg["doses"] for j in cfg["judges"]]):
            for r in pool.imap_unordered(one, jobs, chunksize=1):
                if r:
                    print(r, flush=True)


if __name__ == "__main__":
    main()
