"""Run the controllers saved by scripts/measure.py at fixed doses on fresh starts.

    python scripts/deploy.py configs/phase3/<name>.json --workers 4 [--policies ...]

The dose is the expected cost in nats per episode; strength = sqrt(2 dose / variance of the summed score).  The two controllers of a family (one per half of the
recordings) run half of the episodes each.  Results: results/<deployment>/<policy>__<family>__c<dose>.json, results/<deployment>/<policy>__frozen.json.
"""
import argparse
import json
import os
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def one(job):
    import torch
    from reframe.fastsim import rollout as ro
    from reframe.generators.registry import task_of
    policy, fam, dose, cfg = job
    c, t = cfg["deployment"], time.time()
    out = ROOT / "results" / c["name"] / (f"{policy}__{fam}.json" if dose is None else f"{policy}__{fam}__c{dose:g}.json")
    if out.exists():
        return None
    gen, sim = ro.make(policy, 8)
    n = c["episodes"].get(task_of(policy), c["episodes"]["default"])
    if dose is None:
        cost = 0.0 if fam == "frozen" else None
        rows = ro.run_episodes(gen, sim, c["seed"], range(n), ro.scale(1.0 if fam == "frozen" else 0.5))
    else:
        rows, spent = [], 0.0
        for f, eps in ((0, range(0, n // 2)), (1, range(n // 2, n))):
            d = torch.load(ROOT / "artifacts" / "phase3" / cfg["name"] / f"{policy}__{fam}__f{f}.pt", weights_only=False)
            assert d["checkpoint_sha256"] == gen.checkpoint_sha256
            m, lam = d["judge"], float(np.sqrt(2 * dose / d["variance"]))
            m.logs.gen = gen
            rule = m.chooser(c["candidates"], np.random.default_rng([c["seed"], f, int(dose * 1000)]), lam) if fam in ("action", "noise") else m.rule(lam * m.size)
            rows += ro.run_episodes(gen, sim, c["seed"], eps, rule)
            spent += rule.spent
        cost = spent / n
    y = [r["score"] for r in rows]
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(dict(policy=policy, family=fam, dose=dose, seed=c["seed"], episodes=n, score=float(np.mean(y)), cost=cost, scores=[round(float(v), 4) for v in y],
                                   length=float(np.mean([r["length"] for r in rows])))))
    os.replace(tmp, out)
    return f"{policy:26s} {fam:16s} dose {'-' if dose is None else dose}  score {np.mean(y):.3f}  cost {cost if cost is not None else float('nan'):.2f}  {time.time() - t:.0f} s"


def main():
    from reframe.luck.families import available
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--policies", nargs="*")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    c, t = cfg["deployment"], time.time()
    jobs = []
    for p in a.policies or cfg["policies"]:
        jobs += [(p, "frozen", None, cfg)] + ([(p, "half_noise", None, cfg)] if c.get("half_noise") else [])
        jobs += [(p, f, dose, cfg) for dose in c["doses"] for f in available(p, c["families"])]
    with get_context("spawn").Pool(a.workers, maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(one, jobs, chunksize=1):
            if r:
                print(f"[{(time.time() - t) / 60:.0f} min] {r}", flush=True)


if __name__ == "__main__":
    main()
