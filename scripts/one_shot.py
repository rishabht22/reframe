"""Controllers learned once from recorded episodes of the frozen policy, tested on fresh starts.

    python scripts/one_shot.py configs/phase3/x5_one_shot.json --workers 4

Results: results/<name>/<policy>__<controller>.json.  Finished files are skipped.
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


def fitted(gen, policy, cfg, what, seed):
    """Judges and shifts are fitted once per policy and kept in artifacts/."""
    import pickle

    import torch
    from energy_profile import episodes
    from reframe.luck.judge import Judge, Logs, Shift
    f = ROOT / "artifacts" / "phase3" / cfg["name"] / f"{policy}__{what}__{seed}.pt"
    if f.exists():
        return torch.load(f, weights_only=False)
    logs = Logs(gen, episodes(cfg["logs"], policy), seed=seed)
    r = logs.residual()
    m = Shift(logs, r, seed=seed) if what == "shift" else Judge(logs, what, r, seed=seed)
    keep = dict(vars(logs))
    for k in ("gen", "x", "a", "S", "y", "start", "t", "obs", "row", "end"):        # large arrays are not needed to act
        logs.__dict__.pop(k, None)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(f".{os.getpid()}.tmp")
    torch.save(m, tmp); os.replace(tmp, f)
    logs.__dict__.update(keep)
    return m


def one(job):
    from reframe.fastsim import rollout as ro
    policy, name, cfg = job
    out = ROOT / "results" / cfg["name"] / f"{policy}__{name}.json"
    if out.exists():
        return None
    c, t = cfg["controllers"][name], time.time()
    gen, sim = ro.make(policy, 8)
    if c["kind"] == "scale":
        rule = ro.scale(c["value"])
    else:
        m = fitted(gen, policy, cfg, c["kind"], cfg.get("fit_seed", 0))
        m.logs.gen = gen
        rule = m.rule(c["size"]) if c["kind"] == "shift" else m.chooser(c["n"], np.random.default_rng([cfg["seed"], c["n"]]), c.get("tilt", np.inf))
    rows = ro.run_episodes(gen, sim, cfg["seed"], range(cfg["episodes"]), rule)
    y = [r["success"] for r in rows]
    cost = getattr(rule, "spent", None)
    res = dict(policy=policy, controller=name, **c, seed=cfg["seed"], episodes=len(y), success=float(np.mean(y)), nats_per_episode=None if cost is None else cost / len(y),
               outcomes="".join("1" if v else "0" for v in y), length=float(np.mean([r["length"] for r in rows])))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res))
    return f"{policy:26s} {name:14s} success {res['success']:.3f}  nats {res['nats_per_episode'] or 0:7.2f}  {time.time() - t:.0f} s"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--policies", nargs="*")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    pol = a.policies or cfg["policies"]
    with get_context("spawn").Pool(a.workers, maxtasksperchild=1) as pool:
        first = {k: n for n, k in reversed([(n, c["kind"]) for n, c in cfg["controllers"].items()])}       # fit each kind once before its other uses
        for stage in ([n for n in cfg["controllers"] if n in first.values()], [n for n in cfg["controllers"] if n not in first.values()]):
            for r in pool.imap_unordered(one, [(p, n, cfg) for p in pol for n in stage], chunksize=1):
                if r:
                    print(r, flush=True)


if __name__ == "__main__":
    main()
