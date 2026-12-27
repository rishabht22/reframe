#!/usr/bin/env python3
"""Trained steering controllers with less noise around their learned mean: the candidates are drawn from N(G(s), v^2 I) instead of N(G(s), I).

    python scripts/smaller_noise.py configs/phase3/<name>.json [--workers 1] [--policies ...]

The configuration: {"name", "seed", "controllers": [[policy, file], ...], "scales": [1.0, 0.7, ...], "rollouts": {policy: number}}.  All scales use the same initial states and the same fresh noise.
Results: results/<name>/<policy>__<file name>.json, one entry per scale; finished ones are skipped.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import numpy as np  # noqa: E402
from path import spread  # noqa: E402


def block(a):
    import torch

    from reframe.fastsim import rollout as ro
    policy, seed, episodes, file, v = a
    gen, sim = ro.make(policy, 8)
    rule = torch.load(file, weights_only=False)
    rule.gen, rule.spent, rule.kept, own = gen, 0.0, None, rule.candidates

    def candidates(eps, S):
        w, u = own(eps, S)
        G = rule.mean(S)
        G = G[:, None] if np.ndim(G) else 0.0
        return (G + v * (w - G)).astype(np.float32), u
    rule.candidates = candidates
    return [(r["episode"], float(r["score"]), int(r["length"])) for r in ro.run_episodes(gen, sim, seed, episodes, rule)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config"); ap.add_argument("--workers", type=int, default=1); ap.add_argument("--policies", nargs="*")
    a = ap.parse_args()
    cfg, t0 = json.loads(Path(a.config).read_text()), time.time()
    for p, file in cfg["controllers"]:
        if a.policies and p not in a.policies:
            continue
        name = f"{p}__{Path(file).stem}"
        out = ROOT / "results" / cfg["name"] / f"{name}.json"
        done = json.loads(out.read_text()) if out.exists() else dict(policy=p, controller=file, seed=cfg["seed"], results={})
        for v in cfg["scales"]:
            if str(v) in done["results"]:
                continue
            N = cfg["rollouts"][p]
            rows = sorted(r for part in spread(block, [(p, cfg["seed"], b, str(ROOT / file), v) for b in np.array_split(np.arange(N), 4 * a.workers)], a.workers) for r in part)
            y = np.array([r[1] for r in rows])
            done["results"][str(v)] = dict(score=float(y.mean()), se=float(y.std(ddof=1) / N ** 0.5), length=float(np.mean([r[2] for r in rows])), outcomes=[round(float(q), 2) for q in y])
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(done))
            print(f"{name}: noise {v}: {y.mean():.3f} ± {y.std(ddof=1) / N ** 0.5:.3f}  [{(time.time() - t0) / 60:.0f} min]", flush=True)


if __name__ == "__main__":
    main()
