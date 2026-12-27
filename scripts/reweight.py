#!/usr/bin/env python3
"""Trained steering controllers with other weights for their critics: all weights scaled ("all"), or only the newest critic with a share of the total weight ("newest").

    python scripts/reweight.py configs/phase3/<name>.json [--workers 1] [--controllers 0 2 ...]

A controller of scripts/iterate.py is a weighted sum of the critics of all iterations.  The configuration: {"name", "seed", "controllers": [{"policy", "file", "rollouts", "variants": [["all", 1.0], ["newest", 0.5], ...]}, ...]}.
All variants use the same initial states and the same fresh noise.  Results: results/<name>/<policy>__<run>__<file name>.json, one entry per variant; finished ones are skipped.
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


def reweighted(weights, kind, factor, members=3):
    """New weights of all networks.  "newest": the last ``members`` networks share ``factor`` times the sum of all weights, the others get zero."""
    w = np.asarray(weights, np.float32)
    if kind == "all":
        return w * np.float32(factor)
    out = np.zeros_like(w)
    out[-members:] = factor * w.sum() / members
    return out


def block(a):
    import torch

    from reframe.fastsim import rollout as ro
    policy, seed, episodes, file, kind, factor = a
    gen, sim = ro.make(policy, 8)
    rule = torch.load(file, weights_only=False)
    rule.gen, rule.spent, rule.kept, rule.weights = gen, 0.0, None, reweighted(rule.weights, kind, factor)
    return [(r["episode"], float(r["score"]), int(r["length"])) for r in ro.run_episodes(gen, sim, seed, episodes, rule)], rule.spent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config"); ap.add_argument("--workers", type=int, default=1); ap.add_argument("--controllers", nargs="*", type=int)
    a = ap.parse_args()
    cfg, t0 = json.loads(Path(a.config).read_text()), time.time()
    for i in a.controllers if a.controllers is not None else range(len(cfg["controllers"])):
        c = cfg["controllers"][i]
        name, N = f"{c['policy']}__{c['file'].split('/')[2]}__{Path(c['file']).stem}", c["rollouts"]
        out = ROOT / "results" / cfg["name"] / f"{name}.json"
        done = json.loads(out.read_text()) if out.exists() else dict(policy=c["policy"], controller=c["file"], seed=cfg["seed"], results={})
        for kind, f in c["variants"]:
            key = f"{kind} {f}"
            if key in done["results"]:
                continue
            res = spread(block, [(c["policy"], cfg["seed"], b, str(ROOT / c["file"]), kind, f) for b in np.array_split(np.arange(N), 4 * a.workers)], a.workers)
            rows = sorted(r for part, _ in res for r in part)
            y = np.array([r[1] for r in rows])
            done["results"][key] = dict(score=float(y.mean()), se=float(y.std(ddof=1) / N ** 0.5), nats=sum(z for _, z in res) / N, length=float(np.mean([r[2] for r in rows])), outcomes=[round(float(q), 2) for q in y])
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(done))
            print(f"{name}: {key}: {y.mean():.3f} ± {y.std(ddof=1) / N ** 0.5:.3f}, {done['results'][key]['nats']:.0f} nats from the frozen policy  [{(time.time() - t0) / 60:.0f} min]", flush=True)


if __name__ == "__main__":
    main()
