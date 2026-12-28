#!/usr/bin/env python3
"""The compiled simulator against robosuite: same policies, same starts, same noise.

    python scripts/compare_simulators.py configs/phase3/x14_simulators.json [--workers 4]

Every episode is run twice, once in each simulator.  They agree to a few 1e-5 until something touches; after that rounding decides which way a contact goes, so single episodes
can end differently and only the success rates have to agree.  With "controller" (folder of a run with {policy}) and "within" (simulator steps) in the configuration, the controller that
scripts/iterate.py had chosen within these steps acts in both simulators.  Writes results/<name>/<policy>.json with both outcomes per episode and the time per robot step.
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from final import within  # noqa: E402


def block(job):
    policy, lo, hi, seed, file = job
    from reframe.envs import RobomimicLowdimEnv
    from reframe.fastsim import rollout as ro
    from reframe.generators.registry import max_episode_steps, task_of
    gen, sim = ro.make(policy, 1)
    env, he, D, rows = RobomimicLowdimEnv(task_of(policy), max_episode_steps=max_episode_steps(policy)), gen.spec.execute, gen.spec.noise_dim, []
    rule = None
    if file:
        from final import load
        rule = load(gen, "steering", file)
    for e in range(lo, hi):
        row = dict(episode=e)
        for which in ("fast", "robosuite"):
            g, s = ro.rng(seed, "noise", e), ro.start_seed(seed, e)
            o = sim.reset(0, s) if which == "fast" else env.reset(s)
            t, steps, done = time.perf_counter(), 0, False
            first = [np.asarray(o)]
            while not done:
                x = g.standard_normal(D).astype(np.float32)[None]
                if rule is not None:
                    x = rule(np.asarray(o)[None], x, np.zeros_like(x), np.array([steps]))
                a = gen.decode(np.asarray(o)[None], x).numpy()[0, :he]
                if which == "fast":
                    r = sim.step_chunk(0, a)
                    o, steps, done, ok = r.obs, steps + r.steps, r.done, r.success
                else:
                    for u in a:
                        r = env.step(u)
                        o, steps, done, ok = r.obs, steps + 1, env.done, r.success
                        if done:
                            break
                first.append(np.asarray(o))
            row[which] = dict(success=bool(ok), steps=steps, seconds=time.perf_counter() - t)
            row.setdefault("obs", []).append(first)
        a, b = row.pop("obs")
        n = min(len(a), len(b))
        gap = np.abs(np.stack(a[:n]) - np.stack(b[:n])).max(1)
        row["same_until"] = int(np.argmax(gap > 1e-3)) * he if (gap > 1e-3).any() else None          # robot steps until an observation differs by more than 1e-3
        rows.append(row)
    return policy, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--policies", nargs="*")
    a = ap.parse_args()
    c = json.loads(Path(a.config).read_text())
    for p in a.policies or c["policies"]:
        out = ROOT / "results" / c["name"] / f"{p}.json"
        if out.exists():
            continue
        file = str(within(ROOT / c["controller"].format(policy=p), c["within"])) if "controller" in c else None
        jobs = [(p, i, min(i + 5, c["episodes"]), c["seed"], file) for i in range(0, c["episodes"], 5)]
        with get_context("spawn").Pool(a.workers) as pool:
            rows = sorted((r for _, q in pool.imap_unordered(block, jobs) for r in q), key=lambda r: r["episode"])
        f, r = (np.array([q[k]["success"] for q in rows], float) for k in ("fast", "robosuite"))
        d = f - r
        speed = {k: sum(q[k]["seconds"] for q in rows) / sum(q[k]["steps"] for q in rows) for k in ("fast", "robosuite")}
        res = dict(policy=p, seed=c["seed"], episodes=len(rows), fast=float(f.mean()), robosuite=float(r.mean()), difference=float(d.mean()), standard_error=float(d.std(ddof=1) / len(d) ** 0.5),
                   same_outcome=float((d == 0).mean()), seconds_per_step=speed, rows=rows)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res))
        print(p, {k: v for k, v in res.items() if k != "rows"}, flush=True)


if __name__ == "__main__":
    main()
