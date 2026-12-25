"""Steer, record, repeat: the one-shot shift applied several times.

    python scripts/rounds.py configs/phase3/<name>.json --workers 4

Round r runs E episodes with noise eps + mu_1(s) + ... + mu_r(s), records the fresh noise eps, fits the next shift to these episodes alone, and scales it to a fixed dose.
After every round the steered policy is just another frozen policy with Gaussian noise, so the law applies again.  Results: results/<name>/<policy>__<rule>__s<seed>.json.
"""
import argparse
import json
import os
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


class Stack:
    """Sum of shifts, each scaled to its dose."""

    timed = True

    def __init__(self):
        self.parts, self.spent, self.last = [], 0.0, 0.0

    def __call__(self, obs, eps, first, t):
        w = eps.copy()
        for m, lam in self.parts:
            mu = m(m.logs.state(obs, t)) * lam
            w += mu
        self.spent += 0.5 * float(((w - eps) ** 2).sum())
        return w


def run_block(a):
    """One worker's share of the episodes of a round."""
    import torch
    from reframe.fastsim import rollout as ro
    policy, seed, episodes, state, repeats = a
    gen, sim = ro.make(policy, 8)
    stack = torch.load(state, weights_only=False) if state else Stack()
    for m, _ in stack.parts:
        m.logs.gen = gen
    stack.spent = 0.0
    rows = ro.run_episodes(gen, sim, seed, episodes, stack, record=True, repeats=repeats)
    return rows, stack.spent




def main():
    import torch
    from reframe.generators.registry import load_generator
    from reframe.luck import families
    from reframe.luck.judge import Logs
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    for policy in cfg["policies"]:
        for name, rule in cfg["rules"].items():
            for seed in cfg["seeds"]:
                out = ROOT / "results" / cfg["name"] / f"{policy}__{name}__s{seed}.json"
                if out.exists():
                    continue
                t0, gen, stack, hist, total = time.time(), load_generator(policy), Stack(), [], 0
                folder = ROOT / "artifacts" / "phase3" / cfg["name"]; folder.mkdir(parents=True, exist_ok=True)
                state = None
                E, R = rule["episodes"], 1
                with get_context("spawn").Pool(a.workers) as pool:
                    for q in range(cfg["rounds"] + 1):
                        blocks = [(policy, seed * 100 + q, b, state, R) for b in np.array_split(np.arange(E), a.workers)]
                        res = pool.map(run_block, blocks, chunksize=1)
                        rows, spent = sum((r for r, _ in res), []), sum(s for _, s in res)
                        score = np.array([r["score"] for r in rows], float)
                        hist.append(dict(round=q, episodes_before=q * E, steps_before=total, score=float(score.mean()), se=float(score.std(ddof=1) / np.sqrt(len(score))), nats=spent / len(rows)))
                        total += int(sum(r["length"] for r in rows))
                        print(f"{policy} {name} s{seed} round {q}: score {score.mean():.3f} ± {hist[-1]['se']:.3f}, {hist[-1]['nats']:.1f} nats from the frozen policy, {hist[-1]['steps_before']} steps used, {time.time() - t0:.0f} s", flush=True)
                        if q == cfg["rounds"]:
                            break
                        n = [len(r["obs"]) for r in rows]
                        d = dict(obs=np.concatenate([r["obs"] for r in rows]).astype(np.float32), noise=np.concatenate([r["fresh"] for r in rows]), reward=np.concatenate([r["reward"] for r in rows]),
                                 row=np.repeat(np.arange(len(rows)), n), step=np.concatenate([np.arange(k) for k in n]), start=np.arange(len(rows)), score=score, success=score)
                        L = Logs(gen, d, seed=seed)
                        m = families.fit(rule["family"], gen, L, L.residual(later=max(1, round(16 / gen.spec.execute))), np.arange(len(L.y)), seed=seed)
                        var = float((m(L.S) ** 2).sum() / len(rows))
                        families.slim(L)
                        stack.parts.append((m, float(np.sqrt(2 * rule["dose"] / var))))
                        state = str(folder / f"{policy}__{name}__s{seed}__r{q}.pt")
                        torch.save(stack, state)
                out.parent.mkdir(parents=True, exist_ok=True)
                tmp = out.with_suffix(f".{os.getpid()}.tmp")
                tmp.write_text(json.dumps(dict(policy=policy, rule=name, **rule, seed=seed, history=hist, seconds=round(time.time() - t0))))
                os.replace(tmp, out)


if __name__ == "__main__":
    main()
