#!/usr/bin/env python3
"""Are PPO's updates unrelated to each other?  Measured directly, with and without the momentum of the optimiser.

    python scripts/persistence.py configs/phase3/<name>.json [--workers 2]

A walk of K steps of size delta per decision costs K delta nats if the steps are unrelated, and K delta (1 + 2 sum_j C_j) if step k and step k + j still share a part C_j of their direction.
This script trains exactly like scripts/train_matrix.py, but after every update it also evaluates the shift of the noise on a fixed set of states (recorded episodes of the frozen policy).
C_j is the average inner product of two updates j apart, relative to their squared length.  "beta1" is the momentum of Adam; 0.9 is the default and what all other runs use.
Writes results/<name>/<setting>__d<delta>__b<beta1>__s<seed>.json; finished runs are skipped.
"""
import argparse
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]


def memory(steps, lags=20):
    """steps [K, ...]: successive changes.  Returns C_1..C_lags, relative to the mean squared length."""
    d = steps.reshape(len(steps), -1).astype(np.float64)
    size = (d ** 2).sum(1).mean()
    return [float((d[:-j] * d[j:]).sum(1).mean() / size) for j in range(1, min(lags, len(d) - 1) + 1)]


def stretch(steps):
    """Squared length of the whole path divided by the sum of the squared lengths of its steps: 1 for unrelated steps."""
    d = steps.reshape(len(steps), -1).astype(np.float64)
    return float((d.sum(0) ** 2).sum() / (d ** 2).sum())


def one(job):
    import torch

    from reframe.fastsim.rollout import make
    from reframe.luck import train as tr
    from reframe.steering.ppo import PPO
    cfg, setting, delta, beta, seed = job
    out = ROOT / "results" / cfg["name"] / f"{setting}__d{delta}__b{beta}__s{seed}.json"
    if out.exists():
        return None
    policy, path, n_steps = cfg["settings"][setting], [], []
    gen, sim = make(policy, 8)
    d = np.load(ROOT / "artifacts" / "phase3" / cfg["states"] / f"{policy}.npz")
    i = np.random.default_rng(0).choice(len(d["obs"]), 1024, replace=False)
    probe = gen.normalize_obs(torch.as_tensor(d["obs"][i], dtype=torch.float32))

    class Watched(PPO):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            for g in self.opt_actor.param_groups:
                g["betas"] = (beta, g["betas"][1])
            self.look()

        @torch.no_grad()
        def look(self):
            path.append(self.actor(probe).numpy().copy())

        def update(self, *a, **k):
            r = super().update(*a, **k)
            self.look(); n_steps.append(r["n_actor_steps"])
            return r
    tr.PPO = Watched                                                # the learner that train() creates
    r = tr.train(gen, sim, np.eye(gen.spec.noise_dim), tr.TrainConfig(policy=policy, seed=seed, target_kl=delta, **cfg["train"]))
    steps = np.diff(np.stack(path), axis=0)
    T = json.loads((ROOT / cfg["decisions"].format(policy=policy)).read_text())["decisions_per_episode"]
    tr.write(out, dict(setting=setting, delta=delta, beta1=beta, seed=seed, expected=len(steps) * delta * T, cost=r["evals"][-1]["cost"], memory=memory(steps), stretch=stretch(steps),
                       gradient_steps=float(np.mean(n_steps)), start=r["start"], final=r["final"], config=r["config"], log=r["log"]))
    return f"{out.stem:44s} expected {len(steps) * delta * T:6.1f} nats, paid {r['evals'][-1]['cost']:6.1f}, C1 {memory(steps)[0]:+.2f}, stretch {stretch(steps):.2f}, {np.mean(n_steps):.0f} gradient steps  {r['start']:.2f} -> {r['final']:.2f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config"); ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    jobs, t = [(cfg, s, d, b, seed) for seed in cfg["seeds"] for s in cfg["settings"] for d in cfg["limits"] for b in cfg["beta1"]], time.time()
    with get_context("spawn").Pool(a.workers, maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(one, jobs, chunksize=1):
            if r:
                print(f"[{(time.time() - t) / 60:.0f} min] {r}", flush=True)


if __name__ == "__main__":
    main()
