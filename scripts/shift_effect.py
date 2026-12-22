#!/usr/bin/env python3
"""What does a shift of the noise by one unit do, in physical terms, when it is confined to a few directions?

  python scripts/shift_effect.py --config configs/redesign/c2_shift_effect.json   # -> results/c2_shift_effect/result.json

At every decision of the recorded C1 episodes (never used to build the interfaces) the recorded noise w is shifted by U z, with z
drawn uniformly from the unit sphere, as a controller with mean shift |mu| = 1 would do.  Two numbers compare the shifted with the
original action chunk: whether the gripper command changes sign in any of the four steps, and how far the commanded hand
translation, summed over the four steps, moves.  Policy evaluations only, no simulator.
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import numpy as np  # noqa: E402
import torch  # noqa: E402

from reframe.generators import load_generator  # noqa: E402
from reframe.paths import REPO, ROOT, RUNS_ROOT  # noqa: E402
from reframe.phase.interface import SteeringInterface  # noqa: E402
from run_phase_response import rng_for  # noqa: E402

MM_PER_UNIT = 50.0            # robosuite's OSC_POSE controller: a translation command of 1 asks for 5 cm


def decode(gen, s, x, batch=4096):
    return np.concatenate([gen.decode(torch.as_tensor(s[i:i + batch]), torch.as_tensor(x[i:i + batch])).numpy() for i in range(0, len(x), batch)])


def effect(a, b):
    """Chunks [N, 4, 7] -> (gripper flips anywhere in the chunk, change of the commanded translation in mm)."""
    flip = ((a[:, :, 6] > 0) != (b[:, :, 6] > 0)).any(1)
    return flip, MM_PER_UNIT * np.linalg.norm((np.clip(a[:, :, :3], -1, 1) - np.clip(b[:, :, :3], -1, 1)).sum(1), axis=1)


def interval(per_episode, rng, n=2000):
    """95% interval of a mean over decisions, resampling whole episodes.  ``per_episode``: list of (sum, count)."""
    v = np.array(per_episode, float)
    b = v[rng.integers(len(v), size=(n, len(v)))].sum(1)
    return [float(q) for q in np.quantile(b[:, 0] / b[:, 1], (0.025, 0.975))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    cfg = json.loads(Path(ap.parse_args().config).read_text())
    torch.set_num_threads(1)
    out = dict(config=cfg, policies={})
    for p in cfg["policies"]:
        c1 = json.loads((REPO / "configs/redesign" / f"{p['rollouts']}.json").read_text())
        obs, noise, ep = [], [], []
        for e in range(c1["episodes"]):
            d = np.load(RUNS_ROOT / "phase_response" / p["rollouts"] / f"ep{e:04d}.npz")
            g = rng_for(c1["seed"], 1, e)
            obs.append(d["obs"]); noise.append(np.stack([g.standard_normal(28) for _ in d["obs"]])); ep += [e] * len(d["obs"])
        m = cfg["shifts_per_state"]
        s, w = (np.repeat(np.concatenate(v).astype(np.float32), m, 0) for v in (obs, noise))
        ep = np.repeat(ep, m)
        gen = load_generator(c1["ckpt"], ddim_steps=8)
        base, row = decode(gen, s, w), {}
        for name in cfg["interfaces"]:
            U = SteeringInterface.load(ROOT / "interfaces" / p["interfaces"] / f"{name}.npz").U[0]
            z = np.random.default_rng([cfg["seed"], U.shape[1]]).standard_normal((len(s), U.shape[1]))
            shift = cfg["shift"] * z / np.linalg.norm(z, axis=1, keepdims=True) @ U.T
            flip, mm = effect(base, decode(gen, s, (w + shift).astype(np.float32)))
            boot = np.random.default_rng([cfg["seed"], 1])          # the same resampled episodes for every interface
            row[name] = {k: dict(mean=float(v.mean()), ci95=interval([(v[ep == e].sum(), (ep == e).sum()) for e in np.unique(ep)], boot))
                         for k, v in (("flip", flip), ("arm_mm", mm))}
        out["policies"][p["rollouts"]] = dict(decisions=len(s) // m, checkpoint_sha256=gen.checkpoint_sha256, interfaces=row)
        for n, r in row.items():
            print(f"{p['rollouts']:14s} {n:12s} gripper flips {100 * r['flip']['mean']:5.1f}% {np.round(100 * np.array(r['flip']['ci95']), 1)}"
                  f"   arm {r['arm_mm']['mean']:5.2f} mm {np.round(r['arm_mm']['ci95'], 2)}")
    dst = REPO / "results" / cfg["name"] / "result.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
