#!/usr/bin/env python3
"""Which part of its random noise does a frozen policy need?  Rollouts with the noise confined to a few directions, no training.

  python scripts/noise_parts.py --config configs/redesign/c3_noise_parts.json [--workers 4]

Config: {"name", "policies": {name: {"ckpt", "interfaces" (folder), "rule" (config with the phase rule)}}, "conditions": {condition:
{"keep": basis} or {"drop": basis} or {"drop_random": seed} or {"scale": 0}}, "seed", "episodes"}.  "keep" replaces the noise eps by its part inside the k directions
of that interface, U U^T eps, and "drop" by the rest.  "drop_random" drops four random directions drawn with that seed.  Every condition of a policy meets the same initial states and the same eps.
Writes results/<name>/<policy>_<condition>.json, then results/<name>/table.json with 95% Wilson intervals.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import numpy as np  # noqa: E402

from reframe.paths import ROOT  # noqa: E402


def noise_filter(cond, folder, d=28):
    """[d, d] matrix that maps the sampled noise to the noise the policy receives."""
    if "scale" in cond:
        return cond["scale"] * np.eye(d)
    if "drop_random" in cond:
        U = np.linalg.qr(np.random.default_rng(cond["drop_random"]).standard_normal((d, 4)))[0]
        return np.eye(d) - U @ U.T
    from reframe.phase.interface import SteeringInterface
    U = SteeringInterface.load(ROOT / "interfaces" / folder / f"{cond.get('keep', cond.get('drop'))}.npz").U[0]
    return U @ U.T if "keep" in cond else np.eye(d) - U @ U.T


class LiftDetector:
    """Was the object raised by more than ``lift`` after it had come to rest?  Square drops its nut from 6 cm above the table at the start of every episode."""

    def __init__(self, rest_z, lift):
        self.limit, self.settled, self.lifted = rest_z + lift, False, False

    def update(self, height):
        self.settled |= bool(height <= self.limit)
        self.lifted |= bool(self.settled and height > self.limit)


def rollouts(cfg, policy, condition, dst):
    import torch
    torch.set_num_threads(1)
    from reframe.envs import RobomimicLowdimEnv
    from reframe.experiments.seeding import SeedStreamsV2
    from reframe.generators import load_generator, max_episode_steps, task_of
    p = cfg["policies"][policy]
    rule = json.loads((REPO / p["rule"]).read_text())["phase_rule"]
    gen, streams = load_generator(p["ckpt"], ddim_steps=8), SeedStreamsV2(cfg["seed"], f"{p['ckpt']}|{cfg['name']}")
    env, P, rows = RobomimicLowdimEnv(task_of(p["ckpt"]), max_episode_steps(p["ckpt"])), torch.as_tensor(noise_filter(cfg["conditions"][condition], p["interfaces"]), dtype=torch.float32), []
    for e in range(cfg["episodes"]):
        obs, noise, lift, path = env.reset(streams.int_seed("evaluation", e, 0)), streams.stream("evaluation", e, 1), LiftDetector(rule["rest_z"], rule["lift"]), 0.0
        lift.update(obs[11])
        while not env.done:
            for a in gen.decode(torch.as_tensor(obs, dtype=torch.float32)[None], (P @ noise.randn(28))[None])[0].numpy().astype(np.float64):
                last, res = obs, env.step(a)
                obs = res.obs
                path += float(np.linalg.norm(obs[:3] - last[:3]))
                lift.update(obs[11])
                if env.done:
                    break
        rows.append(dict(success=bool(res.success), lifted=lift.lifted, steps=env.t, hand_path_m=round(path, 3)))
    code = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(dict(policy=policy, condition=condition, setting=cfg["conditions"][condition], seed=cfg["seed"], commit=code, checkpoint_sha256=gen.checkpoint_sha256, episodes=rows)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--child", nargs=2, help=argparse.SUPPRESS)
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    out = lambda p, c: REPO / "results" / cfg["name"] / f"{p}_{c}.json"
    if a.child:
        return rollouts(cfg, *a.child, out(*a.child))
    jobs = [(p, c) for p in cfg["policies"] for c in cfg["conditions"]]
    todo, running = [j for j in jobs if not out(*j).exists()], {}
    while todo or running:
        while todo and len(running) < a.workers:
            j = todo.pop(0)
            running[j] = subprocess.Popen([sys.executable, __file__, "--config", a.config, "--child", *j])
        time.sleep(1)
        for j in [j for j, q in running.items() if q.poll() is not None]:
            del running[j]
            print(time.strftime("%H:%M:%S"), *j, np.mean([r["success"] for r in json.loads(out(*j).read_text())["episodes"]]) if out(*j).exists() else "FAILED", flush=True)
    from reframe.experiments.stats import wilson_interval
    table = {}
    for p, c in jobs:                                                            # a missing file is an error
        rows = json.loads(out(p, c).read_text())["episodes"]
        n, k, g = len(rows), sum(r["success"] for r in rows), sum(r["lifted"] for r in rows)
        table.setdefault(p, {})[c] = dict(n=n, success=k / n, success_ci95=list(wilson_interval(k, n)), lifted=g / n, lifted_ci95=list(wilson_interval(g, n)), hand_path_m=float(np.median([r["hand_path_m"] for r in rows])))
    out("table", "x").with_name("table.json").write_text(json.dumps(dict(config=cfg, table=table), indent=1))
    for p, rows in table.items():
        for c, r in rows.items():
            print(f"{p:10s} {c:18s} success {r['success']:.3f}  lifted {r['lifted']:.3f}  path {r['hand_path_m']:.2f} m")


if __name__ == "__main__":
    main()
