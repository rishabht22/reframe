#!/usr/bin/env python3
"""Evaluate finished controllers again: under an error in the observed object position, or to record paths.

  python scripts/replay_controllers.py --config configs/redesign/<name>.json [--workers 4]

Config: {"name", "source" (config of a finished matrix), "methods" (names in it, plus "frozen"), "seeds", "episodes",
"conditions": {condition: {"object_error_mm": 10, "noise_scale": 0, "drop_noise": "own"}}}, all optional; "more_seeds" {method: [...]} adds seeds for some methods.  Every controller meets the evaluation episodes and noise of its own training
run, so methods stay paired.  Nothing is trained.  An object-position error is one horizontal offset per episode, of fixed length
and random direction, added to what the policy and the controller observe; the simulator and the success check are unchanged.
"noise_scale" multiplies the random part of the noise: 0 leaves only the learned shift, and for the frozen policy no noise at all.
"drop_noise" removes the random part only inside k directions: "own" means those the controller steers, otherwise the name of a method in the source.
Writes one compact file per controller and condition to results/<name>/ and the observed paths to artifacts/runs/replay/<name>/.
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

from reframe.paths import RUNS_ROOT  # noqa: E402

EEF, QUAT, OBJ, REL = slice(0, 3), slice(3, 7), slice(9, 12), slice(16, 19)      # of the 23 observation entries


def shift_object(obs, offset):
    """The observation as it would be if the object stood ``offset`` (world frame) away from where it is."""
    from scipy.spatial.transform import Rotation
    o = np.array(obs, dtype=np.float64)
    o[OBJ] += offset
    o[REL] += Rotation.from_quat(o[QUAT]).inv().apply(offset)                    # relative position is in the hand frame
    return o


def load_controller(run_dir):
    """(config, generator, function (obs, eps) -> chunk) of a finished run."""
    import torch
    from reframe.experiments.adapt import AdaptConfig, load_registry_generator
    from reframe.steering.networks import build_networks
    from reframe.steering.policy import load_steering
    cfg = AdaptConfig.from_dict(json.loads((run_dir / "run_start.json").read_text())["config"])
    gen = load_registry_generator(cfg)
    steer = load_steering(gen.spec.noise_dim, cfg.U_path, cfg.T_path)
    actor, _ = build_networks(gen.spec.obs_dim, steer.k, 0, cfg.ppo.actor_hidden, cfg.ppo.critic_hidden, cfg.ppo.learn_std, cfg.ppo.init_log_std)
    actor.load_state_dict(torch.load(run_dir / "ckpt.pt", map_location="cpu", weights_only=False)["ppo"]["actor"])

    @torch.no_grad()
    def act(obs, eps, steered=True):
        o = torch.as_tensor(obs, dtype=torch.float32)[None]
        s = gen.normalize_obs(o)
        x = steer.native(steer.compose(actor(s), actor.std_log(), eps[None])[0], s) if steered else eps[None]
        return gen.decode(o, x)[0].numpy().astype(np.float64)
    return cfg, gen, act


def outside(run_dir):
    """[d, d] matrix that removes the part of the noise inside the directions steered by a finished run."""
    U = np.load(json.loads((run_dir / "run_start.json").read_text())["config"]["U_path"])
    return np.eye(len(U)) - U @ U.T


def replay(cfg, method, seed, condition, dst, paths):
    import torch
    torch.set_num_threads(1)
    from reframe.envs import RobomimicLowdimEnv
    from reframe.experiments.adapt import get_reward
    from reframe.experiments.seeding import SeedStreamsV2
    from reframe.generators import max_episode_steps, task_of
    src = json.loads((REPO / cfg["source"]).read_text())
    frozen = method == "frozen"
    run_dir = RUNS_ROOT / "steer" / src["name"] / f"{next(iter(src['methods'])) if frozen else method}_s{seed}"
    run, gen, act = load_controller(run_dir)
    streams = SeedStreamsV2(run.seed, f"{run.ckpt}|{run.reward_id}")
    env, fn = RobomimicLowdimEnv(task_of(run.ckpt), max_episode_steps(run.ckpt)), get_reward(run.reward_id, run.job_role)
    d = gen.spec.noise_dim if run.residual_scale is None else gen.spec.noise_dim // 2       # a residual controller acts without its exploration noise
    drop, P = cfg["conditions"][condition].get("drop_noise"), torch.eye(gen.spec.noise_dim)
    if drop == "own" and (frozen or run.U_path is None or run.residual_scale is not None):
        raise ValueError(f"{method} steers no small set of directions of its own")
    if drop:
        P = torch.as_tensor(outside(run_dir if drop == "own" else run_dir.with_name(f"{drop}_s{seed}")), dtype=torch.float32)
    draw = lambda g: P @ torch.cat([scale * g.randn(d), torch.zeros(gen.spec.noise_dim - d)])
    size = cfg["conditions"][condition].get("object_error_mm", 0) / 1000
    scale = cfg["conditions"][condition].get("noise_scale", 1.0)
    rows, saved = [], {}
    for e in range(cfg["episodes"]):
        obs, noise = env.reset(streams.int_seed("evaluation", e, 0)), streams.stream("evaluation", e, 1)
        fn.reset(env)
        angle = np.random.default_rng([seed, e, 77]).uniform(0, 2 * np.pi)       # the same direction for every method and size
        offset, seen, ret = size * np.array([np.cos(angle), np.sin(angle), 0.0]), [obs], 0.0
        while not env.done:
            for a in act(shift_object(obs, offset) if size else obs, draw(noise), not frozen):
                res = env.step(a)
                ret += fn.step(env, a, res)
                obs = res.obs
                if env.done:
                    break
            seen.append(obs)
        saved[f"ep{e:03d}"] = np.array(seen, np.float32)
        hand = np.array(seen)[:, EEF]
        rows.append(dict(success=bool(res.success), objective=ret > 0.5, steps=env.t, hand_path_m=round(float(np.linalg.norm(np.diff(hand, axis=0), axis=1).sum()), 4),
                         object_end=np.round(obs[OBJ], 4).tolist()))
    paths.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(paths, **saved)
    code = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(dict(method=method, seed=seed, condition=condition, setting=cfg["conditions"][condition], commit=code, checkpoint_sha256=gen.checkpoint_sha256,
                                   success=float(np.mean([r["success"] for r in rows])), objective=float(np.mean([r["objective"] for r in rows])), episodes=rows)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--child", nargs=3, help=argparse.SUPPRESS)
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    out, art = REPO / "results" / cfg["name"], RUNS_ROOT / "replay" / cfg["name"]
    if a.child:
        c, m, s = a.child
        return replay(cfg, m, int(s), c, out / f"{c}_{m}_s{s}.json", art / f"{c}_{m}_s{s}.npz")
    seeds = {m: cfg.get("more_seeds", {}).get(m, []) + cfg["seeds"] for m in cfg["methods"]}
    todo = [(c, m, str(s)) for s in sorted(set().union(*seeds.values())) for c in cfg["conditions"] for m in cfg["methods"] if s in seeds[m] and not (out / f"{c}_{m}_s{s}.json").exists()]
    running, failed = {}, []
    while todo or running:
        while todo and len(running) < a.workers:
            j = todo.pop(0)
            running[j] = subprocess.Popen([sys.executable, __file__, "--config", a.config, "--child", *j])
        time.sleep(1)
        for j, p in list(running.items()):
            if p.poll() is not None:
                del running[j]
                f = out / f"{j[0]}_{j[1]}_s{j[2]}.json"
                ok = p.returncode == 0 and f.exists()
                failed += [] if ok else [j]
                r = json.loads(f.read_text()) if ok else {}
                print(time.strftime("%H:%M:%S"), *j, f"success {r['success']:.2f} objective {r['objective']:.2f}" if ok else "FAILED", flush=True)
    sys.exit(f"failed: {failed}" if failed else 0)


if __name__ == "__main__":
    main()
