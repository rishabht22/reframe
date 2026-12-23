#!/usr/bin/env python3
"""What the method costs: preparation, trainable parameters, time per decision, and wall-clock time of the training runs.

  python scripts/cost.py [--runs d1_can_success d2_can_precise d3_can_fast]     # -> results/cost/cost.json

Times are single-thread medians on this container.  Policy alone and policy plus controller are timed alternately, so other load
affects both alike.  Counts come from the committed interface manifests and run records.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import numpy as np  # noqa: E402

from reframe.paths import REPO, RUNS_ROOT  # noqa: E402
from replay_controllers import load_controller  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="*", default=[]); ap.add_argument("--repeats", type=int, default=1000)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(1)
    from reframe.generators import load_generator
    from reframe.phase.response import responses
    from reframe.steering.networks import build_networks
    ppo = json.loads((REPO / "configs/redesign/d1_can_success.json").read_text())["train"]["ppo"]
    count = lambda m: int(sum(p.numel() for p in m.parameters()))
    out = dict(preparation={}, parameters={}, seconds_per_decision={}, training_wall_seconds={})
    for name in ("can_v1", "can_e8000_v1"):
        m = json.loads((REPO / "results" / name / "interfaces.json").read_text())
        out["preparation"][name] = dict(source_episodes=len(m["config"]["source_episodes"]), source_steps=m["source_environment_steps"], states=m["config"]["n_states"], decoder_calls=m["decoder_calls"])
    gen = load_generator("can_dppo_e5000", ddim_steps=8)
    out["parameters"]["frozen_policy"] = count(gen)
    obs, w = np.random.default_rng(0).standard_normal((512, 23)).astype(np.float32), np.random.default_rng(1).standard_normal((512, 28)).astype(np.float32)
    t = time.perf_counter(); responses(gen, obs, w, 0.05, forward=True); out["preparation"]["ranking_seconds"] = round(time.perf_counter() - t, 1)
    for k in (2, 4, 8, 28):
        actor, critic = build_networks(gen.spec.obs_dim, k, 0, ppo["actor_hidden"], ppo["critic_hidden"], ppo["learn_std"], -0.5)
        out["parameters"][f"controller_k{k}"], out["parameters"]["critic (training only)"] = count(actor.net if hasattr(actor, "net") else actor), count(critic)
    act = load_controller(RUNS_ROOT / "steer/d1_can_success/balanced_k4_s200")[2]                 # a trained controller, as it is evaluated
    eps, times = torch.as_tensor(w[0]), dict(policy=[], policy_and_controller=[])
    for _ in range(a.repeats):
        for name, steered in (("policy", False), ("policy_and_controller", True)):
            t = time.perf_counter(); act(obs[0], eps, steered); times[name].append(time.perf_counter() - t)
    out["seconds_per_decision"] = {k: float(np.median(v)) for k, v in times.items()}
    for run in a.runs:
        by = {}
        for f in sorted((REPO / "results" / run).glob("*_s*.json")):
            by.setdefault(f.stem.rsplit("_s", 1)[0], []).append(json.loads(f.read_text())["summary"].get("wall_seconds"))
        out["training_wall_seconds"][run] = {m: float(np.median(v)) for m, v in by.items() if None not in v}
    dst = REPO / "results/cost/cost.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
