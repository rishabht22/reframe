#!/usr/bin/env python3
"""Configurations of stage Y14: every method on the nine held-out policies with the same number of simulator steps.

    python scripts/stage_y14.py ppo      # configs/phase3/y14_ppo.json: PPO in its two variants (scripts/train_matrix.py)
    python scripts/stage_y14.py dsrl     # configs/phase3/y14_dsrl.json: DSRL-style baseline (scripts/dsrl_matrix.py)

The two PPO variants are those of scripts/long_ppo.py: "usual" settings, and "large" batches with 200 updates and a KL limit of 30 / (updates x decisions per episode).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from long_ppo import setting  # noqa: E402

STEPS, EVERY, SEEDS = 1_000_000, 100_000, (430, 431)
DSRL_STEPS, DSRL_EVERY = 500_000, 50_000


def names():
    """The nine held-out policies of the earlier iterative runs."""
    return json.loads((ROOT / "configs/phase3/y7_rounds.json").read_text())["policies"]


def ppo():
    from reframe.fastsim.rollout import make
    S = {}
    for p in names():
        law = json.loads((ROOT / f"results/y2_law/{p}.json").read_text())
        s = setting(p, [dict(steps=STEPS), dict(steps=0)], law["decisions_per_episode"], make(p, 1)[0].spec.execute)
        for k, v in s.items():
            v["train"]["eval_every"] = EVERY
            S[k] = v | (dict(objective="return") if p in ("walker2d", "halfcheetah", "hopper") else {})
    return dict(name="y14_ppo", stage="confirmatory", seeds=[SEEDS[0], SEEDS[-1] + 1], frozen="x1_noise_treatments", resume=True, train=dict(eval_episodes=200), settings=S, methods=dict(full=dict(basis="full")))


def dsrl():
    """The authors' settings: 1.25 updates per simulator step for the arms (1.875 on Lift), 0.625 for walking; noise limited to 1.5 (2.5 on Walker2d); 24,000 or 32,000 steps with the frozen policy first."""
    S = {}
    for p in names():
        walk = p in ("walker2d", "halfcheetah")
        S[p] = dict(policy=p, budget=DSRL_STEPS, eval_every=DSRL_EVERY, updates_per_step=0.625 if walk else 1.875 if p.startswith("lift") else 1.25, first_steps=32_000 if walk or p.startswith("square") else 24_000, hidden=256, magnitude=2.5 if p == "walker2d" else 1.5)
    return dict(name="y14_dsrl", stage="confirmatory", seeds=[SEEDS[0]], train=dict(variant="na", eval_episodes=200, half=True, to_limit=True), settings=S)


if __name__ == "__main__":
    c = dict(ppo=ppo, dsrl=dsrl)[sys.argv[1]]()
    (ROOT / f"configs/phase3/{c['name']}.json").write_text(json.dumps(c, indent=1) + "\n")
    print(json.dumps(c["settings"], indent=0)[:6000])
