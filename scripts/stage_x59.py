#!/usr/bin/env python3
"""Ablations of the final algorithm on the development policies (X59): one change at a time.

    python scripts/stage_x59.py x56_final     # configs/phase3/x59_ablations.json, from the configuration of the final algorithm

fixed     every step has 12 nats, whatever the efficiency
full      every step goes all the way to the policy that is optimal for the critic (lambda = 1 / b): soft policy iteration with the frozen policy as prior
nopull    without the second divergence: the controller adds up all critics
noshift   proposals from the frozen noise instead of around the learned mean
noundo    a step that made the robot worse is kept
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHANGES = dict(fixed=dict(fixed=12), full=dict(fixed=1e9), nopull=dict(pull=False), noshift=dict(shift=False), noundo=dict(undo=False))

if __name__ == "__main__":
    c = json.loads((ROOT / f"configs/phase3/{sys.argv[1]}.json").read_text())
    c |= dict(name="x59_ablations", variant=sys.argv[1], seeds=[351], policies=["hopper", "square_dsrl_td100_e3000", "can_dppo_e5000"], settings={k: c["settings"]["final"] | v for k, v in CHANGES.items()})
    (ROOT / "configs/phase3/x59_ablations.json").write_text(json.dumps(c, indent=1) + "\n")
