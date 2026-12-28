#!/usr/bin/env python3
"""Stage Y16: version 5 of the algorithm (a bootstrapped critic, scripts/steer.py) on the nine held-out policies of Y14 (D-075).

    python scripts/stage_y16.py ours     # configs/phase3/y16_ours.json: exactly the settings that were chosen on the development policies
    python scripts/stage_y16.py final    # configs/phase3/y16_final.json: all final controllers on the same 1,024 new initial states (scripts/final.py); PPO and version 4 are the runs of Y14

Judged with scripts/judge_y14.py y16.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEEDS, SCORING = (450, 451, 452), 46000
A = "artifacts/phase3/"
read = lambda f: json.loads((ROOT / f).read_text())  # noqa: E731


def ours(stage="x56_final", variant="final"):
    dev = read(f"configs/phase3/{stage}.json")
    return dict(name="y16_ours", stage="confirmatory", variant=f"{stage}/{variant}", seeds=list(SEEDS), policies=read("configs/phase3/y14_ours.json")["policies"], common=dev["common"], settings=dict(ours=dev["settings"][variant]))


def final():
    old = read("configs/phase3/y14_final.json")
    M = {k: v for k, v in old["methods"].items() if k not in ("ours", "ours_end")}
    M |= dict(ours=dict(kind="steering", file=A + "y16_ours/{policy}__ours__s{seed}", within=1_000_000, seeds=list(SEEDS)), ours_end=dict(kind="steering", file=A + "y16_ours/{policy}__ours__s{seed}/controller_final.pt", seeds=list(SEEDS)),
              version4=old["methods"]["ours"])
    return old | dict(name="y16_final", reference=dict(seed=SCORING, rollouts=1024), methods=M)


if __name__ == "__main__":
    c = dict(ours=ours, final=final)[sys.argv[1]]()
    (ROOT / f"configs/phase3/{c['name']}.json").write_text(json.dumps(c, indent=1) + "\n")
