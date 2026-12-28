#!/usr/bin/env python3
"""Stage Y16: version 5 of the algorithm (a bootstrapped critic, scripts/steer.py) and PPO on all 14 held-out policies (D-075).

    python scripts/stage_y16.py ours     # configs/phase3/y16_ours.json: exactly the settings that were chosen on the development policies
    python scripts/stage_y16.py ppo      # configs/phase3/y16_ppo.json: PPO in both variants of Y14 on the five policies that Y14 leaves out
    python scripts/stage_y16.py final    # configs/phase3/y16_final.json: all final controllers on the same 1,024 new initial states (scripts/final.py); PPO on the other nine policies and version 4 are the runs of Y14

Judged with scripts/judge_y14.py y16.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from long_ppo import setting  # noqa: E402

SEEDS, SCORING, PPO_SEEDS = (450, 451, 452), 46000, (430, 431, 432)
MORE = ("lift_unet", "square_mh_h1", "square_ph_h1", "transport_unet", "transport_mlp")          # the held-out policies on which no iterative steering and no PPO with one million steps was tried before
A = "artifacts/phase3/"
read = lambda f: json.loads((ROOT / f).read_text())  # noqa: E731


def ours(stage="x56_final", variant="final"):
    dev = read(f"configs/phase3/{stage}.json")
    return dict(name="y16_ours", stage="confirmatory", variant=f"{stage}/{variant}", seeds=list(SEEDS), policies=[*read("configs/phase3/y14_ours.json")["policies"], *MORE], common=dev["common"], settings=dict(ours=dev["settings"][variant]))


def ppo():
    from reframe.fastsim.rollout import make
    S = {}
    for p in MORE:
        for k, v in setting(p, [dict(steps=1_000_000), dict(steps=0)], read(f"results/y2_law/{p}.json")["decisions_per_episode"], make(p, 1)[0].spec.execute).items():
            v["train"]["eval_every"] = 100_000
            S[k] = v
    return read("configs/phase3/y14_ppo.json") | dict(name="y16_ppo", seeds=[PPO_SEEDS[0], PPO_SEEDS[-1] + 1], settings=S)


def final():
    """PPO of a policy lies in the folder of the stage that trained it."""
    old, S = read("configs/phase3/y14_final.json"), list(SEEDS)
    M = {k: v for k, v in old["methods"].items() if k not in ("ours", "ours_end", "usual", "large")}
    M |= dict(ours=dict(kind="steering", file=A + "y16_ours/{policy}__ours__s{seed}", within=1_000_000, seeds=S), ours_end=dict(kind="steering", file=A + "y16_ours/{policy}__ours__s{seed}/controller_final.pt", seeds=S, same="ours"))
    M |= {k: dict(kind="ppo", file=A + "{stage}/{policy}__" + k + "__full__s{seed}.pt", stages={p: "y16_ppo" for p in MORE} | {"": "y14_ppo"}, seeds=list(PPO_SEEDS)) for k in ("usual", "large")}
    return old | dict(name="y16_final", reference=dict(seed=SCORING, rollouts=1024), policies=[*old["policies"], *MORE], methods=M | dict(version4=old["methods"]["ours"] | dict(policies=old["policies"])))


if __name__ == "__main__":
    c = dict(ours=ours, ppo=ppo, final=final)[sys.argv[1]]()
    (ROOT / f"configs/phase3/{c['name']}.json").write_text(json.dumps(c, indent=1) + "\n")
