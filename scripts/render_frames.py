"""Simulator images for the figures: replays recorded or adapted episodes and saves chosen frames.

    python scripts/render_frames.py phases      # one frame per manipulation phase, from a successful source episode
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parents[1] / "paper" / "figures" / "frames"


def phases(ckpt, name):
    """The middle decision of each phase in the first successful source episode that visits the four phases once, in order."""
    from reframe.steer.phases import PHASES, RULES
    from reframe.steer.render import Camera
    from reframe.steer.rollout import Policy, make_env
    from reframe.steer.seeds import runs_root
    pol = Policy(ckpt)
    env, rule = make_env(pol), RULES[pol.task]
    with open(runs_root() / "base" / f"{ckpt}_source_400.pkl", "rb") as f:
        eps = pickle.load(f)

    def clean(e):
        p = rule(e["obs"][e["start"]])
        return e["success"] and list(p[np.r_[True, np.diff(p) != 0]]) == [0, 1, 2, 3]
    e = next(e for e in eps if clean(e))
    ph = rule(e["obs"][e["start"]])
    pick = {int(np.flatnonzero(ph == p)[(ph == p).sum() // 2 if p != 1 else -3]): p for p in range(4)}
    cam, obs = Camera(env, 640, 520), env.reset(e["seed"])
    for i, w in enumerate(e["w"]):
        if i in pick:
            Image.fromarray(cam()).save(OUT / f"{name}_{PHASES[pick[i]]}.jpg", quality=92)
        for u in pol.decode(obs, w)[1][0]:
            r = env.step(u)
            obs = r.obs
            if r.terminated:
                break
    assert r.success
    return dict(ckpt=ckpt, seed=int(e["seed"]), decisions={PHASES[p]: i for i, p in pick.items()}, episode="source rollout of the frozen policy")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("what", choices=["phases"])
    ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    info = {n: phases(c, n) for c, n in (("can_dppo_e5000", "can"), ("square_dsrl_td100_e3000", "square"))}
    (OUT / "phases.json").write_text(json.dumps(info, indent=1))
    print(info)


if __name__ == "__main__":
    main()
