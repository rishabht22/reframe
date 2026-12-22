"""Simulator images for the figures: replays recorded or adapted episodes and saves chosen frames.

    python scripts/render_frames.py phases      # one frame per manipulation phase, from a successful source episode
    python scripts/render_frames.py films       # the same reset and noise without steering and with the selected phase steered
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


def films(ckpt, name, phase, replicate=1, n=5):
    """Two pairs of evaluation episodes, chosen by a fixed rule: the first one that only steering solves and the first one that only the
    frozen policy solves. Both policies see the same reset and the same noise. Saves ``n`` evenly spaced frames per episode."""
    from reframe.steer.phases import PHASES
    from reframe.steer.render import Camera
    from reframe.steer.seeds import runs_root
    from reframe.steer.train import load_run, replay
    d = runs_root() / "main" / ckpt / "success"
    runs = dict(frozen=d / "frozen" / f"r{replicate}", steered=d / phase / f"r{replicate}")
    ok = {k: {e["seed"]: e for e in map(json.loads, open(v / "eval.jsonl"))} for k, v in runs.items()}
    info = dict(ckpt=ckpt, replicate=replicate, steered_phase=phase, episodes={})
    for case, want in (("rescued", (False, True)), ("harmed", (True, False))):
        seed = next((s for s in ok["frozen"] if (ok["frozen"][s]["success"], ok["steered"][s]["success"]) == want), None)
        if seed is None:
            continue
        for k, run in runs.items():
            r, T = load_run(run), ok[k][seed]["length"]
            cam, frames = Camera(r.env, 480, 390), []
            replay(r, seed, hook=lambda t, obs, ph, kl: frames.append((t, ph, cam())))
            pick = [min(range(len(frames)), key=lambda i: abs(frames[i][0] - x)) for x in np.linspace(0.12, 1, n) * T]
            for j, i in enumerate(pick):
                Image.fromarray(frames[i][2]).save(OUT / f"film_{name}_{case}_{k}_{j}.jpg", quality=90)
            info["episodes"][f"{case}_{k}"] = dict(seed=int(seed), length=T, success=ok[k][seed]["success"],
                                                   frames=[dict(step=int(frames[i][0]), phase=PHASES[frames[i][1]]) for i in pick])
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["phases", "films"])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    pairs = (("can_dppo_e5000", "can"), ("square_dsrl_td100_e3000", "square"))
    if a.what == "phases":
        info = {n: phases(c, n) for c, n in pairs}
    else:
        picks = json.loads((OUT.parents[2] / "results" / "summary.json").read_text())["prediction"]["picks"]["score"]
        info = {n: films(c, n, picks[f"{n}_success"][0]) for c, n in pairs}
    (OUT / f"{a.what}.json").write_text(json.dumps(info, indent=1))
    print(info)


if __name__ == "__main__":
    main()
