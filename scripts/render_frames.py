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


MOMENTS = ("closes", "later", "end")


def films(ckpt, name, phase, replicate=1):
    """Two pairs of evaluation episodes, chosen by a fixed rule: the first one that only steering solves and the first one that only the
    frozen policy solves. Both policies see the same reset and the same noise. Saves three moments of every episode: the first closing of the gripper
    (close view), ten decisions later, and the end."""
    from reframe.steer.grasps import first_closing
    from reframe.steer.phases import OBJ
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
            r, seen = load_run(run), []
            replay(r, seed, hook=lambda t, obs, ph, kl: seen.append((t, obs.copy(), ph)))
            c = first_closing(np.stack([o for _, o, _ in seen]), np.array([p for _, _, p in seen]))
            c = c[0] if c else len(seen) // 2
            pick = dict(zip(MOMENTS, (c, min(c + 10, len(seen) - 2), len(seen) - 1)))
            wide, close, i, shots = Camera(r.env, 480, 390), Camera(r.env, 480, 390, distance=0.42, elevation=-18), 0, {}

            def shoot(t, obs, ph, kl):
                nonlocal i
                for m, j in pick.items():
                    if i == j:
                        cam = close if m == "closes" else wide
                        if m == "closes":
                            cam.cam.lookat[:] = obs[OBJ] + (0, 0, 0.03)
                        shots[m] = cam()
                i += 1
            replay(r, seed, hook=shoot)
            for m, x in shots.items():
                Image.fromarray(x).save(OUT / f"film_{name}_{case}_{k}_{m}.jpg", quality=90)
            info["episodes"][f"{case}_{k}"] = dict(seed=int(seed), success=ok[k][seed]["success"], steps={m: int(seen[j][0]) for m, j in pick.items()})
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["phases", "films"])
    ap.add_argument("--picks", nargs=2, metavar=("CAN", "SQUARE"), help="steered phases (default: the selected phases of replicate 1 in results/summary.json)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    pairs = (("can_dppo_e5000", "can"), ("square_dsrl_td100_e3000", "square"))
    if a.what == "phases":
        info = {n: phases(c, n) for c, n in pairs}
    else:
        if a.picks is None:
            P = json.loads((OUT.parents[2] / "results" / "summary.json").read_text())["prediction"]["picks"]["score"]
            a.picks = [P[f"{n}_success"][0] for _, n in pairs]
        info = {n: films(c, n, p) for (c, n), p in zip(pairs, a.picks)}
    (OUT / f"{a.what}.json").write_text(json.dumps(info, indent=1))
    print(info)


if __name__ == "__main__":
    main()
