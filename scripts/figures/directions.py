#!/usr/bin/env python3
"""Figure: the same moment of a real episode continued with the noise shifted along one direction.

  python scripts/figures/directions.py simulate   # one simulator; -> artifacts/figures/directions.npz, results/c2_shift_effect/directions.json
  python scripts/figures/directions.py plot       # -> paper/phase_two/figures/directions.pdf

The episode is the one of Fig. "episode" (the first successful C1 episode of Can, 5000 epochs), and the two moments are marked there:
"about to grasp" and "carrying".  From each saved simulator state the frozen policy continues for four decisions (0.8 s) with its
recorded noise, plus or minus two units along the first raw or the first balanced direction.  Nothing was selected by its look.
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import numpy as np  # noqa: E402

from episode import load  # noqa: E402
from reframe.paths import REPO, ROOT  # noqa: E402
from run_phase_response import rng_for  # noqa: E402

SIZE, DECISIONS, MOMENTS = 2.0, 4, {"about to grasp": 1, "carrying": 2}
CASES = (("frozen policy", None, 0), ("raw, minus", "raw_k4", -1), ("raw, plus", "raw_k4", 1), ("balanced, minus", "balanced_k4", -1), ("balanced, plus", "balanced_k4", 1))
OUT, INFO = ROOT / "figures/directions.npz", REPO / "results/c2_shift_effect/directions.json"


def simulate():
    from robosuite.utils.binding_utils import MjRenderContextOffscreen

    from reframe.envs import RobomimicLowdimEnv
    from reframe.envs.snapshot import restore_snapshot, take_snapshot
    from reframe.generators import load_generator, max_episode_steps, task_of
    from reframe.phase.interface import SteeringInterface
    cfg = json.loads((REPO / "configs/redesign/c1_can.json").read_text())
    marks = json.loads((REPO / "results/c1_can/episode.json").read_text())["frames"]
    ep, obs, w, _ = load(cfg)
    gen = load_generator(cfg["ckpt"], ddim_steps=8)
    env = RobomimicLowdimEnv(task_of(cfg["ckpt"]), max_episode_steps=max_episode_steps(cfg["ckpt"]))
    at, snaps, o = {marks[j]: name for name, j in MOMENTS.items()}, {}, env.reset(int(rng_for(cfg["seed"], 0, ep).integers(2 ** 32)))
    for i in range(max(at) + 1):
        if not np.array_equal(o, obs[i]):
            sys.exit(f"replay differs from the recorded episode at decision {i}")
        if i in at:
            snaps[i] = take_snapshot(env)
        for a in gen.decode(o[None], w[i][None])[0].numpy():
            o = env.step(a).obs
    states, info = [], []
    for i, name in at.items():
        for label, basis, sign in CASES:
            restore_snapshot(env, snaps[i])
            o, hand = obs[i], [obs[i][:3].tolist()]
            u = sign * SIZE * SteeringInterface.load(ROOT / "interfaces/can_v1" / f"{basis}.npz").U[0][:, 0] if basis else 0.0
            for j in range(DECISIONS):
                for a in gen.decode(o[None], (w[i + j] + u)[None].astype(np.float32))[0].numpy():
                    if env.done:
                        break
                    o = env.step(a).obs
                    hand.append(o[:3].tolist())
            states.append(env.env.sim.get_state().flatten())
            info.append(dict(moment=name, case=label, decision=i, hand=np.round(hand, 4).tolist(), gripper_opening_mm=round(1000 * float(o[7] - o[8]), 1), object=np.round(o[9:12], 4).tolist()))
    sim = env.env.sim
    ctx = MjRenderContextOffscreen(sim, device_id=-1)
    ctx.vopt.geomgroup[0], ctx.vopt.geomgroup[1] = 0, 1
    sim.add_render_context(ctx)
    frames = []
    for x in states:
        sim.set_state_from_flattened(x)
        sim.forward()
        frames.append(sim.render(camera_name="agentview", width=900, height=900)[::-1].copy())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, frames=np.stack(frames))
    INFO.write_text(json.dumps(dict(shift=SIZE, decisions=DECISIONS, episode=ep, cases=info), indent=1))
    ref = {}
    for r in info:
        ref.setdefault(r["moment"], r)
        d = 1000 * np.linalg.norm(np.subtract(r["hand"][-1], ref[r["moment"]]["hand"][-1]))
        print(f"{r['moment']:15s} {r['case']:16s} hand {d:5.1f} mm from frozen, opening {r['gripper_opening_mm']:5.1f} mm, object z {r['object'][2]:.3f}")


def gripper_state(mm):
    """Openings seen in the data: about 80 mm fully open, 49 mm around the can, 2 mm closed on nothing."""
    return "open" if mm > 70 else "holds the can" if mm > 30 else "closed, empty"


def plot():
    from style import PAGE, plt
    f, info = np.load(OUT)["frames"], json.loads(INFO.read_text())["cases"]
    n = len(CASES)
    fig, axes = plt.subplots(len(MOMENTS), n, figsize=(PAGE, 2.75), gridspec_kw=dict(wspace=0.03, hspace=0.04))
    for i, (ax, img, r) in enumerate(zip(axes.ravel(), f, info)):
        x = 150 if i < n else 300                                                # the arm is farther right in the second row
        ax.imshow(img[180:720, x:x + 600]); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        ax.spines[:].set_visible(False)
        d = 1000 * np.linalg.norm(np.subtract(r["hand"][-1], info[i - i % n]["hand"][-1]))
        ax.text(0.03, 0.03, f"gripper {gripper_state(r['gripper_opening_mm'])}" + (f"\nhand {d:.0f} mm away" if i % n else ""), transform=ax.transAxes, fontsize=6,
                va="bottom", bbox=dict(facecolor="white", edgecolor="none", pad=1.5, alpha=0.85))
        if i < n:
            ax.set_title(CASES[i][0], loc="left")
        if i % n == 0:
            ax.set_ylabel(r["moment"])
    out = REPO / "paper/phase_two/figures/directions.pdf"
    fig.savefig(out); print(out)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("simulate", "plot"))
    {"simulate": simulate, "plot": plot}[ap.parse_args().stage]()
