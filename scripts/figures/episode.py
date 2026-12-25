#!/usr/bin/env python3
"""Figure: how strongly the noise moves the arm and the gripper along one real episode, with camera frames.

  python scripts/figures/episode.py measure --config configs/redesign/c1_can.json   # policy only -> results/<name>/episode.json
  python scripts/figures/episode.py render  --config configs/redesign/c1_can.json   # one simulator, replays the episode
  python scripts/figures/episode.py plot    --config configs/redesign/c1_can.json   # -> paper/phase_two/figures/episode.pdf

The episode is the first successful one of experiment C1, not a hand-picked one.  Frames are taken at fixed events: the first
decision, the largest gripper response before the object is lifted, the middle of transport, and the largest gripper response
over the target.  ``render`` stops with an error unless the replay reproduces the recorded observations.  It replays without a
camera and renders the saved simulator states afterwards, because creating a camera context changes the physics in the last digit.
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
import numpy as np  # noqa: E402

from reframe.paths import REPO, ROOT, RUNS_ROOT  # noqa: E402
from reframe.phase.labels import PHASES, PhaseRule, phase_labels  # noqa: E402
from reframe.phase.response import GRIPPER, responses  # noqa: E402
from run_phase_response import rng_for  # noqa: E402


def load(cfg):
    for e in range(cfg["episodes"]):
        d = np.load(RUNS_ROOT / "phase_response" / cfg["name"] / f"ep{e:04d}.npz")
        if d["success"]:
            noise = rng_for(cfg["seed"], 1, e)
            return e, d["obs"], np.stack([noise.standard_normal(28) for _ in d["obs"]]), int(d["steps"])


def measure(cfg, dst):
    import torch
    torch.set_num_threads(1)
    from reframe.generators import load_generator
    ep, obs, w, steps = load(cfg)
    gen = load_generator(cfg["ckpt"], ddim_steps=8)
    R = responses(gen, obs, w, cfg["delta"], forward=True)
    grip = np.arange(R.shape[2]) % 7 == GRIPPER
    arm, gripper = (np.sqrt((R[:, :, g] ** 2).sum((1, 2))) for g in (~grip, grip))
    r = dict(cfg["phase_rule"]); r["target_xy"] = tuple(r["target_xy"])
    phase = phase_labels(obs, PhaseRule(**r))
    lifted = np.flatnonzero(phase >= 2)
    carry, place = np.flatnonzero(phase == 2), np.flatnonzero(phase == 3)
    events = [0, int(np.argmax(gripper[:lifted[0]])), int(carry[len(carry) // 2]), int(place[np.argmax(gripper[place])])]
    dst.write_text(json.dumps(dict(config=cfg, checkpoint_sha256=gen.checkpoint_sha256, episode=ep, steps=steps, arm=arm.round(4).tolist(),
                                   gripper=gripper.round(4).tolist(), phase=[PHASES[p] for p in phase], frames=events), indent=1))
    print("episode", ep, "frames at decisions", events, [PHASES[phase[i]] for i in events])


def render(cfg, src, camera, size=(800, 800), keep=0.70):
    from robosuite.utils.binding_utils import MjRenderContextOffscreen

    from reframe.envs import RobomimicLowdimEnv
    from reframe.generators import load_generator, max_episode_steps, task_of
    m = json.loads(src.read_text())
    ep, obs, w, _ = load(cfg)
    gen = load_generator(cfg["ckpt"], ddim_steps=8)
    env = RobomimicLowdimEnv(task_of(cfg["ckpt"]), max_episode_steps=max_episode_steps(cfg["ckpt"]))
    o, states, sim = env.reset(int(rng_for(cfg["seed"], 0, ep).integers(2 ** 32))), [], env.env.sim
    for i in range(len(obs)):
        if not np.array_equal(o, obs[i]):
            sys.exit(f"replay differs from the recorded episode at decision {i}")
        if i in m["frames"]:
            states.append(sim.get_state().flatten())
        for a in gen.decode(o[None], w[i][None])[0].numpy():
            o = env.step(a).obs
            if env.done:
                break
    ctx = MjRenderContextOffscreen(sim, device_id=-1)
    ctx.vopt.geomgroup[0], ctx.vopt.geomgroup[1] = 0, 1                      # visual surfaces, not collision shapes
    sim.add_render_context(ctx)
    frames = []
    for x in states:
        sim.set_state_from_flattened(x)
        sim.forward()
        frames.append(sim.render(camera_name=camera, width=size[0], height=size[1])[::-1][:int(keep * size[1])].copy())
    out = ROOT / "figures" / f"{cfg['name']}_{camera}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, frames=np.stack(frames))
    print("replayed exactly;", len(frames), "frames in", out)


def plot(cfg, src, camera, dst):
    from style import CHANNEL, INK, MUTED, PAGE, plt
    m = json.loads(src.read_text())
    f = ROOT / "figures" / f"{cfg['name']}_{camera}.npz"
    frames = np.load(f)["frames"] if f.exists() else None
    n, ev = len(m["arm"]), m["frames"]
    t = 4 * np.arange(n)
    fig = plt.figure(figsize=(PAGE, 3.1))
    gs = fig.add_gridspec(2, 4, height_ratios=(1.45, 1), hspace=0.06, wspace=0.04)
    for j, name in enumerate(("start", "about to grasp", "carrying", "at the bin")):
        ax = fig.add_subplot(gs[0, j]); ax.set_axis_off()
        if frames is not None:
            ax.imshow(frames[j])
        ax.set_title(f"{'abcd'[j]}  {name}", loc="left", pad=3)
    ax = fig.add_subplot(gs[1, :])
    ax.semilogy(t, m["gripper"], color=CHANNEL["gripper"], marker="o", ms=2.5, lw=1.1, label="gripper")
    ax.semilogy(t, m["arm"], color=CHANNEL["arm"], marker="s", ms=2.5, lw=1.1, label="arm")
    top = 10 ** np.ceil(np.log10(max(m["gripper"]) * 1.3))
    ax.set_ylim(3e-3, top); ax.set_xlim(-2, t[-1] + 6)
    for j, i in enumerate(ev):
        ax.axvline(4 * i, color=MUTED, lw=0.9, ls=(0, (2, 2)), zorder=1.5)
        ax.text(4 * i + 1, top * 0.93, "abcd"[j], va="top", ha="left", color=INK, fontsize=7.5)
    ax.set_xlabel("robot step"); ax.set_ylabel("change of the action\nper unit of noise")
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, -0.13), ncols=2, frameon=False, borderpad=0)
    fig.savefig(dst); print(dst)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("measure", "render", "plot")); ap.add_argument("--config", required=True)
    ap.add_argument("--camera", default="agentview"); ap.add_argument("--out", default=str(REPO / "paper/phase_two/figures/episode.pdf"))
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    src = REPO / "results" / cfg["name"] / "episode.json"
    {"measure": lambda: measure(cfg, src), "render": lambda: render(cfg, src, a.camera), "plot": lambda: plot(cfg, src, a.camera, a.out)}[a.stage]()
