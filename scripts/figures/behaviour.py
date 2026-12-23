#!/usr/bin/env python3
"""Figure: the same episodes before and after training, as real simulator frames.

  python scripts/figures/behaviour.py simulate --spec configs/redesign/figure_behaviour.json   # one simulator -> artifacts/figures, results
  python scripts/figures/behaviour.py plot     --spec configs/redesign/figure_behaviour.json

Spec: {"name", "out", "examples": [{"replay" (finished replay with paths, "sampled" condition), "seed", "method", "frozen" and "adapted"
(outcome names of scripts/failure_analysis.py), "title", "region" (draw the bin compartment and its middle half)}]}.
Each example is the first evaluation episode of that seed in which the frozen policy and the controller end with these two outcomes, so the
choice is a rule, not a picture.  Both robots start from the same state and receive the same random noise.  The replay stops
with an error if an observation differs from the recorded path.  Columns: when the adapted robot has just lifted the can, half-way from there to its
end, and the end of each robot's own episode.  States are saved first and drawn afterwards, because a camera changes the physics in the last digit.
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import numpy as np  # noqa: E402
from failure_analysis import HEIGHT, outcome  # noqa: E402

from reframe.paths import REPO, ROOT, RUNS_ROOT  # noqa: E402

RULE = json.loads((REPO / "configs/redesign/c1_can.json").read_text())["phase_rule"]
CENTRE, HALF, SECONDS = np.array(RULE["target_xy"]), np.array([0.0975, 0.1225]), 0.05     # compartment in metres (reframe/envs/rewards.py); one robot step


def record(x, method):
    r = json.loads((REPO / "results" / x["replay"] / f"sampled_{method}_s{x['seed']}.json").read_text())["episodes"]
    return r, np.load(RUNS_ROOT / "replay" / x["replay"] / f"sampled_{method}_s{x['seed']}.npz")


def choose(x):
    """Index of the first episode with the two wanted outcomes, and the numbers of all episodes with them."""
    kinds = {m: [outcome(r, z[f"ep{e:03d}"][:, HEIGHT], RULE["rest_z"], RULE["lift"]) for e, r in enumerate(rows)] for m in ("frozen", x["method"]) for rows, z in [record(x, m)]}
    hits = [e for e, (a, b) in enumerate(zip(kinds["frozen"], kinds[x["method"]])) if a == x["frozen"] and b == x["adapted"]]
    return hits[0], hits


def run(x, method, episode, wanted):
    """Replays one episode; {decision: simulator state} for the wanted decisions, the env, and steps before each decision."""
    import torch
    from replay_controllers import load_controller

    from reframe.envs import RobomimicLowdimEnv
    from reframe.experiments.seeding import SeedStreamsV2
    from reframe.generators import max_episode_steps, task_of
    src = json.loads((REPO / json.loads((REPO / "configs/redesign" / f"{x['replay']}.json").read_text())["source"]).read_text())
    cfg, gen, act = load_controller(RUNS_ROOT / "steer" / src["name"] / f"{x['method']}_s{x['seed']}")
    streams = SeedStreamsV2(cfg.seed, f"{cfg.ckpt}|{cfg.reward_id}")
    env = RobomimicLowdimEnv(task_of(cfg.ckpt), max_episode_steps(cfg.ckpt))
    path, states, steps = record(x, method)[1][f"ep{episode:03d}"], {}, []
    for e in range(episode + 1):                                                 # the simulator carries a trace of earlier episodes, so they are repeated too
        obs, noise, i = env.reset(streams.int_seed("evaluation", e, 0)), streams.stream("evaluation", e, 1), 0
        while True:
            if e == episode:
                if not np.array_equal(np.float32(obs), path[i]):
                    sys.exit(f"{method}: replay differs from the recorded path at decision {i}")
                steps.append(env.t)
                if i in wanted or env.done:
                    states[-1 if env.done else i] = env.env.sim.get_state().flatten()
            if env.done:
                break
            for a in act(obs, torch.as_tensor(noise.randn(gen.spec.noise_dim)), method != "frozen"):
                obs = env.step(a).obs
                if env.done:
                    break
            i += 1
    return states, env, steps


def simulate(spec, npz, info):
    from robosuite.utils.binding_utils import MjRenderContextOffscreen
    from robosuite.utils.camera_utils import get_camera_transform_matrix
    frames, out = [], []
    for x in spec["examples"]:
        e, hits = choose(x)
        z = record(x, x["method"])[1][f"ep{e:03d}"]
        grasp = int(np.argmax(z[:, HEIGHT] > RULE["rest_z"] + RULE["lift"]))
        middle = (grasp + len(z) - 1) // 2
        for m in ("frozen", x["method"]):
            states, env, steps = run(x, m, e, (grasp, middle))
            sim = env.env.sim
            ctx = MjRenderContextOffscreen(sim, device_id=-1)
            ctx.vopt.geomgroup[0], ctx.vopt.geomgroup[1] = 0, 1
            sim.add_render_context(ctx)
            for i in (grasp, middle, -1):
                j = i if i in states else -1                                     # the episode may already be over
                sim.set_state_from_flattened(states[j]); sim.forward()
                frames.append(sim.render(camera_name="agentview", width=900, height=900)[::-1].copy())
                out.append(dict(example=x["title"], method=m, episode=e, episodes_with_these_outcomes=len(hits), seconds=round(SECONDS * steps[j], 2), over=j == -1))
            camera = get_camera_transform_matrix(sim, "agentview", 900, 900)
            env.env.close()
    npz.parent.mkdir(parents=True, exist_ok=True); info.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz, frames=np.stack(frames), camera=camera)
    info.write_text(json.dumps(dict(spec=spec, frames=out), indent=1))
    print(*out, sep="\n")


def outline(camera, half, z=RULE["rest_z"]):
    """Pixels of a rectangle around the compartment centre, at the height of the centre of a standing can, so that the two can be compared."""
    c = [(-1, -1), (-1, 1), (1, 1), (1, -1), (-1, -1)]
    p = np.array([camera @ [*(CENTRE + half * k), z, 1] for k in c])
    return p[:, :2] / p[:, 2:3]


def plot(spec, npz, info):
    from style import INK, PAGE, plt
    f, rows = np.load(npz), json.loads(info.read_text())["frames"]
    n = len(spec["examples"])
    fig, axes = plt.subplots(2, 3 * n + n - 1, figsize=(PAGE, 0.72 * PAGE / (3 * n) * 2), gridspec_kw=dict(wspace=0.03, hspace=0.04, width_ratios=([1] * 3 + [0.12]) * (n - 1) + [1] * 3))
    for k, x in enumerate(spec["examples"]):
        for r in range(2):
            for c in range(3):
                ax, i = axes[r, 4 * k + c], 6 * k + 3 * r + c
                x0, x1, y0, y1 = (560, 900, 330, 570) if x.get("region") and c == 2 else (25, 900, 25, 643)      # the last frame is zoomed in on the bin
                ax.imshow(f["frames"][i], interpolation="antialiased"); ax.set_xlim(x0, x1); ax.set_ylim(y1, y0)
                ax.set_xticks([]); ax.set_yticks([]); ax.grid(False); ax.spines[:].set_visible(False)
                if x.get("region") and c == 2:
                    ax.plot(*outline(f["camera"], HALF).T, color="white", linewidth=0.9)
                    ax.plot(*outline(f["camera"], HALF / 2).T, color="white", linewidth=0.8, linestyle=(0, (2, 1.5)))
                ax.text(0.03, 0.96, f"{rows[i]['seconds']:.1f} s" + (" (end)" if rows[i]["over"] else ""), transform=ax.transAxes, fontsize=6, va="top", color=INK,
                        bbox=dict(facecolor="white", edgecolor="none", pad=1.2, alpha=0.85))
                if r == 0 and c == 0:
                    ax.set_title(f"{'ab'[k]}  {x['title']}", loc="left")
                if k == 0 and c == 0:
                    ax.set_ylabel(("frozen\npolicy", "adapted\n(ours)")[r], color=INK)
        if k < n - 1:
            for r in range(2):
                axes[r, 4 * k + 3].set_visible(False)
    fig.savefig(REPO / spec["out"]); fig.savefig(REPO / "artifacts/figures" / (Path(spec["out"]).stem + ".png"), dpi=200)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("simulate", "plot")); ap.add_argument("--spec", required=True)
    a = ap.parse_args()
    spec = json.loads(Path(a.spec).read_text())
    {"simulate": simulate, "plot": plot}[a.stage](spec, ROOT / "figures" / f"{spec['name']}.npz", REPO / "results" / spec["name"] / "frames.json")
