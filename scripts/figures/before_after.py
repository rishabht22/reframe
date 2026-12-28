"""Figure: the frozen and the steered policy from the same initial states with the same noise samples.

    python scripts/figures/before_after.py record --policy can_mh_h1      # the first seed of Y14, the controller within 1.0 million steps
    python scripts/figures/before_after.py render --policy can_mh_h1
    python scripts/figures/before_after.py plot --policy can_mh_h1

Twelve new initial states with 24 rollouts each.  Rollout k from a state uses the same Gaussian samples with and without steering.  The rollouts shown are the first pair, in the order of
recording, in which the frozen policy fails and the steered policy succeeds.  Every frame is a replay of a recorded episode, and the replay must agree with the recording.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "osmesa")
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from reframe.paths import REPO  # noqa: E402

STARTS, REPEATS, SEED = 12, 24, 336


def record(policy, state, npz, meta):
    from final import load
    from reframe.fastsim import rollout as ro
    out, info = {}, dict(policy=policy, controller=state, seed=SEED, starts=STARTS, repeats=REPEATS)
    for name, f in (("frozen", None), ("steered", str(REPO / state))):
        gen, sim = ro.make(policy, 8)
        rule = load(gen, "steering" if f else "frozen", f)
        rows = ro.run_episodes(gen, sim, SEED, range(STARTS * REPEATS), rule, record=True, repeats=REPEATS)
        info[name] = [int(r["success"]) for r in rows]
        info[name + "_nats"] = getattr(rule, "spent", 0.0) / len(rows)
        out |= {f"{name}_{k}": np.concatenate([r[k] for r in rows]) for k in ("obs", "noise")} | {f"{name}_episode": np.repeat([r["episode"] for r in rows], [len(r["obs"]) for r in rows])}
        print(name, np.mean(info[name]), info[name + "_nats"], flush=True)
    npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz, **out)
    meta.write_text(json.dumps(info, indent=1))


def render(policy, npz, meta, camera, frames_file, size=(800, 800), keep=(0.10, 0.75)):
    from robosuite.utils.binding_utils import MjRenderContextOffscreen

    from reframe.fastsim import rollout as ro
    m, d = json.loads(meta.read_text()), np.load(npz)
    e = next(i for i, (a, b) in enumerate(zip(m["frozen"], m["steered"])) if not a and b)
    gen, sim = ro.make(policy, 1)
    he, saved, info = gen.spec.execute, {}, {}
    n = int((d["steered_episode"] == e).sum())
    times = [0, n // 3, 2 * n // 3]
    for name in ("frozen", "steered"):
        i = d[f"{name}_episode"] == e
        o, x = d[f"{name}_obs"][i], d[f"{name}_noise"][i]
        q, worst = sim.reset(0, ro.start_seed(SEED, e // REPEATS)), 0.0
        for t in range(len(o)):
            worst = max(worst, float(np.abs(q.astype(np.float32) - o[t]).max()))
            if t in times:
                saved[name, times.index(t)] = sim.save(0)
            r = sim.step_chunk(0, gen.decode(np.repeat(q[None], 8, 0), np.repeat(x[t][None], 8, 0)).numpy()[0, :he])
            q = r.obs
        saved[name, 3] = sim.save(0)
        info[name] = dict(decisions=len(o), success=r.success, largest_difference=worst)
        if r.success != bool(m[name][e]):
            sys.exit(f"the replay differs from the recorded episode: {info[name]}")
    env = sim.env.env.sim
    ctx = MjRenderContextOffscreen(env, device_id=-1)
    ctx.vopt.geomgroup[0], ctx.vopt.geomgroup[1] = 0, 1
    env.add_render_context(ctx)
    F = []
    for name in ("frozen", "steered"):
        for j in range(4):
            sim._copy(env.data._data, saved[name, j][0])
            env.forward()
            F.append(env.render(camera_name=camera, width=size[0], height=size[1])[::-1][int(keep[0] * size[1]):int(keep[1] * size[1])].copy())
    np.savez_compressed(frames_file, frames=np.stack(F))
    m |= dict(shown=e, steps=[t * he for t in times], replay=info)
    meta.write_text(json.dumps(m, indent=1))
    print(info, m["steps"])


def plot(meta, frames_file, out):
    from style import INK, MUTED, PAGE, plt
    m, F = json.loads(meta.read_text()), np.load(frames_file)["frames"]
    fig = plt.figure(figsize=(PAGE, 2.2))
    gs = fig.add_gridspec(1, 2, width_ratios=(4.0, 2.6), wspace=0.08)
    g = gs[0].subgridspec(2, 4, wspace=0.03, hspace=0.05)
    for i, name in enumerate(("Frozen", "Steered")):
        for j in range(4):
            ax = fig.add_subplot(g[i, j]); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            ax.imshow(F[4 * i + j], aspect="auto")
            for q in ax.spines.values():
                q.set_visible(False)
            if i == 0:
                ax.set_title(("initial state", f"step {m['steps'][1]}", f"step {m['steps'][2]}", "end")[j], pad=3)
            if j == 0:
                ax.set_ylabel(name, color=INK)
    h = gs[1].subgridspec(1, 2, wspace=0.08)
    for i, name in enumerate(("frozen", "steered")):
        y = np.array(m[name]).reshape(m["starts"], m["repeats"])
        ax = fig.add_subplot(h[i]); ax.grid(False)
        for s in range(len(y)):
            ok, x = y[s] == 1, np.arange(y.shape[1])
            ax.scatter(x[ok], np.full(ok.sum(), s), s=4.5, color="#257de0", linewidths=0)
            ax.scatter(x[~ok], np.full((~ok).sum(), s), s=4.5, facecolors="none", edgecolors="#f47230", linewidths=0.6)
        ax.set_ylim(len(y) - 0.4, -0.6); ax.set_xlim(-1, y.shape[1]); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{name.capitalize()}: {100 * y.mean():.0f}%", pad=3); ax.set_xlabel("24 rollouts")
        if i == 0:
            ax.set_ylabel("12 initial states", labelpad=1)
        for q in ax.spines.values():
            q.set_visible(False)
    fig.legend([plt.Line2D([], [], marker="o", linestyle="", color="#257de0", markersize=3), plt.Line2D([], [], marker="o", linestyle="", markerfacecolor="none", markeredgecolor="#f47230", markersize=3)],
               ["success", "failure"], loc="upper right", bbox_to_anchor=(0.9, 1.06), ncol=2, frameon=False, handletextpad=0.1, columnspacing=1.0, labelcolor=MUTED)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200); print(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("record", "render", "plot")); ap.add_argument("--policy", default="can_mh_h1"); ap.add_argument("--state", help="controller file; default: seed 430 of Y14 within 1.0 million simulator steps")
    ap.add_argument("--camera", default="agentview"); ap.add_argument("--out", default=str(REPO / "paper/figures/before_after.pdf"))
    a = ap.parse_args()
    if a.stage == "record" and not a.state:
        from final import within
        a.state = str(within(REPO / f"artifacts/phase3/y14_ours/{a.policy}__ours__s430", 1_000_000).relative_to(REPO))
    npz, meta, fr = REPO / f"artifacts/figures/before_after_{a.policy}_final.npz", REPO / f"results/figures/before_after_{a.policy}_final.json", REPO / f"artifacts/figures/before_after_{a.policy}_final_frames.npz"
    dict(record=lambda: record(a.policy, a.state, npz, meta), render=lambda: render(a.policy, npz, meta, a.camera, fr), plot=lambda: plot(meta, fr, a.out))[a.stage]()
