#!/usr/bin/env python3
"""Figure: the same start with different noise.  Camera frames of one success and one failure, and the outcome of every recorded episode of the first starts.

  python scripts/figures/same_start.py render --policy can_unet --logs y1_recordings    # one simulator, replays two recorded episodes
  python scripts/figures/same_start.py plot   --policy can_unet --logs y1_recordings    # -> paper/figures/same_start.pdf

Nothing is picked by hand: the start is the first one that succeeds in half of its recorded episodes, and the episodes are its first success and its first failure.  Both are shown at the
same times: thirds of the successful episode.  ``render`` stops with an error unless the replay reproduces the recorded observations.
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
import numpy as np  # noqa: E402

from reframe.paths import REPO  # noqa: E402

STARTS = 12


def pick(y):
    s = int(np.flatnonzero(y.sum(1) == y.shape[1] // 2)[0])
    return s, int(np.argmax(y[s] == 1)), int(np.argmax(y[s] == 0))


def render(policy, logs, camera, dst, size=(800, 800), keep=(0.10, 0.75)):
    from robosuite.utils.binding_utils import MjRenderContextOffscreen

    from reframe.fastsim import rollout as ro
    m = json.loads((REPO / f"results/{logs}/{policy}.json").read_text())
    y = np.array(m["scores"])
    s, good, bad = pick(y)
    f = next(f for f in sorted((REPO / f"artifacts/phase3/{logs}/{policy}").glob("[0-9]*.npz"), reverse=True) if int(f.stem) <= s)
    d, R = np.load(f), y.shape[1]
    gen, sim = ro.make(policy, 1)
    he, saved, info = gen.spec.execute, {}, {}
    n_good = int((d["episode"] == s * R + good).sum())
    times = [0, n_good // 3, 2 * n_good // 3, n_good]
    for k in (good, bad):
        o, x = d["obs"][d["episode"] == s * R + k], d["noise"][d["episode"] == s * R + k]
        q, worst = sim.reset(0, ro.start_seed(m["seed"], s)), 0.0
        for t in range(len(o)):
            worst = max(worst, float(np.abs(q.astype(np.float32) - o[t]).max()))
            if t in times:
                saved[k, times.index(t)] = sim.save(0)
            r = sim.step_chunk(0, gen.decode(np.repeat(q[None], 8, 0), np.repeat(x[t][None], 8, 0)).numpy()[0, :he])     # batches of 8, as recorded
            q = r.obs
        saved.setdefault((k, 3), sim.save(0))
        info[k] = dict(steps=(len(o) - 1) * he + r.steps, success=r.success, largest_difference=worst)
        if worst > 1e-3 or r.success != bool(y[s, k]):
            sys.exit(f"the replay differs from the recorded episode: {info[k]}")
    env = sim.env.env.sim
    ctx = MjRenderContextOffscreen(env, device_id=-1)
    ctx.vopt.geomgroup[0], ctx.vopt.geomgroup[1] = 0, 1                      # visual surfaces, not collision shapes
    env.add_render_context(ctx)
    frames = []
    for k in (good, bad):
        for j in range(4):
            sim._copy(env.data._data, saved[k, j][0])
            env.forward()
            frames.append(env.render(camera_name=camera, width=size[0], height=size[1])[::-1][int(keep[0] * size[1]):int(keep[1] * size[1])].copy())
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst, frames=np.stack(frames))
    meta = dict(policy=policy, logs=logs, start=s, success=good, failure=bad, steps=[t * he for t in times], replay={str(k): v for k, v in info.items()})
    (REPO / "results/figures").mkdir(parents=True, exist_ok=True)
    (REPO / f"results/figures/same_start_{policy}.json").write_text(json.dumps(meta, indent=1))
    print(meta)


def plot(policy, logs, src, out):
    from style import INK, MUTED, PAGE, plt
    y = np.array(json.loads((REPO / f"results/{logs}/{policy}.json").read_text())["scores"])
    m = json.loads((REPO / f"results/figures/same_start_{policy}.json").read_text())
    F = np.load(src)["frames"]
    fig = plt.figure(figsize=(PAGE, 2.35))
    gs = fig.add_gridspec(1, 2, width_ratios=(4.55, 1.75), wspace=0.1)
    g = gs[0].subgridspec(2, 4, wspace=0.03, hspace=0.05)
    for i in range(2):
        for j in range(4):
            ax = fig.add_subplot(g[i, j]); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            ax.imshow(F[4 * i + j], aspect="auto")
            for q in ax.spines.values():
                q.set_visible(False)
            if i == 0:
                ax.set_title("initial state" if j == 0 else f"step {m['steps'][j]}", pad=3)
            if j == 0:
                ax.set_ylabel(("noise A", "noise B")[i], color=INK)
    ax = fig.add_subplot(gs[1]); ax.grid(False)
    for s in range(STARTS):
        ok = y[s] == 1
        x = np.arange(y.shape[1])
        ax.scatter(x[ok], np.full(ok.sum(), s), s=9, color="#257de0", linewidths=0)
        ax.scatter(x[~ok], np.full((~ok).sum(), s), s=9, facecolors="none", edgecolors="#f47230", linewidths=0.7)
    ax.set_ylim(STARTS - 0.4, -0.6); ax.set_xlim(-0.8, y.shape[1] - 0.2)
    ax.set_yticks([0, STARTS - 1]); ax.set_yticklabels(["1", str(STARTS)]); ax.set_xticks([])
    ax.set_ylabel("Initial state", labelpad=-6); ax.set_xlabel("24 rollouts with different noise")
    ax.tick_params(length=0)
    for q in ax.spines.values():
        q.set_visible(False)
    ax.legend([plt.Line2D([], [], marker="o", linestyle="", color="#257de0", markersize=3.5), plt.Line2D([], [], marker="o", linestyle="", markerfacecolor="none", markeredgecolor="#f47230", markersize=3.5)],
              ["success", "failure"], loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=2, frameon=False, handletextpad=0.1, columnspacing=1.2, borderpad=0)
    ax.tick_params(axis="y", colors=MUTED)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200); print(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("render", "plot")); ap.add_argument("--policy", default="can_unet"); ap.add_argument("--logs", default="y1_recordings")
    ap.add_argument("--camera", default="agentview"); ap.add_argument("--out", default=str(REPO / "paper/figures/same_start.pdf"))
    a = ap.parse_args()
    npz = REPO / "artifacts/figures" / f"same_start_{a.policy}.npz"
    render(a.policy, a.logs, a.camera, npz) if a.stage == "render" else plot(a.policy, a.logs, npz, a.out)
