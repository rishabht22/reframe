"""Draw every result figure of the paper from results/summary.json.

    python scripts/make_figures.py [--out paper/figures] [NAME ...]
"""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PHASES = ("reach", "grasp", "transport", "place")
COLOR = dict(reach="#257de0", grasp="#f47230", transport="#00b894", place="#f2a600")
INK, MUTED, GRID, FROZEN, EVERY, SELECT = "#1f2328", "#5b6470", "#e3e6ea", "#5b6470", "#6a4ce2", "#1f2328"
TITLE = dict(can_success="Can, success", can_fast="Can, fast", can_precise="Can, precise", square_success="Square, success", square_fast="Square, fast")
COL, WIDE = 3.45, 7.1                                       # column and page width in inches
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.edgecolor": MUTED, "axes.linewidth": .6, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "xtick.major.width": .6, "ytick.major.width": .6, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42, "axes.axisbelow": True, "legend.frameon": False})


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=.6)
    ax.tick_params(length=2)


def interval(ax, x, d, color, marker="o", size=4.5, vertical=True, **kw):
    lo, hi = max(d["lo"], 0) if kw.pop("clip", False) else d["lo"], d["hi"]
    a, b = ([x, x], [lo, hi]) if vertical else ([lo, hi], [x, x])
    ax.plot(a, b, color=color, lw=1.4, solid_capstyle="round", zorder=3)
    p = (x, d["mean"]) if vertical else (d["mean"], x)
    ax.plot(*p, marker, color=color, ms=size, mec="white", mew=.7, zorder=4, **kw)


def teaser(S):
    """The four phases of both tasks, with the success rate after steering in that phase only."""
    fig = plt.figure(figsize=(WIDE, 2.25))
    outer = fig.add_gridspec(1, 2, wspace=.235, left=.055, right=.94, top=.93, bottom=.09)
    for g, (key, name) in zip(outer, (("can_success", "Can: put the can into its bin"), ("square_success", "Square: put the nut on the peg"))):
        inner = g.subgridspec(2, 4, height_ratios=[1.12, 1], hspace=.04, wspace=.05)
        for i, p in enumerate(PHASES):
            ax = fig.add_subplot(inner[0, i])
            ax.imshow(plt.imread(ROOT / f"paper/figures/frames/{key.split('_')[0]}_{p}.jpg"))
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set(visible=True, color=COLOR[p], linewidth=1.6)
            ax.set_title(p, pad=2.5)
        ax = fig.add_subplot(inner[1, :])
        c = S["cells"][key]
        for i, p in enumerate(PHASES):
            d = c[p]["objective"]
            ax.bar(i, 100 * d["mean"], width=.5, color=COLOR[p], zorder=2)
            hi = 100 * min(d["hi"], 1)
            ax.plot([i, i], [100 * max(d["lo"], 0), hi], color=INK, lw=.9, zorder=3)
            ax.text(i, hi + 2, f"{100 * d['mean']:.0f}%", va="bottom", ha="center", zorder=5, bbox=dict(fc="white", ec="none", pad=.6))
        lines = [(100 * c["frozen"]["objective"]["mean"], FROZEN, (0, (4, 2)), "not\nsteered"), (100 * c["everywhere"]["objective"]["mean"], EVERY, "-", "all\nphases"),
                 (100 * S["budget"][key]["rate"]["everywhere"]["40000"]["mean"], EVERY, (0, (1, 1.2)), "all, 4x\ntraining")]
        lines.sort(key=lambda l: l[0])
        gap = 27                                                                        # keep the labels apart
        at = [l[0] for l in lines]
        at = [min(at[1] - gap, at[0]), at[1], max(at[1] + gap, at[2])]
        at = [y - max(at[2] - 98, 0) for y in at]
        at = [min(y, at[2] - gap * (2 - i)) for i, y in enumerate(at)]
        for (y, col, ls, lab), t in zip(lines, at):
            ax.axhline(y, color=col, lw=1.1, ls=ls, zorder=1.5)
            ax.annotate(lab, (3.5, y), xytext=(3.62, t), ha="left", va="center", fontsize=7, linespacing=.9, color=INK, annotation_clip=False,
                        arrowprops=dict(arrowstyle="-", color=col, lw=.7, shrinkA=0, shrinkB=0))
        ax.set(xlim=(-.5, 3.5), ylim=(0, 100), xticks=[], yticks=[0, 50, 100])
        ax.set_ylabel("success (%)" if key == "can_success" else "", labelpad=1)
        ax.set_xlabel(name, labelpad=3)
        grid(ax)
    return fig


def conditions(S):
    """Success under each objective for every single-phase interface."""
    second = S.get("second_policy")                        # shown next to the five conditions, but not part of the primary analysis
    keys = [(k, name, S["cells"][k], S["prediction"]["picks"]["score"][k]) for k, name in TITLE.items()]
    if second:
        keys.append(("second", "Can policy 2, precise", second["cells"], second["prediction"]["picks"]["score"]["can8_precise"]))
    fig, axs = plt.subplots(1, len(keys), figsize=(WIDE, 2.02), sharey=True)
    order = ("reach", "grasp", "transport", "place", "everywhere_phase", "everywhere")
    for ax, (key, name, c, picks) in zip(axs, keys):
        f = 100 * c["frozen"]["objective"]["mean"]
        ax.axhline(f, color=FROZEN, lw=1, ls=(0, (4, 2)), zorder=1)
        for i, m in enumerate(order):
            if m not in c:
                continue
            d = {k: 100 * v for k, v in c[m]["objective"].items() if k != "values"}
            col = COLOR.get(m, EVERY)
            v = 100 * np.array(c[m]["objective"]["values"])
            ax.plot(np.full(len(v), i) + np.linspace(-.17, .17, len(v)), v, "o", ms=2.2, color=col, alpha=.45, mew=0, zorder=2)
            interval(ax, i, d, col)
            if m in PHASES:
                ax.text(i, 2, picks.count(m) or "", ha="center", va="bottom", fontsize=7.5, color=INK)
        ax.set(title=name, xticks=range(6), xlim=(-.5, 5.5), ylim=(0, 100))
        ax.set_xticklabels([*PHASES, "all, per phase", "all"], rotation=40, ha="right", rotation_mode="anchor")
        grid(ax)
    axs[0].set_ylabel("success (%)")
    axs[0].annotate("not steered", (5.5, 100 * S["cells"]["can_success"]["frozen"]["objective"]["mean"]), xytext=(0, -2), textcoords="offset points", ha="right", va="top", fontsize=7)
    if second:
        axs[-1].set_facecolor("#f6f6f8")
    fig.subplots_adjust(left=.055, right=.995, top=.9, bottom=.265, wspace=.07)
    return fig


def prediction(S):
    """Steering score before adaptation against the measured gain, and how the rules for choosing a phase compare."""
    P = S["prediction"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDE, 2.3), width_ratios=[1.15, 1])
    shape = dict(can_success="o", can_fast="v", can_precise="D", square_success="s", square_fast="P")
    for key, mk in shape.items():
        for p in PHASES:
            x, y = P["score"][key][p]["mean"], P["phase_gain"][key][p]
            a.plot([x, x], [100 * y["lo"], 100 * y["hi"]], color=COLOR[p], lw=.7, alpha=.45, zorder=2)
            a.plot(x, 100 * y["mean"], mk, color=COLOR[p], ms=5.5, mec="white", mew=.6, zorder=3)
    a.axhline(0, color=MUTED, lw=.6); a.axvline(0, color=MUTED, lw=.6)
    a.set(xlabel="steering score (before adaptation)", ylabel="gain after adaptation (points)")
    grid(a, "both")
    h = [Line2D([], [], color=COLOR[p], lw=3, label=p) for p in PHASES] + [Line2D([], [], color=MUTED, marker=m, lw=0, ms=5, label=TITLE[k]) for k, m in shape.items()]
    a.legend(handles=h, ncol=1, loc="center left", bbox_to_anchor=(1.0, .5), handlelength=1.1, labelspacing=.25, borderaxespad=.3)
    rows = [("hindsight", "best phase in hindsight"), ("score", "steering score (ours)"), ("share", "outcome is decided"), ("failure", "where failures end"), ("divergence", "actions differ (PCM-style)"),
            ("time", "most decisions"), ("response", "largest action response"), ("always_grasp", "always grasp"), ("always_reach", "always reach")]
    for i, (k, lab) in enumerate(rows):
        d = {q: 100 * v for q, v in P["rules"][k]["gain"].items() if q != "values"}
        interval(b, -i, d, COLOR["grasp"] if k == "score" else MUTED, vertical=False)
    m = 100 * P["any_phase_gain"]["mean"]
    b.axvline(m, color=MUTED, lw=1, ls=(0, (4, 2)), zorder=1)
    b.annotate("random phase", (m, .6), xytext=(2, 0), textcoords="offset points", fontsize=7, va="bottom", ha="left")
    b.set(yticks=[-i for i in range(len(rows))], yticklabels=[l for _, l in rows], ylim=(-len(rows) + .4, .9), xlabel="gain in success of the chosen phase (points)")
    grid(b, "x")
    b.tick_params(axis="y", length=0)
    fig.subplots_adjust(left=.075, right=.985, top=.93, bottom=.17, wspace=1.06)
    return fig


def forest(S, rows, keys=("can_success", "square_success"), xlabel="success (%)"):
    """One row per method. Filled: 10,000 gradient updates. Open: 40,000, where they were run."""
    fig, axs = plt.subplots(1, 2, figsize=(COL, .235 * len(rows) + .62), sharey=True)
    for ax, key in zip(axs, keys):
        c = S["cells"][key]
        ax.axvline(100 * c["frozen"]["objective"]["mean"], color=FROZEN, lw=1, ls=(0, (4, 2)), zorder=1)
        for i, (m, _) in enumerate(rows):
            if m not in c:
                continue
            d = {k: 100 * v for k, v in c[m]["objective"].items() if k != "values"}
            col = COLOR["grasp"] if m.startswith("selected") else EVERY if m.startswith("everywhere") else MUTED
            long = S["budget"][key]["rate"].get(m, {}).get("40000") or c.get(f"{m}_x4", {}).get("objective")
            interval(ax, -i + .17 * bool(long), d, col, vertical=False)
            if long:
                ax.plot([100 * long["lo"], 100 * long["hi"]], [-i - .17] * 2, color=col, lw=1.1, zorder=3)
                ax.plot(100 * long["mean"], -i - .17, "o", mfc="white", mec=col, mew=1.1, ms=4, zorder=4)
        ax.set(title=TITLE[key], yticks=[-i for i in range(len(rows))], yticklabels=[l for _, l in rows], ylim=(-len(rows) + .4, .6), xlabel=xlabel)
        grid(ax, "x")
        ax.tick_params(axis="y", length=0)
    return fig


def baselines(S):
    return forest(S, [("selected", "selected phase (ours)"), ("everywhere", "all phases"), ("everywhere_phase", "all phases, limit per phase"),
                      ("dsrl_style", "DSRL-style"), ("pss_style", "PSS-style, 8 directions"), ("random_k8", "8 random directions")])


def ablations(S):
    return forest(S, [("selected", "best-scored phase (ours)"), ("top2", "two best phases"), ("top3", "three best phases"), ("everywhere_phase", "all four phases"),
                      ("pss_style", "8 dir., all phases alike"), ("phase_k8", "8 dir. for each phase"), ("shuffled_k8", "8 dir. of wrong phase"), ("randphase_k8", "8 random dir. per phase")])


def data(S):
    """Success against the number of source episodes. Filled: 10,000 gradient updates. Open: 40,000."""
    fig, axs = plt.subplots(1, 2, figsize=(COL, 1.85), sharey=True)
    for ax, key in zip(axs, ("can_success", "square_success")):
        c = S["cells"][key]
        n = (100, 300, 1200)
        ax.axhline(100 * c["frozen"]["objective"]["mean"], color=FROZEN, lw=1, ls=(0, (4, 2)), zorder=1)
        for j, (m, col, lab) in enumerate((("selected", COLOR["grasp"], "selected phase"), ("everywhere", EVERY, "all phases"))):
            D = [c[m if k == 1200 else f"{m}_n{k}"]["objective"] for k in n]
            x = np.array(n) * (1.05 if j else 1 / 1.05)
            ax.plot(x, [100 * d["mean"] for d in D], color=col, lw=1.6, zorder=3, label=lab)
            for a, d in zip(x, D):
                interval(ax, a, {k: 100 * v for k, v in d.items() if k != "values"}, col)
            if f"{m}_n100_x4" in c:                        # the same with 40,000 updates
                D, x = [*(c[f"{m}_n{k}_x4"]["objective"] for k in n[:2]), S["budget"][key]["rate"][m]["40000"]], x * (1.13 if j else 1 / 1.13)
                ax.plot(x, [100 * d["mean"] for d in D], color=col, lw=1.2, ls=(0, (3, 1.5)), zorder=3)
                for a, d in zip(x, D):
                    ax.plot([a, a], [100 * d["lo"], 100 * d["hi"]], color=col, lw=1, zorder=3)
                    ax.plot(a, 100 * d["mean"], "o", mfc="white", mec=col, mew=1.1, ms=4, zorder=4)
        ax.set_xscale("log")
        ax.minorticks_off()
        ax.set(title=TITLE[key], xticks=n, xticklabels=n, xlabel="source episodes", ylim=(0, 100))
        grid(ax)
    axs[0].set_ylabel("success (%)")
    axs[0].legend(loc="lower right", handlelength=1.4)
    return fig


def budget(S):
    """Success against the number of gradient updates."""
    fig, axs = plt.subplots(1, 2, figsize=(COL, 2.05), sharey=True)
    style = dict(selected=(COLOR["grasp"], "-", "selected phase"), everywhere=(EVERY, "-", "all phases, one actor"),
                 composed=(COLOR["transport"], "-", "all phases, four actors"), dsrl_style=("#008a17", (0, (4, 1.5)), "DSRL-style"))
    n = [2500, 10_000, 40_000, 160_000]
    for ax, key in zip(axs, ("can_success", "square_success")):
        b = S["budget"][key]["rate"]
        ax.axhline(100 * S["cells"][key]["frozen"]["objective"]["mean"], color=FROZEN, lw=1, ls=(0, (4, 2)), zorder=1)
        for j, (m, (col, ls, lab)) in enumerate(style.items()):
            x = np.array([int(k) for k in b[m]]) * 1.13 ** (j - 1.5)
            ax.plot(x, [100 * d["mean"] for d in b[m].values()], color=col, ls=ls, lw=1.6, zorder=3, label=lab)
            for a, d in zip(x, b[m].values()):
                interval(ax, a, {k: 100 * d[k] for k in ("mean", "lo", "hi")}, col, size=4)
        ax.set_xscale("log")
        ax.minorticks_off()
        ax.set(title=TITLE[key], xticks=n, xticklabels=["2.5k", "10k", "40k", "160k"], xlabel="gradient updates", ylim=(20, 100), xlim=(1700, 240_000))
        grid(ax)
    axs[0].set_ylabel("success (%)")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(.53, 1.16), handlelength=1.6, columnspacing=1.2)
    return fig


def online(S):
    """Success during the online stage: mean and range over the replicates. The first point is the policy after the offline stage."""
    fig, axs = plt.subplots(1, 2, figsize=(COL, 1.95), sharey=True)
    style = dict(selected=(COLOR["grasp"], "-", "selected phase"), everywhere=(EVERY, "-", "all phases"), dsrl_style=("#008a17", (0, (4, 1.5)), "DSRL-style"), residual=(MUTED, (0, (1.5, 1)), "residual"))
    for ax, key in zip(axs, ("can_success", "square_success")):
        o, c = S["online"][key], S["cells"][key]
        ax.axhline(100 * c["frozen"]["objective"]["mean"], color=FROZEN, lw=1, ls=(0, (4, 2)), zorder=1)
        for m, (col, ls, lab) in style.items():
            start = c.get(m, c["frozen"])["objective"]["values"]
            g, Y = np.append(0, o["curves"]["steps"]) / 1000, 100 * np.column_stack([start, o["curves"][m]])
            ax.plot(g, np.nanmean(Y, 0), color=col, ls=ls, lw=1.6, label=lab, zorder=3)
            if m in ("selected", "everywhere"):
                ax.fill_between(g, np.nanmin(Y, 0), np.nanmax(Y, 0), color=col, alpha=.13, lw=0, zorder=2)
        ax.set(title=TITLE[key], xlabel="online steps (thousands)", ylim=(0, 100))
        grid(ax)
    axs[0].set_ylabel("success (%)")
    axs[0].legend(loc="lower right", handlelength=1.8, labelspacing=.2)
    return fig


def grasps(S):
    """Where the gripper closes. Top: success of the frozen policy depends on it. Bottom: what steering changes."""
    fig, axs = plt.subplots(2, 2, figsize=(COL, 2.55), sharex="col", height_ratios=[1, 1.15])
    span = dict(can_success=(-20, 90, 7.5), square_success=(-10, 100, 7.5))
    for (a, b), key, lab in zip(axs.T, ("can_success", "square_success"), ("height above can centre (mm)", "position along handle (mm)")):
        g, (lo, hi, w) = S["grasps"][key], span[key]
        c = 1000 * np.array(g["source"]["centre"])
        a.plot(c, [100 * d["mean"] for d in g["source"]["success"]], color=FROZEN, lw=1.4, zorder=2)
        for q, d in zip(c, g["source"]["success"]):
            interval(a, q, {k: 100 * v for k, v in d.items() if k != "values"}, FROZEN, size=4)
        edges = np.arange(lo, hi + w, w)
        for m, col, l in (("frozen", FROZEN, "not steered"), ("everywhere", EVERY, "all phases"), ("selected", COLOR["grasp"], "selected")):
            h = np.mean([np.histogram(np.clip(1000 * np.array(v), lo, hi), edges)[0] / len(v) for v in g["methods"][m]["values"]], 0)
            b.plot((edges[1:] + edges[:-1]) / 2, 100 * h, color=col, lw=1.6, ls=(0, (4, 2)) if m == "frozen" else "-", label=l, zorder=3)
        a.set(title=TITLE[key].split(",")[0], ylim=(0, 100), xlim=(lo, hi))
        b.set(ylim=(0, None), xlabel=lab)
        grid(a); grid(b)
    axs[0, 0].set_ylabel("success (%)")
    axs[1, 0].set_ylabel("episodes (%)")
    axs[1, 1].legend(loc="upper left", handlelength=1.2, labelspacing=.2, borderaxespad=0, handletextpad=.4)
    fig.subplots_adjust(wspace=.22, hspace=.14)
    fig.align_ylabels(axs[:, 0])
    return fig


def paths(S):
    """Gripper paths of the first 60 evaluation episodes of replicate 1, drawn around the object, up to the first closing."""
    from matplotlib.patches import Rectangle
    D = json.loads((ROOT / "results" / "paths.json").read_text())
    fig, axs = plt.subplots(1, 4, figsize=(WIDE, 1.95), width_ratios=[1, 1, 1, 1])
    good, bad = "#257de0", "#d1495b"
    panels = [("can", "frozen", "Can: not steered"), ("can", S["prediction"]["picks"]["score"]["can_success"][0], "Can: selected phase"),
              ("square", "frozen", "Square: not steered"), ("square", S["prediction"]["picks"]["score"]["square_success"][0], "Square: selected phase")]
    for ax, (task, m, title) in zip(axs, panels):
        shapes = [(-25, -40, 50, 80)] if task == "can" else [(-43.75, -43.75, 21, 87.5), (22.75, -43.75, 21, 87.5), (-31.25, 22.75, 62.5, 21), (-31.25, -43.75, 62.5, 21), (28.75, -15.9, 50.5, 31.75)]
        for x, y, w, h in shapes:                          # collision shapes of the simulator model [mm]
            ax.add_patch(Rectangle((x, y), w, h, fc="#d9dde2", ec="none", zorder=1))
        for e in sorted(D[task][m], key=lambda e: e["success"]):
            q, col = np.array(e["path"]), good if e["success"] else bad
            ax.plot(*q.T, color=col, lw=.5, alpha=.4, zorder=2)
            if e["closed"]:
                ax.plot(*q[-1], "o" if e["success"] else "X", ms=3 if e["success"] else 3.6, color=col, mec="white", mew=.3, zorder=4)
        n = sum(e["success"] for e in D[task][m])
        ax.set(title=f"{title}\n{n} of {len(D[task][m])} episodes succeed", aspect="equal", xlabel="side view (mm)" if task == "can" else "top view (mm)", **(dict(xlim=(-85, 85), ylim=(-45, 125)) if task == "can" else dict(xlim=(-65, 105), ylim=(-85, 85))))
        ax.tick_params(length=2)
    axs[0].set_ylabel("height above can centre (mm)")
    fig.legend(handles=[Line2D([], [], color=good, marker="o", ms=3.5, lw=.8, label="episode succeeds"), Line2D([], [], color=bad, marker="X", ms=4, lw=.8, label="episode fails")],
               loc="lower center", ncol=2, bbox_to_anchor=(.5, -.09))
    fig.subplots_adjust(wspace=.28)
    return fig


def films(S):
    """Single episodes: the same start and noise without and with steering. Frames from scripts/render_frames.py films."""
    D = ROOT / "paper" / "figures" / "frames"
    info = json.loads((D / "films.json").read_text())
    moments = (("closes", "gripper closes"), ("later", "40 steps later"), ("end", "end"))
    fig = plt.figure(figsize=(WIDE, 3.62))
    outer = fig.add_gridspec(1, 2, wspace=.05, left=.045, right=.999, top=.915, bottom=.002)
    for g, (task, name) in zip(outer, (("can", "Can"), ("square", "Square"))):
        inner = g.subgridspec(2, 1, hspace=.07)
        for b, case in enumerate(("rescued", "harmed")):
            block = inner[b].subgridspec(2, 3, hspace=.03, wspace=.03)
            for i, k in enumerate(("frozen", "steered")):
                e = info[task]["episodes"].get(f"{case}_{k}")
                for j, (m, lab) in enumerate(moments):
                    ax = fig.add_subplot(block[i, j])
                    ax.set_xticks([]); ax.set_yticks([])
                    if e:
                        ax.imshow(plt.imread(D / f"film_{task}_{case}_{k}_{m}.jpg"), aspect="auto")
                    good = e and e["success"]
                    for s in ax.spines.values():
                        s.set(visible=True, color="#257de0" if good else "#d1495b", linewidth=1.3 if m == "end" else .4)
                    if m == "end" and e:
                        ax.text(.97, .05, "success" if good else "failure", transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5, color=INK, bbox=dict(fc="white", ec="none", pad=1, alpha=.9))
                    if b == 0 and i == 0:
                        ax.set_title(lab if j != 1 else f"{name}\n{lab}", pad=3, fontsize=7.5, va="baseline")
                    if j == 0 and task == "can":
                        ax.set_ylabel("not steered" if k == "frozen" else "steered", fontsize=7.5, labelpad=2)
    fig.text(.001, .69, "steering helps", rotation=90, va="center", fontsize=8, weight="bold")
    fig.text(.001, .23, "steering harms", rotation=90, va="center", fontsize=8, weight="bold")
    return fig


def offsets(S):
    """Success when the observed object position is wrong by a constant offset."""
    fig, axs = plt.subplots(1, 2, figsize=(COL, 1.75), sharey=True)
    for ax, key in zip(axs, ("can_success", "square_success")):
        R = S["offsets"][key]["rate"]
        sds = sorted(R["frozen"], key=float)
        x = np.array([1000 * float(s) for s in sds])
        for j, (m, col, lab) in enumerate((("frozen", FROZEN, "not steered"), ("everywhere", EVERY, "all phases"), ("selected", COLOR["grasp"], "selected"))):
            ax.plot(x + .5 * (j - 1), [100 * R[m][s]["mean"] for s in sds], color=col, lw=1.6, ls=(0, (4, 2)) if m == "frozen" else "-", label=lab, zorder=3)
            for a, s in zip(x + .5 * (j - 1), sds):
                interval(ax, a, {k: 100 * v for k, v in R[m][s].items() if k != "values"}, col)
        ax.set(title=TITLE[key], xticks=x, xlabel="position error, s.d. (mm)", ylim=(0, 100))
        grid(ax)
    axs[0].set_ylabel("success (%)")
    axs[1].legend(loc="upper right", handlelength=1.6, labelspacing=.2)
    return fig


def noise(S):
    """Success of the frozen policy when its noise is made smaller, without any learning."""
    fig, axs = plt.subplots(1, 2, figsize=(COL, 1.85), sharey=True)
    for ax, key in zip(axs, ("can_success", "square_success")):
        c, M = S["cells"][key], S["mixed"][key]
        d = c["selected"]["objective"]
        ax.axhspan(100 * d["lo"], 100 * d["hi"], color=COLOR["grasp"], alpha=.18, lw=0, zorder=1)
        ax.axhline(100 * d["mean"], color=COLOR["grasp"], lw=1.4, zorder=2, label="trained actor, selected phase")
        lines = ((0, INK, "-", "o", "less noise, all phases", {0: "zero_noise", .25: "quarter_noise", .5: "half_noise", .75: "most_noise"}),
                 (.025, "#257de0", (0, (4, 1.5)), "s", "less noise, selected phase", {0: "zero_noise_selected", .5: "half_noise_selected"}))
        for dx, col, ls, mk, lab, names in lines:
            pts = [(f + dx, M[m]) for f, m in names.items()] + [(1 + dx, c["frozen"]["objective"])]
            ax.plot([f for f, _ in pts], [100 * v["mean"] for _, v in pts], color=col, ls=ls, lw=1.4, zorder=3, label=lab)
            for f, v in pts:
                interval(ax, f, {k: 100 * v[k] for k in ("mean", "lo", "hi")}, col, marker=mk, size=4)
        ax.set(title=TITLE[key], xticks=[0, .25, .5, .75, 1], xticklabels=["0", ".25", ".5", ".75", "1"], xlabel="scale of the noise", ylim=(0, 100), xlim=(-.07, 1.1))
        grid(ax)
    axs[0].set_ylabel("success (%)")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(.53, 1.17), handlelength=1.8, columnspacing=1)
    return fig


FIGURES = dict(noise=noise, teaser=teaser, conditions=conditions, prediction=prediction, baselines=baselines, ablations=ablations, budget=budget, data=data, online=online, grasps=grasps, paths=paths, films=films, offsets=offsets)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", default=list(FIGURES))
    ap.add_argument("--summary", type=Path, default=ROOT / "results" / "summary.json")
    ap.add_argument("--out", type=Path, default=ROOT / "paper" / "figures")
    a = ap.parse_args()
    S = json.loads(a.summary.read_text())
    for n in a.names:
        fig = FIGURES[n](S)
        tight = {} if n in ("teaser", "conditions", "prediction", "films") else dict(bbox_inches="tight", pad_inches=.01)
        fig.savefig(a.out / f"{n}.pdf", metadata=dict(CreationDate=None), **tight)
        plt.close(fig)
        print(n)
