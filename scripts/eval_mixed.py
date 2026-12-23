"""Take trained actors apart and put them together, without further training. Exploratory analysis, added after the protocol was registered.

    python scripts/eval_mixed.py --replicates 1 2 3 4 5

  composed           four actors, each trained alone in one phase, each used in its own phase (all conditions)
  composed_top2      the same with the two phases of the highest score (Can success and Square success)
  composed_quarter   composed, but every actor was trained with a quarter of the updates (Can success and Square success, needs the runs of
                     make_jobs.py budget)
  selected_quarter   only the actor of the selected phase, trained with a quarter of the updates (the same two)
  zero_noise, quarter_noise, half_noise, most_noise, box_noise   no actor: the noise eps is replaced by 0, eps / 4, eps / 2, 3 eps / 4 or 1.5 tanh(eps),
                     the untrained DSRL-style actor (the same two). With _selected at the end only in the selected phase, with _reach, _grasp,
                     _transport or _place only in this phase (skipped where it is the selected phase)
  selected_mean, selected_scale, everywhere_mean, everywhere_scale   the trained actor of the main runs, but only its mean (noise scale 1) or only
                     its noise scale (mean 0) (the same two)
  everywhere_gated   the actor that was trained to steer everywhere (limit per phase), used only in the selected phase (the same two)

They tell whether steering everywhere fails because of what the actor does in the other phases, or because of how it was trained, and whether a
smaller noise alone explains the gains. Resets and noise are those of the main runs. Writes eval.jsonl and done.json to mixed/<ckpt>/<objective>/<name>/r<replicate>.
"""
import argparse
import json
import multiprocessing as mp
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np


NOISE = dict(zero_noise=lambda e: 0 * e, quarter_noise=lambda e: 0.25 * e, half_noise=lambda e: 0.5 * e, most_noise=lambda e: 0.75 * e,
             box_noise=lambda e: 1.5 * np.tanh(e))
PART = ("mean", "scale")


class NoActor:
    """Transforms the noise in the same way in every state."""

    def __init__(self, f):
        self.f, self.last_kl = f, 0.0

    def act(self, s, xi):
        return self.f(xi)


class PartActor:
    """A trained actor N(mu, sd^2) of which only the mean or only the noise scale is used."""

    def __init__(self, agent, part):
        self.agent, self.part, self.last_kl = agent, part, 0.0

    def act(self, s, xi):
        mu = self.agent.act(s, None)
        return mu + xi if self.part == "mean" else self.agent.act(s, xi) - mu


class ByPhase:
    """One agent per phase."""

    def __init__(self, agents: dict):
        self.agents, self.last_kl = agents, 0.0

    def __getattr__(self, name):
        return getattr(next(iter(self.agents.values())), name)

    def act(self, s, xi):
        a = self.agents[int(np.argmax(s[24:28]))]
        out = a.act(s, xi)
        self.last_kl = a.last_kl
        return out


def build(ckpt, objective, r, name, ranked):
    """The run with the actor that ``name`` stands for, and the phases in which it steers. ``ranked``: phases by falling score."""
    from reframe.steer.phases import PHASES
    from reframe.steer.seeds import runs_root
    from reframe.steer.train import load_run
    runs = runs_root() / "main" / ckpt / objective
    base, _, where = name.rpartition("_")
    if base in NOISE and where in PHASES:
        ranked, name = [where, *(p for p in ranked if p != where)], f"{base}_selected"
    on = ranked[:1] if name in ("everywhere_gated", "selected_quarter") or name.endswith("_selected") or name in ("selected_mean", "selected_scale") else ranked[:2] if name == "composed_top2" else ranked
    if name == "everywhere_gated":
        run = load_run(runs / "everywhere_phase" / f"r{r}")
    elif (f := NOISE.get(name.removesuffix("_selected"))) is not None:
        run = load_run(runs / "everywhere" / f"r{r}")
        run.agent = NoActor(f)
    elif name.split("_")[-1] in PART:
        run = load_run(runs / (ranked[0] if name.startswith("selected") else "everywhere") / f"r{r}")
        run.agent = PartActor(run.agent, name.split("_")[-1])
    else:
        part = lambda p: runs_root() / "parts" / ckpt / objective / f"{p}_quarter" / f"r{r}" if name.endswith("_quarter") else runs / p / f"r{r}"
        parts = {p: load_run(part(p)) for p in on}
        run = load_run(runs / "everywhere" / f"r{r}")
        run.agent = ByPhase({PHASES.index(p): v.agent for p, v in parts.items()})
    run.itf.active = np.isin(np.arange(4), [PHASES.index(p) for p in on])
    return run, on


def work(job):
    from reframe.steer.seeds import runs_root
    from reframe.steer.train import replay
    ckpt, objective, r, name, ranked = job
    out = runs_root() / "mixed" / ckpt / objective / name / f"r{r}"
    if (out / "done.json").exists():
        return job, "exists"
    if name == f"half_noise_{ranked[0]}":
        return job, "same as half_noise_selected"
    run, on = build(*job)
    rows = [dict(steps=0, mode="sample", **replay(run, s)) for s in run.eval_seeds]
    out.mkdir(parents=True, exist_ok=True)
    (out / "eval.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    (out / "done.json").write_text(json.dumps(dict(objective=float(np.mean([x["objective"] for x in rows])), phases=on)))
    return job, np.mean([x["objective"] for x in rows])


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from make_jobs import CAN8, CONDITIONS, MAIN, ranking
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--replicates", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--names", nargs="+", default=["composed", "composed_top2", "everywhere_gated"])
    a = ap.parse_args()
    names = lambda k: [n for n in a.names if k in MAIN or n == "composed" and k in CONDITIONS or n in ("half_noise", "half_noise_selected") and k[0] == CAN8]
    jobs = [(c, o, r, n, ranking(c, o, r)) for r in a.replicates for c, o in [*CONDITIONS[::-1], (CAN8, "precise")] for n in names((c, o))]
    with mp.get_context("spawn").Pool(a.workers, maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(work, jobs):
            print(*r, flush=True)
