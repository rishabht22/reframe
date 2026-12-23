"""Take trained actors apart and put them together, without further training. Exploratory analysis, added after the protocol was registered.

    python scripts/eval_mixed.py --replicates 1 2 3 4 5

  composed           four actors, each trained alone in one phase, each used in its own phase (all conditions)
  composed_top2      the same with the two phases of the highest score (Can success and Square success)
  composed_quarter   composed, but every actor was trained with a quarter of the updates (Can success and Square success, needs the runs of
                     make_jobs.py budget)
  selected_quarter   only the actor of the selected phase, trained with a quarter of the updates (the same two)
  everywhere_gated   the actor that was trained to steer everywhere (limit per phase), used only in the selected phase (the same two)

They tell whether steering everywhere fails because of what the actor does in the other phases, or because of how it was trained. Resets and
noise are those of the main runs. Writes eval.jsonl and done.json to mixed/<ckpt>/<objective>/<name>/r<replicate>.

    python scripts/eval_mixed.py --group confirm --names composed --replicates 6 7 8 9 10 11

evaluates the new replicates of the registered follow-up and writes next to their runs.
"""
import argparse
import json
import multiprocessing as mp
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")


class ByPhase:
    """One agent per phase."""

    def __init__(self, agents: dict):
        self.agents, self.last_kl = agents, 0.0

    def __getattr__(self, name):
        return getattr(next(iter(self.agents.values())), name)

    def act(self, s, xi):
        import numpy as np
        a = self.agents[int(np.argmax(s[24:28]))]
        out = a.act(s, xi)
        self.last_kl = a.last_kl
        return out


def work(job):
    import numpy as np
    from reframe.steer.phases import PHASES
    from reframe.steer.seeds import runs_root
    from reframe.steer.train import load_run, replay
    group, ckpt, objective, r, name, ranked = job
    out = runs_root() / ("mixed" if group == "main" else group) / ckpt / objective / name / f"r{r}"
    runs = runs_root() / group / ckpt / objective
    if (out / "done.json").exists():
        return job, "exists"
    on = ranked[:1] if name in ("everywhere_gated", "selected_quarter") else ranked[:2] if name == "composed_top2" else ranked
    if name == "everywhere_gated":
        run = load_run(runs / "everywhere_phase" / f"r{r}")
    else:
        part = lambda p: runs_root() / "parts" / ckpt / objective / f"{p}_quarter" / f"r{r}" if name.endswith("_quarter") else runs / p / f"r{r}"
        parts = {p: load_run(part(p)) for p in on}
        run = load_run(runs / ("everywhere" if group == "main" else "everywhere_x4") / f"r{r}")
        run.agent = ByPhase({PHASES.index(p): v.agent for p, v in parts.items()})
    run.itf.active = np.isin(np.arange(4), [PHASES.index(p) for p in on])
    rows = [dict(steps=0, mode="sample", **replay(run, s)) for s in run.eval_seeds]
    out.mkdir(parents=True, exist_ok=True)
    (out / "eval.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    (out / "done.json").write_text(json.dumps(dict(objective=float(np.mean([x["objective"] for x in rows])), phases=on)))
    return job, np.mean([x["objective"] for x in rows])


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from make_jobs import CONDITIONS, MAIN, ranking
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--replicates", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--group", default="main", choices=["main", "confirm"])
    ap.add_argument("--names", nargs="+", default=["composed", "composed_top2", "everywhere_gated"])
    a = ap.parse_args()
    names = lambda k: [n for n in a.names if k in MAIN or n == "composed"]
    jobs = [(a.group, c, o, r, n, ranking(c, o, r)) for r in a.replicates for c, o in CONDITIONS[::-1] for n in names((c, o))]
    with mp.get_context("spawn").Pool(a.workers, maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(work, jobs):
            print(*r, flush=True)
