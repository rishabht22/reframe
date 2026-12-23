"""Write the job list of a registered stage. The protocol is in RESEARCH_PLAN.md.

    python scripts/make_jobs.py single   > jobs.json     # frozen, everywhere, each phase alone, all objectives
    python scripts/run_jobs.py jobs.json

Replicate r (1 to 5) has its own source rollouts (run seed 10 + r), interfaces, scores, network initialisation, training episodes and
evaluation episodes. Stages that steer in a *selected* phase read that replicate's steering score.
"""
import argparse
import json
import sys

import numpy as np

from reframe.steer.phases import PHASES
from reframe.steer.seeds import runs_root

CAN, CAN8, SQUARE = "can_dppo_e5000", "can_dppo_e8000", "square_dsrl_td100_e3000"
SOURCE = {CAN: 1200, CAN8: 1200, SQUARE: 1200}
CONDITIONS = [(CAN, "success"), (SQUARE, "success"), (CAN, "precise"), (CAN, "fast"), (SQUARE, "fast")]
MAIN = CONDITIONS[:2]                    # baselines, ablations and the online stage
ONLINE = {CAN: 40_000, SQUARE: 60_000}
AGENT = dict(actor="prior", critic="aliased", hidden=128, layers=2, lr=3e-4, gamma=0.99, batch=256, updates_per_decision=2.0, kl_target=1.0,
             alpha_init=0.2, alpha_lr=3e-3, n_cached=8, n_step=100)
PHASE = dict(phase_alpha=True)           # the KL limit holds in every phase instead of on average over all steered decisions
DSRL = dict(actor="squash", bound=1.5, target_entropy=18.0)
REPLICATES = (1, 2, 3, 4, 5)


def source(ckpt, r):
    return f"source_r{10 + r}_{SOURCE[ckpt]}"


def ranking(ckpt, objective, r, episodes=None) -> list:
    """Phases of this replicate from the highest to the lowest steering score, computed from all or the first ``episodes`` source episodes."""
    d = json.loads((runs_root() / "scores" / f"{ckpt}_{objective}_{source(ckpt, r)}.json").read_text())
    s = d["steering"]["score"] if episodes is None else d["first_episodes"][str(episodes)]["steering"]
    return [PHASES[i] for i in np.argsort(s)[::-1]]


def gate(phases) -> str:
    return "full" if len(phases) == len(PHASES) else "gate_" + "+".join(p for p in PHASES if p in phases)


def job(ckpt, objective, r, method, interface, group="main", agent=None, **kw):
    src = source(ckpt, r)
    cfg = dict(ckpt=ckpt, objective=objective, interface=f"itf/{ckpt}/{src}/{interface}.npz", seed=r, source=f"base/{ckpt}_{src}.pkl",
               source_episodes=SOURCE[ckpt], critic_updates=5000, actor_updates=5000, eval_episodes=200, split="main",
               agent={**AGENT, **(agent or {})})
    return dict(out=f"{group}/{ckpt}/{objective}/{method}/r{r}", config={**cfg, **kw})


def single():
    J = [job(c, "success", r, "frozen", "full", source="") for r in REPLICATES for c in (CAN, SQUARE)]
    for r in REPLICATES:
        for c, o in CONDITIONS:
            J += [job(c, o, r, "everywhere", "full"), job(c, o, r, "everywhere_phase", "full", agent=PHASE)] + [job(c, o, r, p, f"gate_{p}") for p in PHASES]
    return J


def baselines():
    return [j for r in REPLICATES for c, o in MAIN for j in (
        job(c, o, r, "dsrl_style", "full", agent=DSRL), job(c, o, r, "pss_style", "global_k8"), job(c, o, r, "random_k8", "random_k8"))]


def ablations():
    J = []
    for r in REPLICATES:
        for c, o in MAIN:
            top = ranking(c, o, r)
            J += [job(c, o, r, "top2", gate(top[:2]), agent=PHASE), job(c, o, r, "top3", gate(top[:3]), agent=PHASE),
                  job(c, o, r, "phase_k8", "phase_k8"), job(c, o, r, "shuffled_k8", "shuffled_k8"), job(c, o, r, "randphase_k8", "randphase_k8")]
    return J


def data():
    """The same methods with fewer source episodes. The phase is selected from the same few episodes."""
    return [job(c, o, r, f"{m}_n{n}", i, source_episodes=n) for r in REPLICATES for c, o in MAIN for n in (100, 300)
            for m, i in (("selected", gate(ranking(c, o, r, n)[:1])), ("everywhere", "full"))]


def online():
    J = []
    for r in REPLICATES:
        for c, o in MAIN:
            kw = dict(group="online", budget=ONLINE[c], eval_offline=False)
            J += [job(c, o, r, "selected", gate(ranking(c, o, r)[:1]), **kw), job(c, o, r, "everywhere", "full", **kw),
                  job(c, o, r, "dsrl_style", "full", agent=DSRL, **kw),
                  job(c, o, r, "residual", "residual", critic_updates=10_000, actor_updates=0, **kw)]     # its actor learns only from its own online data
    return J


def second_policy():
    """A better pretrained Can policy with the precise objective."""
    return [job(CAN8, "success", r, "frozen", "full", source="") for r in REPLICATES] + \
           [job(CAN8, "precise", r, m, i) for r in REPLICATES for m, i in [("everywhere", "full")] + [(p, f"gate_{p}") for p in PHASES]]


def budget():
    """Not in the registered protocol: does the amount of training explain the differences? The registered runs give every method 5000 critic
    updates and 5000 updates of critic and actor, although an actor for all phases sees each phase in only a part of every batch. Here the same
    methods get four times as many, or a quarter, and the selected phase and all phases also sixteen times as many. Four single-phase actors with a quarter of the updates give the same total as one registered
    run. scripts/eval_mixed.py evaluates them, alone (selected phase) and together. The runs with fewer source episodes are repeated with four times
    the updates, too."""
    J = []
    for r in REPLICATES:
        for c, o in CONDITIONS:
            x4 = dict(critic_updates=20_000, actor_updates=20_000)
            J += [job(c, o, r, f"{p}_x4", f"gate_{p}", **x4) for p in (PHASES if (c, o) in MAIN else ranking(c, o, r)[:1])]
            J += [job(c, o, r, "everywhere_x4", "full", **x4)]
        top = ranking(CAN8, "precise", r)[0]
        J += [job(CAN8, "precise", r, f"{top}_x4", f"gate_{top}", **x4), job(CAN8, "precise", r, "everywhere_x4", "full", **x4)]
        for c, o in MAIN:
            top, x16 = ranking(c, o, r), dict(critic_updates=80_000, actor_updates=80_000)
            J += [job(c, o, r, f"top{n}_x4", gate(top[:n]), agent=PHASE, **x4) for n in (2, 3)] + [job(c, o, r, "everywhere_phase_x4", "full", agent=PHASE, **x4)]
            J += [job(c, o, r, f"{top[0]}_x16", f"gate_{top[0]}", **x16), job(c, o, r, "everywhere_x16", "full", **x16)]
            J += [job(c, o, r, f"{m}_x4", i, **x4) for m, i in (("pss_style", "global_k8"), ("random_k8", "random_k8"))]
            J += [job(c, o, r, "dsrl_style_x4", "full", agent=DSRL, **x4), job(c, o, r, "everywhere_quarter", "full", critic_updates=1250, actor_updates=1250)]
            J += [job(c, o, r, f"{p}_quarter", f"gate_{p}", group="parts", critic_updates=1250, actor_updates=1250, eval_episodes=0) for p in PHASES]
            J += [job(c, o, r, f"{m}_n{n}_x4", i, source_episodes=n, **x4) for n in (100, 300)
                  for m, i in (("selected", gate(ranking(c, o, r, n)[:1])), ("everywhere", "full"))]
            J += [job(c, o, r, f"best_n{n}{x}", gate(top[:1]), source_episodes=n, **kw) for n in (100, 300) if ranking(c, o, r, n)[0] != top[0]
                  for x, kw in (("", {}), ("_x4", x4))]                    # the phase that all episodes select, where the few select another one
    return J


def followup():
    """Finished runs that are evaluated again with position errors and traced: not steered, all phases, selected phase."""
    return [f"main/{c}/{o}/{m}/r{r}" for c, o in MAIN for r in REPLICATES for m in ("frozen", "everywhere", ranking(c, o, r)[0])]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["single", "baselines", "ablations", "data", "online", "second_policy", "budget", "followup"])
    ap.add_argument("--replicates", type=int, nargs="+", default=REPLICATES)
    a = ap.parse_args()
    REPLICATES = tuple(a.replicates)
    if a.stage == "followup":
        sys.exit(print(*followup()))
    json.dump(sorted(globals()[a.stage](), key=lambda j: j["config"]["ckpt"] != SQUARE), sys.stdout, indent=0)     # the longest runs first
