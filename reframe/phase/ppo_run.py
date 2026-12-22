"""Run the first phase's PPO learner inside the redesign's experiment matrix.

The controller adds a learned shift to the k chosen noise coordinates, ``w = eps + U mu(s)``.  With mu = 0 this is exactly the
frozen policy, which is where every run starts.  ``AdaptRun`` does the training; this file only selects the basis, resumes
interrupted runs and writes the same compact summary as ``SteeringRun``.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from reframe.experiments.adapt import AdaptConfig, AdaptRun, _read_jsonl
from reframe.experiments.stats import normalized_auc

from .interface import SteeringInterface
from .labels import PHASES, phase_labels

OBJECT = slice(9, 12)                                      # object position within the 23 observation entries
LOG_KEYS = ("steps", "train_ep_success", "kl_update", "prior_kl_new", "n_actor_steps", "kl_epoch_cap_hit", "explained_var", "clip_fraction")


def _save(out_file, U) -> str:
    """Write in one step: several runs share this file and may start at the same moment."""
    out = Path(out_file)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f"{out.stem}.{os.getpid()}.tmp.npy")
    np.save(tmp, U)
    os.replace(tmp, out)
    return str(out)


def fixed_basis(interface_file, out_file) -> str:
    """Save the single [D, k] matrix of an interface that uses the same directions in every phase."""
    U = SteeringInterface.load(interface_file).U
    if np.abs(U - U[:1]).max() > 0:
        raise ValueError(f"{interface_file} changes with the phase; this learner uses one fixed basis")
    return _save(out_file, U[0])


def residual_basis_file(out_file, d: int = 28) -> str:
    from .residual import residual_basis
    return _save(out_file, residual_basis(d))


def summarise_run(run_dir, cfg: AdaptConfig, k: int, rule=None) -> dict:
    run_dir = Path(run_dir)
    episodes, evals = _read_jsonl(run_dir / "eval_episodes.jsonl"), []
    for e in _read_jsonl(run_dir / "eval_summary.jsonl"):
        rows = [r for r in episodes if r["update"] == e["update"]]
        row = dict(steps=e["train_steps"], n=e["n"], success=e["rate"], wilson95=e["wilson95"], mean_length=e["mean_length"],
                   outcomes="".join("1" if r["success"] else "0" for r in rows))
        if cfg.reward_id != "success_original":                 # sparse objective: return 1 exactly when it is met
            met = [r["ret"] > 0.5 for r in rows]
            row |= dict(objective=sum(met) / len(met), objective_outcomes="".join("1" if m else "0" for m in met))
        if rule is not None:
            last = [PHASES[int(phase_labels(r["final_obs"], rule)[0])] for r in rows]
            row["failures"] = {p: sum(not r["success"] and q == p for r, q in zip(rows, last)) for p in PHASES}
            if not evals or e["train_steps"] >= cfg.budget_steps:   # before and after training: enough to redraw where and when episodes ended
                row |= dict(lengths=[r["length"] for r in rows], object_end=[np.round(r["final_obs"][OBJECT], 4).tolist() for r in rows])
        evals.append(row)
    man = json.loads((run_dir / "manifest.json").read_text())
    extra = {}
    if "objective" in evals[0]:
        extra = dict(objective_auc=normalized_auc([e["steps"] for e in evals], [e["objective"] for e in evals], cfg.budget_steps, 0.0, 1.0),
                     final_objective=evals[-1]["objective"], start_objective=evals[0]["objective"])
    return dict(k=k, steps=man["training_low_level_steps"], episodes=man["episodes_done"], wall_seconds=man["wall_s_training_loop"],
                success_auc=normalized_auc([e["steps"] for e in evals], [e["success"] for e in evals], cfg.budget_steps, 0.0, 1.0),
                final_success=evals[-1]["success"], start_success=evals[0]["success"], **extra, evals=evals,
                updates=[{q: r[q] for q in LOG_KEYS} for r in _read_jsonl(run_dir / "train_log.jsonl")])


def run_ppo(train: dict, run_dir, rule=None, max_updates=None, **objects):
    """Start or resume one run.  Returns (summary, start manifest), or None if ``max_updates`` stopped it early."""
    cfg, run_dir = AdaptConfig.from_dict(train), Path(run_dir)
    if not (run_dir / "done.json").exists():
        resume = (run_dir / "ckpt.pt").exists()
        if run_dir.exists() and not resume:                    # stopped before the first checkpoint: keep it, start afresh
            n = sum(1 for _ in run_dir.parent.glob(run_dir.name + ".aborted*"))
            run_dir.rename(run_dir.with_name(f"{run_dir.name}.aborted{n}"))
        run = AdaptRun(cfg, run_dir, resume=resume, log=lambda m: print(m, flush=True), **objects)
        if not run.run(max_updates=max_updates)["finished"]:
            return None
    start = json.loads((run_dir / "run_start.json").read_text())
    start["hardware"].pop("host", None)
    return summarise_run(run_dir, cfg, start["steering"]["k"], rule), start
