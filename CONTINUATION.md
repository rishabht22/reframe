# Continuation

Read `REFRAME_REDESIGN.md` and `GOAL.md` first. This file is the state of the work and the next action.

## Start again on a new machine

    bash environment/setup.sh <workspace>      # packages, checkpoints, <workspace>/env.sh
    . <workspace>/env.sh
    python -m pytest -q tests/steer tests/envs/test_fast_env.py
    bash scripts/run_main.sh                   # the registered experiments. Skips finished steps and runs

`run_main.sh` needs about 13 hours on four cores. Rollouts and runs live under `$REFRAME_RUNS`, outside the repository.

## State (2026-12-22, 15:46 UTC)

- The protocol is registered (`RESEARCH_PLAN.md`), pilots and tuning are complete (`EXPERIMENTS.md`, decisions R-001 to R-015).
- `scripts/run_main.sh` is running from a clean checkout of commit ec94b9a.
- Written: introduction (without results), related work, background, method, setup, appendix. Analysis and figure scripts are tested on
  synthetic data.

## Next action

1. When a stage is complete: `python scripts/collect_results.py main --name main`, `... online --name online`, `python scripts/pack_scores.py`,
   `python scripts/analyze.py`, `python scripts/make_figures.py`. Commit `results/`.
2. Robustness: `scripts/eval_robust.py` on frozen, selected and everywhere (Can and Square success).
3. Write results, analysis, limitations, conclusion and abstract. Fill `claim_manifest.json`, run `scripts/check_claims.py`.
4. Review rounds (section 21 of the specification).
