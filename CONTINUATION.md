# Continuation

Read `REFRAME_REDESIGN.md` and `GOAL.md` first. This file is the state of the work and the next action.

## Start again on a new machine

    bash environment/setup.sh <workspace>      # packages, checkpoints, <workspace>/env.sh
    . <workspace>/env.sh
    python -m pytest -q tests/steer tests/envs/test_fast_env.py
    bash scripts/run_main.sh                   # the registered experiments. Skips finished steps and runs

`run_main.sh` needs about 13 hours on four cores. Rollouts and runs live under `$REFRAME_RUNS`, outside the repository.

Finished runs are also saved in the project's shared folder as `redesign/redesign_runs.tar.gz` (without rollouts). Unpack it into
`$REFRAME_RUNS` before starting `run_main.sh`, and only the missing runs are made. Missing rollouts are recorded again from the same seeds.

## State (2026-12-22, 18:30 UTC)

- The protocol is registered (`RESEARCH_PLAN.md`, exploratory additions listed at its end), pilots and tuning are complete.
- The registered experiments run from a clean checkout of commit ec94b9a: single-phase stage, replicate 2 of 5. The exploratory
  steps at the end of `run_main.sh` were added later and need the current checkout.
- Written: all sections that do not depend on results. `results.tex`, `analysis.tex`, `conclusion.tex` and `abstract.tex` are skeletons.

## Next action

1. When the stages are complete: `python scripts/collect_results.py main --name main`, `... online --name online`, then `pack_scores.py`,
   `pack_extra.py`, `analyze_grasps.py --methods frozen everywhere reach grasp`, `measure_cost.py`, `analyze.py`, `make_tables.py`,
   `make_figures.py`. Commit `results/`.
2. Write results, analysis, conclusion and abstract. Fill `claim_manifest.json`, run `scripts/check_claims.py`.
3. Review rounds (section 21 of the specification).
