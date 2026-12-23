# Continuation

Read `REFRAME_REDESIGN.md` and `GOAL.md` first. This file is the state of the work and the next action.

## Start again on a new machine

    bash environment/setup.sh <workspace>      # packages, checkpoints, <workspace>/env.sh
    . <workspace>/env.sh
    python -m pytest -q tests/steer tests/envs/test_fast_env.py
    bash scripts/run_main.sh                   # the registered experiments. Skips finished steps and runs

`run_main.sh` needs about 22 hours on four cores. Rollouts and runs live under `$REFRAME_RUNS`, outside the repository.

Finished runs are also saved in the project's shared folder as `redesign/redesign_runs.tar.gz` (without rollouts). Unpack it into
`$REFRAME_RUNS` before starting `run_main.sh`, and only the missing runs are made. Missing rollouts are recorded again from the same seeds.

## State (2026-12-23, 02:00 UTC)

- The protocol is registered (`RESEARCH_PLAN.md`, exploratory additions listed at its end), pilots and tuning are complete.
- Finished: single-phase stage (160 runs) and baselines (30 runs), packed in `results/`. Registered stages ablations, data, online and
  second_policy still have to run. They run from a clean checkout of commit ec94b9a.
- The update budget of the registered runs was too small for steering all phases (R-016). `make_jobs.py budget` runs the comparison with a quarter,
  four and sixteen times the updates. It runs first, then the registered stages continue.
- Written: all sections of the paper except online stage, ablations, data, robustness (marked with `\todo`).

## Next action

1. When the stages are complete: `bash scripts/run_main.sh` from the current checkout for the remaining exploratory steps (it skips finished runs), then
   `bash scripts/pack_results.sh` and `make -C paper`. Commit `results/`.
2. Fill the `\todo` places, extend `claim_manifest.json`, run `scripts/check_claims.py`.
3. Review rounds (section 21 of the specification).
