# Continuation

Read `REFRAME_REDESIGN.md` and `GOAL.md` first. This file is the state of the work and the next action.

## Start again on a new machine

    bash environment/setup.sh <workspace>      # packages, checkpoints, <workspace>/env.sh
    . <workspace>/env.sh
    python -m pytest -q tests/steer tests/envs/test_fast_env.py
    bash scripts/run_main.sh                   # the registered experiments. Skips finished steps and runs

`run_main.sh` needs about 24 hours on four cores. Rollouts and runs live under `$REFRAME_RUNS`, outside the repository.

Finished runs are also saved in the project's shared folder as `redesign/redesign_runs.tar.gz` (without rollouts). Unpack it into
`$REFRAME_RUNS` before starting `run_main.sh`, and only the missing runs are made. Missing rollouts are recorded again from the same seeds.

## State (2026-12-23, 07:30 UTC)

- The protocol is registered (`RESEARCH_PLAN.md`, exploratory additions listed at its end), pilots and tuning are complete.
- Finished and packed in `results/`: single-phase stage (160 runs), baselines (30), ablations (50), fewer source episodes (40), online stage (40), and
  most of the budget study with four times the updates.
- Running: second Can policy (35 runs, registered). After it: the rest of `make_jobs.py budget` (sixteen times the updates, two to four phases, eight-direction
  interfaces, few source episodes with more updates), then the evaluations at the end of `scripts/run_main.sh`.
- The update budget of the registered runs was too small for steering all phases (R-016).
- Runs with 160,000 updates need the learner from commit b4c0560 or later (numerical failure, see `EXPERIMENTS.md`).
- Written: all sections of the paper except the places marked with `\todo`.

## Next action

1. When the runs are complete: `bash scripts/run_main.sh` skips finished runs and does what is missing. Then `python scripts/measure_cost.py` on an idle machine,
   `bash scripts/pack_results.sh` and `make -C paper`. Commit `results/`.
2. Fill the `\todo` places, extend `claim_manifest.json`, run `scripts/check_claims.py`.
3. Review rounds (`docs/REVIEW.md`, section 21 of the specification).
