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

## State (2026-12-23, 14:50 UTC)

- All registered runs (350), all exploratory runs (278) and all evaluations are complete. `results/` holds the final packed records.
- The paper is complete (`paper/main.pdf`, 13 pages, main part nine). `docs/COMPLETION.md` lists the evidence for every completion criterion, `docs/REVIEW.md` the review.
- Main findings: one phase carries most of the gain in benchmark success and the steering score finds it before adaptation. Selecting a phase saves training, with 40,000 (Can) or 160,000
  (Square) updates steering all phases is better (R-016, R-018). On Can, half the noise in the grasp gives most of the gain without learning (R-017).

## Next action

Nothing is running and nothing is required. Possible next steps, all of them new decisions:

1. Cut the main part to eight pages if the venue asks for it, and fill in the authors.
2. An outside reader for the paper.
3. Extensions named in the conclusion: image policies, learned phases, a real robot.
