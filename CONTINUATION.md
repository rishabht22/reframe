# Continuation

Read `REFRAME_REDESIGN.md` and `GOAL.md` first. This file is the state of the work and the next action.

## Start again on a new machine

    bash environment/setup.sh <workspace>      # packages, checkpoints, <workspace>/env.sh
    . <workspace>/env.sh
    python -m pytest -q tests/steer tests/envs/test_fast_env.py
    python scripts/collect_base.py --ckpt can_dppo_e5000 --split source --episodes 400
    python scripts/collect_base.py --ckpt square_dsrl_td100_e3000 --split source --episodes 400
    python scripts/make_interfaces.py --ckpt can_dppo_e5000
    python scripts/make_interfaces.py --ckpt square_dsrl_td100_e3000
    python scripts/run_jobs.py JOBS.json       # skips finished runs, continues interrupted ones

## State

Stage A (learner pilot on Can with full steering). See `EXPERIMENTS.md`.

## Next action

1. Fix the learner setting from pilot 3.
2. Stage B: single-phase steering against full steering on Can and Square, then other objectives and directions.
3. Write the registered protocol in `RESEARCH_PLAN.md`, commit, run it.
