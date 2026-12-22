# Where the work stands

Updated 2026-12-22. Read this first after an interruption, then act on "Next action". Keep it short and current.

## State

- Stage A: base success reproduced on this container (`results/base_success`). Open: audit of evaluation and cost.
- B1 done. The phase idea passed its gate only on paper; the cause is the gripper channel (D-049).
- C1 done, all predictions held: raw response ranking (the PSS rule) mostly picks gripper directions.
- New question: gripper or arm directions, at equal small k (`RESEARCH_PLAN.md`, section 2).
- B2 done, gate failed: full steering by soft actor-critic ended below the frozen policy in all four settings.
- B2b done, gate passed: PPO with KL 0.01 and 1,024 decisions per update took full steering from 0.46 to 0.65 on Can (D-051).
- C2 done: at the same size of shift, balanced directions move the hand 1.7 to 4.2 times as far; on Can they flip the gripper nearly as often as raw ones.
- **Running: B3**, raw, balanced, gripper, random (k = 4) and full steering on Can with that setting, seeds 100 to 102.

## Next action

1. B3: `python scripts/run_matrix.py --config configs/redesign/b3_can_interfaces.json --status` shows progress; the same command with
   `--workers 4` instead of `--status` starts or resumes it. About 42 minutes per run, four at a time. It was stopped once by the
   two-hour limit and resumed from its checkpoints.
2. When done: `scripts/summarise_matrix.py --reference raw_k4`, check that `full` with seeds 100 and 101 repeats B2b exactly (seed 100 does),
   commit `results/b3_can_interfaces`, and apply the four registered consequences in `EXPERIMENTS.md`.
3. Merge the prepared commits below, run the simulator test, then `scripts/figures/directions.py simulate` (one simulator).
4. Run B4, B5 and B6, registered in `EXPERIMENTS.md` with configs in `configs/redesign/`.
5. Freeze plan 1.0, then start the confirmatory seeds 200 to 209. Afterwards `scripts/replay_controllers.py` (written, not run yet) gives
   robustness to a wrong object position, and hand paths.
6. The manuscript draft is in `paper/`; build it with `make -C paper`. Red "Pending" marks show what is missing.

**Prepared but not merged:** two commits in the worktree `../reframe_work/dev` (new objective "place the can near the centre", residual-action
baseline, constant-noise baseline). They change files under `reframe/`, so cherry-pick them only when no training run is active, then
run `tests/phase/test_objectives.py` (it needs the simulator). They exist only in this container; if it is gone, write them again.

## Care while training runs

Creating a camera context changes the physics in the last digit, so never render inside a run that is measured. Replay first, save the
states, render afterwards (`scripts/figures/episode.py`). The training driver stops after two hours; start it again to resume.

Four training runs use all cores and about 2.5 GB. Run other heavy work with `nice` and a memory cap, for example
`(ulimit -v 9000000; nice -n 15 python -m pytest -q tests/transforms)`. No extra simulator processes.

## Restarting in a new container

    bash scripts/setup_cloud.sh
    source ../reframe_work/venv/bin/activate
    export MUJOCO_GL=osmesa OMP_NUM_THREADS=1
    python scripts/fetch_checkpoints.py

Rollouts and interfaces live under `artifacts/` and are lost with the container. Recreate them with
`scripts/run_phase_response.py collect` (B1 configs) and `scripts/build_interfaces.py`; the hashes in
`results/<name>/interfaces.json` must match. Unfinished training runs restart from zero.
