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
- B3 done: at k = 4 on Can, balanced beat raw by 0.031 AUC on average over three seeds (not in every seed), random did not learn.
- Confirmatory protocol written as plan 0.9 (`RESEARCH_PLAN.md`, section 9; D-052).
- **Running: B4** (Square, all 28 directions, 200,000 steps), **B5** (Can e8000, precise placement), **B6** (residual sizes and constant noise).

## Next action

1. B4 to B6 share one driver:
   `python scripts/run_matrix.py --workers 4 --config configs/redesign/b4_square_full.json configs/redesign/b5_can_precise_full.json configs/redesign/b6_can_residual.json`
   starts or resumes them, `--status` shows progress. It stops after two hours at most; run it again.
2. Summarise each with `scripts/summarise_matrix.py`, commit, and apply the registered rules in `EXPERIMENTS.md`.
3. Fill the three open choices into section 9, raise the plan to version 1.0, write the configs `d1`, `d2`, `d3`, commit, then start seeds 200 to 209.
4. Then stage E: `e1` (k = 2 and 8), `e2` and `e3` with `scripts/replay_controllers.py` (written, not run yet).
5. The manuscript draft is in `paper/`; build it with `make -C paper`. Red "Pending" marks show what is missing. The figure
   `paper/figures/directions.pdf` is ready but not yet in the text.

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
