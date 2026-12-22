# Where the work stands

Updated 2026-12-22. Read this first after an interruption, then act on "Next action". Keep it short and current.

## State

- Stage A: base success reproduced on this container (`results/base_success`); learner, evaluation and cost audited (`PROGRESS.md`).
- B1 done. The phase idea passed its gate only on paper; the cause is the gripper channel (D-049).
- C1 done, all predictions held: raw response ranking (the PSS rule) mostly picks gripper directions.
- New question: gripper or arm directions, at equal small k (`RESEARCH_PLAN.md`, section 2).
- B2 done, gate failed: full steering by soft actor-critic ended below the frozen policy in all four settings.
- B2b done, gate passed: PPO with KL 0.01 and 1,024 decisions per update took full steering from 0.46 to 0.65 on Can (D-051).
- C2 done: at the same size of shift, balanced directions move the hand 1.7 to 4.2 times as far; on Can they flip the gripper nearly as often as raw ones.
- B3 done: at k = 4 on Can, balanced beat raw by 0.031 AUC on average over three seeds (not in every seed), random did not learn.
- Confirmatory protocol written as plan 0.9 (`RESEARCH_PLAN.md`, section 9; D-052).
- B4 done: full steering does not improve Square (0.54 to 0.43 in 200,000 steps), so Square has no training comparison (D-053).
- B5 done: full steering improves precise placement with Can e8000 (0.40 to 0.68). It is setting D2.
- **Running: B6** (residual sizes and constant noise). Size 0.2, seed 100, stopped because another run was writing a shared file; its checkpoint is intact.
- Registered, not started: **B6b** (residual size again, evaluated without exploration noise) and **B7** (deadline objective, possible setting D3).

## Next action

1. Finish B6 with the code it started with: `python scripts/run_matrix.py --workers 4 --config configs/redesign/b6_can_residual.json` (run it again until all
   eight runs are done; never start it twice at once).
2. Only then bring in the two waiting commits (deadline objective, noise-free residual evaluation, one-step file writes, more detail in summaries). They are on a
   detached worktree of this container and must not touch `reframe/` while B6 can still resume. If the container is gone, write them again
   from the B6b and B7 notes in `EXPERIMENTS.md`.
3. Run B7 and B6b together, summarise with `scripts/summarise_matrix.py`, commit, apply their rules.
4. Fill the open choices into section 9, raise the plan to version 1.0, write the configs `d1`, `d2`, `d3` and `confirmatory.json`, commit, start seeds 200 to 209.
5. Then stage E: `e1` (k = 2 and 8), `e2` and `e3` with `scripts/replay_controllers.py` (written, not run yet).
6. The manuscript draft is in `paper/`; build it with `make -C paper`. Red "Pending" marks show what is missing. Figures of the main results:
   `scripts/figures/learning.py` and `scripts/figures/performance.py`, both tested on B3.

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
