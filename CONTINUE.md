# Where the work stands

Updated 2026-12-23, 13:05 UTC. Read this first after an interruption, then act on "Next action". Keep it short and current.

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
- B6 done: residual actions did not improve the policy at any size (scored with their exploration noise, which B6b corrects). A constant noise vector found by search
  reached 0.69 on Can e5000, level with full steering. It is a strong baseline.
- B7 done: the deadline objective improves (0.34 to 0.51); it is setting D3. B8 done: without random noise the policy and every controller fail.
- B6b done: residual actions gain nothing at any size, also when scored without exploration noise; size 0.05 is used.
- C3 done: all policies need some noise; on Can any four directions do, random ones included. Without the noise in the balanced directions the frozen Can policies do better, Square does not.
  Its "lifted" column is invalid for Square. C3b repeated the two cases that matter: without noise Square still lifts the nut in 52.5% of episodes (82.5% with noise), so that prediction failed.
- **C4b done, large effect** (development seeds): balanced controllers acting without the noise in their own directions reach 0.85 instead of 0.64; raw ones fall from 0.58 to 0.11. E5 repeats this on the
  final controllers of D1 to D3 (predictions registered). It is a secondary result; the primary comparison does not change.
- C4 done: on Can the frozen policy gains 20 and 14.5 points without the noise in the balanced directions, 12 and 10 without random ones; on all three policies removing the raw part is worse than removing random ones.
  C5 (scale all of the noise): halving it brings Can e5000 from 47 to 67.5 without training; Can e8000 gains 5.5 at 0.75. Square is running. E6 follows after D1 to D3.
- **Plan 1.0 is frozen** (commit 3f7ba8d). D1 is finished (45 runs). **Running: D2, D3** (90 runs, seeds 200 to 209).

## Next action

1. One driver runs D1 to D3; it stops after two hours at most, then run it again (never two at once):
   `python scripts/run_matrix.py --workers 3 --config configs/redesign/d1_can_success.json configs/redesign/d2_can_precise.json configs/redesign/d3_can_fast.json`
   `--status` shows progress. Beside it, one process: `python scripts/noise_parts.py --workers 1 --config configs/redesign/c5_noise_scale.json`,
   then `python scripts/noise_changes.py --results c5_noise_scale --reference scale_100`.
   Use `--workers 4` for the driver once it is finished.
   Commit finished runs in `results/d*/` at every stop. Do not change the design, the seeds or the analysis, whatever the numbers look like.
2. **Do not edit `reframe/`** until D1 to D3 and E1 are finished: a resume is refused if the imported code has changed.
3. When D1 to D3 are complete, in this order:
   - `python scripts/confirmatory.py --spec configs/redesign/confirmatory.json` (the registered analysis), then `python scripts/secondary.py --spec configs/redesign/confirmatory.json`.
   - E1: `run_matrix.py` with `e1_number_of_directions.json`, then `python scripts/number_of_directions.py`.
   - E2: `replay_controllers.py` with `e2_object_error.json`, then `replay_table.py` with the same config.
   - E3: `replay_controllers.py` with `e3_d1_paths.json`, `e3_d2_paths.json`, `e3_d3_paths.json` one after the other, then `python scripts/failure_analysis.py --config configs/redesign/e3_failures.json`.
   - E4: `replay_controllers.py` with `e4_d1_noise_free.json`, `e4_d2_noise_free.json`, `e4_d3_noise_free.json`, then `replay_table.py` for each.
   - E5: `replay_controllers.py` with the three `e5_d*_own_noise_removed.json` and the three `e5_d*_frozen_noise_removed.json`, then `python scripts/own_noise.py --config configs/redesign/e5_acting_without_own_noise.json`.
   - E6: `replay_controllers.py` with `e6_d1_noise_scaled.json`, `e6_d2_noise_scaled.json`, `e6_d3_noise_scaled.json`, then `replay_table.py` for each.
   - `python scripts/cost.py --runs d1_can_success d2_can_precise d3_can_fast`, with nothing else running.
   Write every outcome into `EXPERIMENTS.md` against its registered prediction before touching the manuscript.
4. Figures, tested on development data (the E1 panel of `mechanism.py` only with placeholder values): `scripts/figures/learning.py`, `performance.py`, `placement.py`, `behaviour.py` (after E3), `mechanism.py` (after C3 and E1). Tables: `scripts/make_tables.py` (the main table and the E5 table; run it after E5).
5. The manuscript is in `paper/`; build it with `make -C paper`. Red "Pending" marks show what is missing. The noise section is written from C3, C3b and C4 and waits for C5. Still to be written: the main result, E5, ablations, robustness, failures, limitations of the training study, conclusion, the outcome in the abstract. New numbers go through `scripts/make_numbers.py`.
6. Then the review passes and the completion criteria of `REFRAME_REDESIGN.md` (sections 20 and 21), and a last literature check.

## Safety net

A scheduled task, "REFRAME run check-in", wakes the working session every three hours to see whether the runs are alive. Delete it when the project is finished.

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
