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
- B6 done: residual actions did not improve the policy at any size (scored with their exploration noise, which B6b corrects). A constant noise vector found by search
  reached 0.69 on Can e5000, level with full steering. It is a strong baseline.
- B7 done: the deadline objective improves (0.34 to 0.51); it is setting D3. B8 done: without random noise the policy and every controller fail.
- B6b done: residual actions gain nothing at any size, also when scored without exploration noise; size 0.05 is used.
- **Plan 1.0 is frozen** (commit 3f7ba8d). **Running: D1, D2, D3** (135 runs, seeds 200 to 209) and **C3** (which part of the noise the frozen policy needs).

## Next action

1. One driver runs D1 to D3; it stops after two hours at most, then run it again (never two at once):
   `python scripts/run_matrix.py --workers 3 --config configs/redesign/d1_can_success.json configs/redesign/d2_can_precise.json configs/redesign/d3_can_fast.json`
   `--status` shows progress. Use `--workers 4` once C3 is finished: `python scripts/noise_parts.py --workers 1 --config configs/redesign/c3_noise_parts.json`.
   Commit finished runs in `results/d*/` at every stop. Do not change the design, the seeds or the analysis, whatever the numbers look like.
2. **Do not edit `reframe/`** until D1 to D3 and E1 are finished: a resume is refused if the imported code has changed.
3. When all are done: `python scripts/confirmatory.py --spec configs/redesign/confirmatory.json`, then E1 (`run_matrix.py`), E2 (`replay_controllers.py`) and E4 (replays of D1 to D3
   with `"noise_scale": 0`; configs still to be written).
4. The manuscript draft is in `paper/`; build it with `make -C paper`. Red "Pending" marks show what is missing. Figures of the main results:
   `scripts/figures/learning.py` and `scripts/figures/performance.py`, both tested on B3. A figure of the adapted behaviour is still to be written.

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
