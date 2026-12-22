# Where the work stands

Updated 2026-12-22. Read this first after an interruption, then act on "Next action". Keep it short and current.

## State

- Stage A: base success reproduced on this container (`results/base_success`). Open: audit of evaluation and cost.
- B1 done. The phase idea passed its gate only on paper; the cause is the gripper channel (D-049).
- C1 done, all predictions held: raw response ranking (the PSS rule) mostly picks gripper directions.
- New question: gripper or arm directions, at equal small k (`RESEARCH_PLAN.md`, section 2).
- **Running: B2**, learner selection with full steering on Can e5000. Eight runs, four at a time.

## Next action

1. B2: `python scripts/run_matrix.py --config configs/redesign/b2_can_learner.json --status` shows progress; the same command
   without `--status` starts or resumes it. When done: `python scripts/summarise_matrix.py --config ...`, commit
   `results/b2_can_learner`, apply the selection rule in `EXPERIMENTS.md`, decide gate G2.
2. Build the interfaces: `configs/redesign/interfaces_can_v1.json` is built, `interfaces_square_v1.json` is not.
3. B3: raw, balanced, arm, gripper, random and full steering on Can at k = 4, development seeds. Register first.
4. Finish the literature check: does any paper already report that the gripper dominates noise-response rankings?
5. Then freeze plan 1.0 and start the confirmatory seeds.

## Restarting in a new container

    bash scripts/setup_cloud.sh
    source ../reframe_work/venv/bin/activate
    export MUJOCO_GL=osmesa OMP_NUM_THREADS=1
    python scripts/fetch_checkpoints.py

Rollouts and interfaces live under `artifacts/` and are lost with the container. Recreate them with
`scripts/run_phase_response.py collect` (B1 configs) and `scripts/build_interfaces.py`; the hashes in
`results/<name>/interfaces.json` must match. Unfinished training runs restart from zero.
