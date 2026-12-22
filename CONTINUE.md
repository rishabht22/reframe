# Where the work stands

Updated 2026-12-22. Read this first after an interruption, then act on "Next action". Keep it short and current.

## State

- Stage A: base success reproduced on this container (`results/base_success`). Open: audit of evaluation and cost.
- B1 done. The phase idea passed its gate only on paper; the cause is the gripper channel (D-049).
- C1 done, all predictions held: raw response ranking (the PSS rule) mostly picks gripper directions.
- New question: gripper or arm directions, at equal small k (`RESEARCH_PLAN.md`, section 2).
- **B2, learner selection: failing so far.** With seed 100, full steering by soft actor-critic made the policy worse in all four settings.
  Seed 101 is running. What happens next is fixed in D-050.

## Next action

1. B2: `python scripts/run_matrix.py --config configs/redesign/b2_can_learner.json --status` shows progress; the same command
   without `--status` starts or resumes it. When done: `python scripts/summarise_matrix.py --config ...`, commit
   `results/b2_can_learner`, apply D-050.
2. If B2 fails: `python scripts/run_matrix.py --config configs/redesign/b2b_can_ppo.json --workers 4`, then gate G2. The PPO adapter was
   checked on the real simulator: a stopped and resumed run gives the same result as an uninterrupted one. About 40 minutes per run.
3. B3, to be registered first: raw, balanced, arm, gripper, random and full steering on Can at k = 4, development seeds. Take into account
   that near the bin the gripper command flips between decisions even where its local response is tiny
   (`results/c1_can/episode.json`), so the balanced ranking may leave out noise that matters.
4. Literature gate passed with a narrowed claim (`docs/literature/REDESIGN_REVIEW.md`). The manuscript draft is in `paper/`; build it with
   `make -C paper`. Red "Pending" marks show what is missing.
5. Figures done: `episode.pdf` (in the paper), `method.tex` (add it to the paper once the learner is settled; it shows the PPO form).
6. Then freeze plan 1.0 and start the confirmatory seeds.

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
