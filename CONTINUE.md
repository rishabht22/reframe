# Where the work stands

Updated 2026-12-25, 20:31 UTC. Read this first after an interruption, then act on "Next action". Keep it short and current.

## Phase three (since 2026-12-25, D-055 to D-057) - read this part first

**Idea (D-056), title "You Can Only Steer What You Can Predict".** A frozen policy's success is part luck of the start, part luck of the noise. A noise controller can only use the second part, and per nat of
change it gains as much as its *efficiency*: the share of the outcome's variance that its score predicts on recorded episodes. Proofs in plain steps: `docs/phase3/THEORY.md`. The finished paper of phase two is in `paper/phase_two/`.

**State**

- Stage X (exploratory, seeds 300 to 399) is finished except X13 and X14: every run, its result and its flaws are in `EXPERIMENTS.md`, "Phase three, stage X".
- **The protocol is frozen** (D-057, commit 0165eee): `RESEARCH_PLAN.md`, section 10. It judges H1 to H4 on 14 held-back policies. Stage Y runs from the git worktree `/home/user/reframe_y`, detached at 0165eee, with `artifacts`
  and the four `results/y*` folders linked to this repository. Do not edit the worktree. (If the container is new: `git worktree add ../reframe_y 0165eee`, link the folders again.)
- Y1 (recordings) and Y2a (predictions of all 14 policies, commit 7d840ab) are complete. Y2b is running; Y3 has not started.
- The paper: number, table and figure scripts are ready (`scripts/paper_numbers.py`, `scripts/figures/{luck,law,training,data,same_start}.py`, all with `--spec configs/phase3/figures.json` or `--help`). The text is in the
  making and moves to `paper/main.tex` when stage Y is analysed.

**Next action** (stage Y commands from inside the worktree, with `PYTHONPATH` set to it)

1. Y2b: `python scripts/deploy.py configs/phase3/y2_law.json --workers 4`, repeated until every cell exists (192 in all; finished ones are skipped).
2. X14 in this repository: `python scripts/compare_simulators.py configs/phase3/x14_simulators.json`, and `python scripts/figures/same_start.py render`.
3. Y3: `python scripts/train_matrix.py configs/phase3/y3_training.json --workers 4`.
4. `python scripts/stage_y.py` applies the registered rules. Report whatever it says, in `EXPERIMENTS.md` and in the paper.
5. X13 (less noise and steering together, opened policies), then the paper.

At most 4 simulator processes at a time. All scripts skip finished files, so the same command resumes. One background run lasts at most two hours here.

# Phase two (finished)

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
- C5 done, all three predictions failed: scaling all noise gains 20.5 points on Can e5000 (scale 0.5), 5.5 on Can e8000, and 6.0 on Square (interval includes 0). **It repeats a published test** (DS-GRPO, arXiv 2612.30695,
  Table 9); the paper credits it. What stays ours is which directions the harmful and the needed noise lie in. E6 follows after D1 to D3.
- **D1 to D3 are finished and analysed** (plan 1.0, commit 3f7ba8d). Primary comparison: balanced minus raw = +0.080 AUC [0.064, 0.095], H2 supported, each setting positive by itself. Raw and gripper-only do not differ.
  Constant noise and residual actions are far below. Outcome and caveats: `EXPERIMENTS.md`, "Outcome of D1 to D3".
- **E1 is finished** (20 runs): balanced minus raw is +0.061, +0.033 and -0.003 AUC for 2, 4 and 8 directions. The trend is as predicted, but no single interval excludes zero. In the paper.
- **E2 is finished** (40 replays): 20 mm of error in the object position costs every controller and the frozen policy 0.18 to 0.27 success; trained controllers stay ahead only because they start higher. In the paper.
- **E3 is finished** (75 replays): the three predictions held. Balanced directions turn *missed* episodes into *met* ones, raw directions hardly do. In the paper, with the figure `outcomes.pdf`.
- The costs are measured (`results/cost/cost.json`) and in the paper. The behaviour figure is drawn and in the paper.
- **E4 and E5 are finished** and written up in `EXPERIMENTS.md`. E4: without any random noise every method gets worse on average. E5: without the noise in their own directions balanced controllers gain 8 to 17 points; raw ones
  lose 43 and 17 points in D1 and D3 and often never lift the can. E5 is drafted in the paper.
- **E6 is finished**: with half of its noise the frozen policy reaches 0.72 in D1, more than any controller with full noise; in D2 and D3 less noise does almost nothing and balanced controllers lead by 34 points.
- **All experiments are done, and the manuscript is complete** except for one sentence in the AI statement (red mark), which only the authors can write.

## What was left at the end of phase two

It belongs to the owner and will apply to the new paper as well:

1. Read the manuscript (`paper/`, built with `make -C paper`) and be able to explain it.
2. Write the marked sentence in the AI Disclosure Statement: what the authors checked themselves. No other place in the paper mentions AI tools (owner's instruction).
3. Decide on authors and on submission. The rules of the format are in D-054; the dates are in the venue's call for papers. The paper is anonymous; this repository is not, so the paper must not link to it.

If results change: `python scripts/make_numbers.py`, `python scripts/make_tables.py`, the script of the figure in `scripts/figures/`, then `make -C paper`. The main part may have at most 8 pages.

## Care while training runs

Creating a camera context changes the physics in the last digit, so never render inside a run that is measured. Replay first, save the
states, render afterwards (`scripts/figures/episode.py`). The training driver stops after two hours; start it again to resume.

Four training runs use all cores and about 2.5 GB. Run other heavy work with `nice` and a memory cap, for example
`(ulimit -v 9000000; nice -n 15 python -m pytest -q tests/transforms)`. No extra simulator processes. Do not use the memory cap for tests that
start the simulator: MuJoCo reserves a lot of address space, and the tests then fail for no other reason.

## Restarting in a new container

    bash scripts/setup_cloud.sh
    source ../reframe_work/venv/bin/activate
    export MUJOCO_GL=osmesa OMP_NUM_THREADS=1
    python scripts/fetch_checkpoints.py

Rollouts and interfaces live under `artifacts/` and are lost with the container. Recreate them with
`scripts/run_phase_response.py collect` (B1 configs) and `scripts/build_interfaces.py`; the hashes in
`results/<name>/interfaces.json` must match. Unfinished training runs restart from zero.
