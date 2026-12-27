# Where the work stands

Updated 2026-12-27, 01:35 UTC. Read this first after an interruption, then act on "Next action". Keep it short and current.

## Phase three (since 2026-12-25, D-055 to D-061) - read this part first

**Idea (D-056), title "An Efficiency Law for Noise Steering of Pretrained Robot Diffusion Policies" (D-062; before: "You Can Only Steer What You Can Predict").** A frozen policy's success is part luck of the start, part luck of the noise. A noise controller can only use the second part, and per nat of
change it gains as much as its *efficiency*: the share of the outcome's variance that its score predicts on recorded episodes. PPO spends updates x limit x decisions nats, whether it gains or not. A steered policy is a
frozen policy again, so measuring and small predicted steps can be repeated (rounds). Proofs in plain steps: `docs/phase3/THEORY.md`. The finished paper of phase two is in `paper/phase_two/`.

**State** (outcomes and caveats of every run: `EXPERIMENTS.md`)

- Stage X (exploratory, seeds 300 to 399): X14, X16, X17, X18 and X20 are done; X13 and X19 have not started and are optional.
- **Y7 is complete, H9 and H10 pass** (`results/y7_rounds.json`): nine held-back policies in rounds; the first group of six gains 0.55 standard deviations. Y8, first group: six rounds beat one large step on all six.
- H1 to H5 were judged from the frozen git worktree `/home/user/reframe_y` (commit 0165eee; do not edit it). **H1, H2, H4, H6, H7 and H8 pass, H3 and H5 fail.**
- X18, rounds on three opened policies: Can 41 to 88%, Hopper 1,156 to 1,656, Square 51 to 58%; predicted and measured steps correlate at 0.90.
- **Y9 is complete, H11 passes** (`results/y9_long_ppo.json`): six rounds end 12.8 points (standard error 1.1) above the better of two PPO settings with as many simulator steps, averaged over Lift e5000, Can ph and Can mh. PPO is 1.3 points better on Lift.
- **The paper is complete in `paper/`** (`make -C paper figures`, `make -C paper`): 8 pages, every number in `claim_manifest.json`. A copy went to the owner on 27 Dec. One sentence in the AI statement is for the owner. `docs/phase3/GUIDE.md` helps to explain and defend it.
- **Running** (D-061): Y10, the rounds on the first group with a second seed (H12). Beside it Y8, second group, and the second computation of the law (12 of 14 policies done; Transport is left).

**Next action** (repeat a command until every file exists; all scripts skip what is finished)

1. Y10: `python scripts/path.py configs/phase3/y10_repeat.json run --workers 4`, then `python scripts/rounds_judge.py configs/phase3/y10_repeat.json` judges H12.
2. Y11: `python scripts/train_matrix.py configs/phase3/y11_long_ppo_repeat.json --workers 4`, then `python scripts/long_ppo.py judge configs/phase3/y10_repeat.json configs/phase3/y11_long_ppo_repeat.json`.
3. Y8, second group: `python scripts/one_big_step.py configs/phase3/y7_rounds.json --workers 1`. Second computation: `python scripts/recheck_law.py configs/phase3/y2_law.json` until `results/recheck/y2_law.json` exists.
4. Log the outcomes in `EXPERIMENTS.md`; put the second seed into the paper (the averages of both seeds, as D-061 says) and send the updated version.

At most 4 simulator processes at a time. One background run lasts at most two hours here.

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
