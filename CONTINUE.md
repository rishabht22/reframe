# Where the work stands

Updated 2026-12-30, 10:55 UTC. Read this first after an interruption, then act on "Next action". Keep it short and current.

## Phase three (since 2026-12-25, D-055 to D-077) - read this part first

**Paper: "An Efficiency Law for Noise Steering of Pretrained Robot Diffusion Policies" (D-062, rewritten in D-063).** The success of a frozen robot policy varies with the initial state and with the noise the policy draws. Noise steering can only
use the second part. Per nat of KL divergence it gains as much as its *efficiency*: the share of the outcome's variance that its critic predicts on held-out rollouts of the frozen policy. A steered policy is a frozen policy again, so
measuring and small predicted steps can be repeated (iterative noise steering). Proofs in plain steps: `docs/phase3/THEORY.md`. How to explain it: `docs/phase3/GUIDE.md`. The paper of phase two is in `paper/phase_two/`.

**Rules for the text (owner, 27 Dec):** only robot policies, no metaphors, standard terms (critic, variance, KL budget, iteration, held-out), experiments presented as in a robotics paper; AI tools are mentioned only in the statement at the end.

**State** (outcomes and caveats of every run: `EXPERIMENTS.md`)

- H1, H2, H4, H6 to H11 pass; H3 and H5 fail. They were tested with version 1 of the algorithm (mean shift, 2,048 rollouts per iteration, no reuse), which the paper of 05:00 UTC describes.
- **Problem (D-067):** DSRL's published curves end higher than version 1 on the three policies that both use (Can e5000 about 96% at 1.3 million steps, Square td100 97% at 3 million, Hopper about 3,000 at 1 million).
- **Version 3, "select" (D-068): in every decision the frozen policy proposes 32 action chunks and a critic chooses.** X27 had a flaw (inputs of the value networks not standardised) and was stopped. X29 is the corrected version:
  Can e5000 43% to 98% after 0.85 million simulator steps, Can e8000 79% to 99% after 0.55 million, Square td100 49% to 72% after 0.90 million (still rising), Hopper 1,174 to 2,100 after 2.8 million. All four paused, they resume.
- X28: the DSRL variant that its authors use for these tasks (DSRL-NA, `reframe/luck/dsrl_na.py`) on Hopper and Can e5000. **On Hopper it is much faster than our method: 2,593 after 0.2 million steps** (ours: about 2,080 after 0.6 million).
- **Version 4 (candidate for the final algorithm):** as version 3, and the 32 noise vectors are drawn around a learned mean (`shift`), iterations of 64,000 simulator steps, the critic is trained further, and **the efficiency sets the size of
  every step** (`per_r2`, THEORY.md section 10). X32 (always 12 nats) rises fast and then loses. X33 had three flaws and was stopped. X35 (seed 350): Can 96.6% after 0.30 million steps, Hopper 2,444 after 0.60 million, Square stuck near 54%.
- X36 to X44, all seed 351, in one line each. X36 (constant 480, average over four iterations): Square 88.9%, Can 98%. X39 (decision-wise efficiency `precise`, value function that knows the controller `value_knows`, constant 2,000): Can 98.3%,
  Hopper 2,791 then 2,536, Square 78.0 then 63.6%. X40 (gain against step size): a larger constant with the limit at certain success (`certain`) is best. X42: too far from the frozen policy hurts, halving the controller helps. X43 (`fade`): too
  strong a pull back, not chosen. X44: starting from the frozen policy with half noise leaves the critic nothing to learn on Hopper.
- **The final algorithm is fixed (D-069): the variant `pull` of X47**, chosen by the registered rule (`scripts/choose.py`: criterion 1.947; `along5` 1.936, `law` 1.927 but unstable on Square, `same` 1.922). Can e5000 45 to 98.5%, Square td100 46 to 81.8%,
  Hopper 1,168 to 2,852 within one million steps. X45: less noise for the finished controller does not help, so it is not included. Explained in plain words in `docs/phase3/GUIDE.md`.
- **Y14 (running): the final algorithm and PPO (two variants) on the nine held-out policies, seeds 430 to 432, 1.0 million steps each; H16 to H20 (D-069, D-070).** Rules in `scripts/judge_y14.py`, table and numbers in `scripts/y14_table.py`, figure in
  `scripts/figures/heldout.py`, learning curves with `scripts/curves.py configs/phase3/fig_curves.json`, text in `paper/heldout.tex` (replaces the content of the section on held-out policies in `paper/draft.tex` when the results are there).
- **Y15 (after the first seed of Y14): the same on three policies that see through a camera, seeds 440 to 442; H21, H22 (D-071).** `scripts/stage_y15.py`. It replaces Y13, which never ran.
- **Version 5 is the final algorithm (D-075, 28 Dec, 18:21 UTC): the same iterative steering with a critic trained by temporal differences** (`reframe/luck/td.py`, `scripts/steer.py`, settings of X56). Development runs: Can e5000 45 to 97%, Can e8000 76 to
  98.5%, Square td100 46 to 92%, Hopper 1,177 to 2,947 within one million steps. The critic was compared with 20 others on recorded rollouts first (X54, X55, X57; `scripts/critic_table.py`).
- **Y16 (running): version 5 on all 14 held-out policies, seeds 450 to 452; H23 to H27.** `scripts/stage_y16.py`, `scripts/judge_y14.py y16`. PPO on the five additional policies: `configs/phase3/y16_ppo.json`. Then X59 (ablations), X60 (step sizes), version 5 with
  seed 352 on the development policies, Y15 (camera policies, version 5), and the rest of Y14 (version 4). Then `scripts/final.py configs/phase3/y16_final.json`, `scripts/judge_y14.py y16`, `scripts/y14_table.py`, `scripts/dev_numbers.py`, `scripts/figures/heldout.py`.
- X50: controllers trained in the fast simulator get the same results in the original robosuite (Lift, Can ph, Can mh). D-073: in comparisons with PPO the controller is chosen within a strict limit of 1.0 million steps.
- Y16, seed 450 is complete (scores and the bad step predictions: `EXPERIMENTS.md`): 12 of 14 policies improve clearly, the two Transport policies do not. On HalfCheetah, half the noise without learning (4,507) beats the trained controller (4,292). **The gains of single steps are predicted about twice too high; H25 will fail and H28 (D-077) probably as well. They stay as
  registered; the paper must say so** (the efficiency of an iteration rests on about 200 rollouts, and a step is only taken when it was measured high). D-076: no step if all measured outcomes are equal.
- X49 was dropped (D-075); its place is taken by X59, the ablations of version 5. The table is written by `scripts/dev_numbers.py`.
- Version 1 is finished: Y10 stopped after two of six policies, Y11 stopped, Y12 withdrawn (D-072); H12 and H13 are undecided.
- Published curves of DSRL, DPPO and four more methods for six checkpoints that are identical to ours: `results/published/dsrl.json` (`scripts/published_curves.py`). They count 300 or 400 steps for every episode, so ours are counted the
  same way in comparisons (`limit` in `scripts/curves.py`).
- Working draft of the new paper: `paper/draft.tex` (sent to the owner on 27 Dec, 15:47 UTC). `paper/main.tex` still describes version 1.
- The DSRL baseline on Can was unfair: its training episodes ended at success, those of its authors do not. Corrected (`to_limit`); X34 repeats it on Can e5000 (seed 349): 54.5% after 0.15 million steps, close to the published curve; paused, resumes. On Hopper nothing changes (X28, resumes as job `x28_hopper_b`).
- X22 (SAC variant of DSRL on Can e5000) and X34 (DSRL-NA on Can e5000, 0.15 million steps) are paused. X24 was stopped.

**Next action**

1. Keep the queue running (Y16 seed 450, PPO seed 430, all their scores, the scores of the frozen policies, X60 and version 5 with seed 352 are done, Can e8000 excepted; every run of Y16 is scored right after it with `scripts/final.py configs/phase3/y16_final.json --methods ours --seeds N --policies P`; `ours_end`, promised in D-073, comes last): X59 (running), then the seeds 451 and 452, Y15 and the rest of Y14.
   Every script resumes: start the same command again. Commit `results/` as runs finish.
2. When Y16 is complete: `python scripts/final.py configs/phase3/y16_final.json --workers 4`, `python scripts/judge_y14.py y16`, `python scripts/recheck_y16.py` (second computation, must agree; then say so in the appendix), `python scripts/y14_table.py`, `python scripts/figures/heldout.py`, `python scripts/curves.py configs/phase3/fig_curves.json`, `python scripts/curve_numbers.py` (with the runs of Y16 and
   X56), `python scripts/dev_numbers.py`. Report the outcome of every hypothesis (H23 to H28), whatever it is. The same for Y15 (`stage_y15.py judge`) and Y14 (`judge_y14.py`).
3. Finish `paper/draft.tex` (the section on held-out policies is in place and waits for its numbers; the main text has eight pages), make it `paper/main.tex`, run all tests, check that every number traces to a file (`claim_manifest.json`), and send the PDF to the owner.

Commands: `python scripts/steer.py configs/phase3/y16_ours.json --workers 1 --policies P --seeds N`; version 4: `python scripts/iterate.py configs/phase3/y14_ours.json run --workers 1 --policies P --seeds N`; `python scripts/dsrl_matrix.py configs/phase3/x34_dsrl_na.json --settings S`; for the paused
stages `python scripts/path.py <config> run --workers N` (Y10, Y13) and `python scripts/train_matrix.py <config> --workers N` (Y11, Y12). All of them resume. Run them from a frozen git worktree, so that the main copy can be edited.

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

Creating a camera context changes the physics in the last digit, so never render inside a run of a policy without a camera. Replay first, save the
states, render afterwards (`scripts/figures/episode.py`). Policies with a camera (`*_img`) always run with the context, so this does not concern them. The training driver stops after two hours; start it again to resume.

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
