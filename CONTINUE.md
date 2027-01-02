# Where the work stands

Updated 2027-01-02, 14:47 UTC. Read this first after an interruption, then act on "Next action". Keep it short and current.

## Phase three (since 2026-12-25, D-055 to D-078) - read this part first

**Paper: "An Efficiency Law for Noise Steering of Pretrained Robot Diffusion Policies" (D-062, rewritten in D-063).** The success of a frozen robot policy varies with the initial state and with the noise the policy draws. Noise steering can only
use the second part. Per nat of KL divergence it gains as much as its *efficiency*: the share of the outcome's variance that its critic predicts on held-out rollouts of the frozen policy. A steered policy is a frozen policy again, so
measuring and small predicted steps can be repeated (iterative noise steering). Proofs in plain steps: `docs/phase3/THEORY.md`. How to explain it: `docs/phase3/GUIDE.md`. The paper of phase two is in `paper/phase_two/`.

**Rules for the text (owner, 27 Dec):** only robot policies, no metaphors, standard terms (critic, variance, KL budget, iteration, held-out), experiments presented as in a robotics paper; AI tools are mentioned only in the statement at the end.

**State** (outcomes and caveats of every run: `EXPERIMENTS.md`; decisions: D-055 to D-078)

- The law was tested with version 1: H1, H2, H4, H6 to H11 pass; H3 and H5 fail; H12 and H13 are undecided (stopped, D-072); H14 and H15 were withdrawn.
- **The final algorithm is version 5 (D-075)**: iterative steering, 32 candidates, a critic trained by temporal differences (`reframe/luck/td.py`, `scripts/steer.py`, settings of X56), step size from the efficiency. Versions 1 to 4 are described in the appendix of the
  paper only as far as their results are used.
- Development runs of version 5 (mean of the last four iterations, seeds 351 / 352): Can e5000 96.8 / 98.5%, Can e8000 98.5 / 98.4%, Square td100 91.6 / 89.7%, Hopper 2,947 / 3,037.
- **X59 (ablations) is done:** with steps of 12 nats 11 of 50 iterations are undone, with full steps 12 of 50, with our rule none of 102. Without the KL cost to the frozen policy the scores are the same. **X61 (b halved and doubled) is registered and queued after Y17.**
- **Y16 (H23 to H28): version 5 on all 14 held-out policies, seeds 450 to 452, against PPO (two variants, seeds 430 to 432).** Seed 450 and PPO seed 430 are complete and scored: 12 of 14 policies improve, the two Transport policies do not; ours is above the better PPO
  variant on the twelve others. Half the noise without learning beats us on HalfCheetah and Transport MLP. The gains of single steps are predicted much too high; H25 will fail and H28 probably as well. They stay as registered and the paper says so. Seeds 451 and 452 are complete and scored and show the same picture. H24 fails: Transport MLP ends at 1.1% on average against 2.1% of the frozen policy. PPO seed 432 is running.
- **Y17 (H29, H30; D-078): the same algorithm with fixed steps of 12 nats on all 14 held-out policies, seed 450.** **Runs complete: H29 passes (26 of 237 iterations undone against 0 of 241, on 11 policies), H30 fails (average score +0.04 standard deviations, interval -0.04 to 0.16).** Final controllers: +0.05 (-0.01 to 0.12), no clear difference. All of it is in the paper (`paper/fixed_numbers.tex`, `paper/tables/fixed.tex`).
- **Y18 (H31, H32; D-079): fixed steps of 5 nats, the average step of our rule, on all 14 held-out policies, seed 450.** It shows whether the rule does more than take smaller steps. `scripts/stage_y18.py judge`; the abstract, the introduction and Section 6.6 depend on the outcome (D-079 says how).
- Y15 (H21, H22; D-071): three policies that see through a camera, seeds 440 to 442, `scripts/stage_y15.py`. Y14 (H16 to H20): version 4 on nine held-out policies, the rest of its runs comes last.
- X28: our implementation of DSRL reaches 2,991 on Hopper after 1.0 million steps, the published curve 3,031. Comparisons with DSRL and DPPO use the published curves (`results/published/dsrl.json`; steps counted with the full time limit, `limit` in `scripts/curves.py`).
- `paper/draft.tex` is the new paper (eight pages; red marks where results are missing). `paper/main.tex` still describes version 1.

**Next action**

1. Keep the queue running, in this order (changed 31 Dec, 08:06 UTC, so that the main comparison is complete first): Y17 and its scores, PPO seed 431 and scores, Y16 seed 452 and scores, PPO seed 432 and scores, X61, Y15 seed 440, Y18 and its scores, Y15 (other seeds) and its PPO, X50, the rest of Y14, X34, `ours_end` (D-073). Every script resumes: start the same command again. Commit `results/` as runs finish.
2. (done: Y17)
3. When Y16 is complete: `python scripts/final.py configs/phase3/y16_final.json --workers 4`, `python scripts/judge_y14.py y16`, `python scripts/recheck_y16.py` (second computation, must agree; then say so in the appendix), `python scripts/y14_table.py`, `python scripts/figures/heldout.py`,
   `python scripts/curves.py configs/phase3/fig_curves.json`, `python scripts/curve_numbers.py`, `python scripts/run_time.py y16_ours`, `python scripts/dev_numbers.py`. Report every hypothesis. The same for Y15 (`stage_y15.py judge`) and Y14 (`judge_y14.py`).
4. Finish `paper/draft.tex`, make it `paper/main.tex`, run all tests, check that every number traces to a file (`claim_manifest.json`), and send the PDF to the owner.

Commands: `python scripts/steer.py configs/phase3/y16_ours.json --workers 1 --policies P --seeds N`; fixed steps: the same with `y17_fixed.json`; constant b: `x61_constant.json --settings half_b double_b`; scores: `python scripts/final.py configs/phase3/y16_final.json --methods ours --seeds N --policies P`; version 4: `python scripts/iterate.py configs/phase3/y14_ours.json run --workers 1 --policies P --seeds N`.
Run them from a frozen git worktree, so that the main copy can be edited.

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
