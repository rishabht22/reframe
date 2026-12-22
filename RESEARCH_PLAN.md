# Research plan

Specification: `REFRAME_REDESIGN.md`. Literature basis: `docs/literature/REDESIGN_REVIEW.md`.

## Question

Do the physical phases of a manipulation task tell us where to steer a frozen diffusion policy?

1. Does steering the initial noise only in some phases (reach, grasp, transport, place) adapt the policy as well as steering it
   everywhere, or faster?
2. Can the right phase be chosen before adaptation, from rollouts of the pretrained policy alone?
3. Does each phase need its own steering directions?

Why it could matter: a chunked policy makes about 75 decisions in an episode and gets one success signal at the end. If the outcome is
decided in one phase, steering elsewhere adds decisions that carry no signal. Why it could fail: the learner may find the
important states by itself, or the time spent in the other phases may matter too.

## Why this and not something larger

The gap found in the literature is narrow: phase selection exists for action residuals with an expert controller, and noise steering
exists over whole episodes with one fixed interface. The study is feasible on four CPU cores with released checkpoints. It gives
useful knowledge whichever way it comes out, because the answer is a measurement on two tasks with different decisive phases.

## Method under test: phase-gated steering

1. Roll out the frozen policy (source data, shared by every method).
2. Label each decision with a phase, from object height and gripper-object and object-goal distance.
3. Compute the *decision share* of each phase: the part of the outcome variance that is caused by the policy's noise in that phase
   (`reframe/steer/decision.py`).
4. Train the noise actor only in the chosen phases. In the other phases the pretrained policy runs unchanged.

## Stages

| Stage | Purpose | Data split | Status |
|---|---|---|---|
| A | Make ordinary full steering work, so that the baseline is strong. The learner is tuned on the baseline only | dev | see `EXPERIMENTS.md` |
| B | Compare steering in single phases and combinations, per-phase and global directions | dev | open |
| C | Fix the method, baselines, budgets, seeds and analysis in this file and commit it | none | open |
| D | Registered main runs, ablations, robustness | main | open |

Pilot seeds and main seeds come from disjoint blocks (`reframe/steer/seeds.py`).

## Decision rules set before stage B

- If gating by the predicted phase gives no clear benefit over full steering in stage B, the paper reports where steering works and
  whether the prediction holds, and makes no claim of a better algorithm.
- If phase-specific directions do not beat global ones in stage B, they stay in the paper only as an ablation.
