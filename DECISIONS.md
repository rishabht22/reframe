# Decisions

Decisions D-001 to D-044 of the first project are in `docs/legacy/DECISIONS.md`. Numbering continues with R for the redesign.

**R-001 (2026-12-22) Specification.** `REFRAME_REDESIGN.md` replaces the first project's goals. Old records moved to `docs/legacy/`.

**R-002 Compute.** No GPU, lab server or NAS. Everything runs on a 4-core cloud container. To make this possible the robosuite
controller and physics loop were rewritten in C++ (about 4x faster, observations agree with the original to 1e-4 or better over 150 random steps, same success
flags), and the learner and decoder too (checked against PyTorch).

**R-003 Question.** Phases as the place to steer. Reason: PSS already covers a fixed response basis, the first project showed that the
nonlinear map brings no clear gain, and phase selection has not been studied for noise steering.

**R-004 Phases from a rule.** Four phases from object height and two distances. No learned segmentation, because the rule is easy to
inspect and the paper is about the use of phases, not about finding them. The rule needs the object position, which is a limitation.

**R-005 One learner for all interfaces.** Off-policy actor-critic with a Gaussian actor that starts at the noise prior. The published
DSRL learner is a separate baseline and is labelled as a re-implementation.

**R-006 Returns instead of one-step targets.** Pilot 1 failed for every setting: adaptation went below the pretrained policy and the
critic predicted values above 5, although returns lie in [0, 1]. An offline check on 100 held-out Can source episodes compared
critics trained on 300 others. After 8000 updates the state values of a critic with one-step targets correlate 0.41 with the
returns, those of a critic trained on full returns 0.67. The learner now uses n-step targets with a large n, clips bootstrap
values to [0, 1], and first fits the critic to the source rollouts. This was tuned on full steering, before any phase-gated run.

*Correction, same day.* The first version of this entry also said that the full-return critic ranks noise with a correlation of 0.14. That
number was wrong: the same random baseline was subtracted from both sides, which creates correlation by itself. With independent
baselines the correlation is about 0.02 for a critic on noise and 0.02 to 0.05 for a critic on decoded actions (Can). The signal
in one decision is weak, which is the difficulty that this project studies.

**R-007 KL control.** Pilot 2 was stopped after a few episodes: the temperature started too low, the actor moved 12 to 18 nats
from the prior per decision, and success fell to zero. The temperature now starts at 0.2 with a faster adjustment.

**R-008 Adapt from the frozen policy's own rollouts first.** The rollouts that measure the decision share also contain noise, actions
and outcomes, so they can train the critic and the actor before the robot moves again. In pilot D this alone raised Can from about
0.46 to 0.74 to 0.78. Every method gets this offline stage with the same rollouts and the same number of updates. New objectives relabel
the same rollouts. Online steps come after it and are counted separately.

**R-009 Action critic with distillation.** The critic learns on decoded action chunks and is distilled to the noise, as in DSRL. Offline
checks gave it about twice the held-out signal of a critic on noise (0.045 against 0.024 on Can), and pilot D gave 0.78 against 0.74. To
save time the frozen policy decodes eight more noise draws at every source decision once, and all methods reuse them.

**R-010 Common noise.** Evaluation episodes share reset seeds and noise draws across methods. An untrained actor reproduces the frozen
episode exactly, so paired differences come only from steering. The actor's mean is not used for evaluation because its noise is too
short for the diffusion policy (success 0.00 to 0.33 in pilot 3).

**R-011 Residual baseline.** It uses the same actor, critic and offline stage. The action critic is distilled on random corrections of the
proposed chunk, so the baseline also learns from the source rollouts.

**R-012 Steering score instead of decision share.** The decision share pointed to place and grasp on Square, but steering there gave
almost nothing in the pilot, while steering in reach gave the largest gain. The decision share measures when the outcome becomes
visible. It does not ask whether the policy's noise can change it or whether a critic can learn how. The steering score asks exactly
that on held-out source episodes. It was computed for Square before any Square single-phase run with this learner was read, and it
ordered the four phases correctly. The decision share stays in the paper as an alternative predictor.

**R-013 Less noisy steering score.** With one critic the score on Square depended on the random seed. The final version was chosen on development
rollouts by its agreement between random splits, not by adaptation results: V and Q come from different episodes (shared errors would
otherwise look like an effect), four critics and three values are averaged, the outcome is replaced by a generalised advantage estimate
(lambda 0.8, out of 1, 0.8 and 0 tried), and three random fold assignments are averaged.

**R-014 Two ways to limit the change.** One average KL limit over all phases lets the actor spend it where the critic varies most, which is
transport and place. "Everywhere" is therefore run twice in the main experiments: with the average limit, as usual, and with the limit in
every phase. Sets of two and three phases use the limit in every phase, so that adding a phase never takes budget from another one.

**R-015 Baselines.** DSRL-style steering failed offline with the default target entropy and became strong on Can (0.84) with target entropy 18. It
is run with that value. The action residual cannot learn from source rollouts, which contain no corrected actions, so it is compared in the
online stage, where its actor starts at zero correction.

**R-016 The update budget was too small for steering everywhere.** Four actors that were trained separately, one per phase, and then used
together looked much better than one actor for all phases (Square 0.67 against 0.53, Can 0.82 against 0.77). They also had four times the
gradient updates. The control with equal totals removed the advantage: one actor with four times the updates reached 0.65 on Square and 0.85
on Can (four replicates at that time). A planned follow-up on new replicates for the composed actors was therefore dropped before any of its
runs, and its code was removed. The same control changes the reading of P2 on Square: the selected phase is better than steering everywhere
only at the registered budget. The paper reports the registered result together with the budget curve, and it does not claim that steering less gives a better
final policy.

**R-017 Less noise as a baseline.** While reviewing the results I asked whether the gains need an actor at all, because a trained Gaussian also makes the noise smaller. Halving the
noise of the frozen policy gave 72% on Can without any learning (frozen 45%, trained actor of the grasp 75%). It gave nothing on Square or in the place phase of the second policy. The control
is exploratory, but it changes the message for Can, so it is in the abstract, in a results subsection and in the limitations. A follow-up halved the noise in one phase at a
time. On Can only the grasp responds, which supports the finding about phases without any learner.

**R-018 One phase has a ceiling.** With sixteen times the updates steering all phases is ahead of the selected phase on both tasks (72% against 67% on Square, 83% against 74% on Can). The paper
now says that selecting a phase saves training and does not give a better final policy. The registered comparison P2 is still reported as registered.
