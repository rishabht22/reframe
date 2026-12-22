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
