# Research plan

Specification: `REFRAME_REDESIGN.md`. Literature basis: `docs/literature/REDESIGN_REVIEW.md`.

## Question

Do the physical phases of a manipulation task tell us where to steer a frozen diffusion policy?

1. Does steering the noise in a single phase (reach, grasp, transport, place) adapt the policy as well as steering it everywhere?
2. Can the right phase be chosen before adaptation, from rollouts of the pretrained policy alone?
3. Does each phase need its own steering directions?

The gap in the literature is narrow: phase selection exists for action residuals, with an expert controller, and noise steering exists over
whole episodes with one fixed interface. The study is feasible on four CPU cores with released checkpoints.

## Method: phase-selective steering

1. Roll out the frozen policy and record noise, actions and success (source rollouts, shared by every method).
2. Label each decision with a phase from object height, gripper-object distance and object-goal distance (`reframe/steer/phases.py`).
3. Compute the steering score of every phase from held-out source episodes (`reframe/steer/score.py`) and select the highest.
4. Train critic and noise actor on the source rollouts, steering only in the selected phase. Elsewhere the pretrained policy runs
   unchanged. Optionally continue online.

## Stages

| Stage | Purpose | Data split | Status |
|---|---|---|---|
| A, B | Pilots: make the learner work, find the predictor, tune the baselines | dev | done, all runs in `EXPERIMENTS.md` |
| C | Fix the protocol below and commit it before any main run | none | registered (this commit) |
| D | Main runs, baselines, ablations, online stage, robustness | main | single-phase stage complete, the others running |

## Registered protocol

Registered by the commit that sets the status of stage C to "registered". Changes after that are listed under "Deviations".

**Replicates.** Five (r = 1 to 5). Each has its own source rollouts (source block, run seed 10 + r), its own interfaces and scores,
network initialisation, training episodes (block `train`) and 200 evaluation episodes (block `eval`). Nothing is shared between
replicates. Within a replicate all methods use the same source rollouts, reset seeds and evaluation noise. No replicate will be added
or removed after results are seen.

**Conditions.** Policy checkpoints, objectives and source data:

| Condition | Checkpoint | Success means | Source episodes |
|---|---|---|---|
| Can, success | `can_dppo_e5000` | can in its bin within 300 steps | 1200 |
| Can, fast | `can_dppo_e5000` | the same within 200 steps | the same 1200 |
| Can, precise | `can_dppo_e5000` | can enters the bin within 6 cm of the bin centre, 300 steps | the same 1200 |
| Square, success | `square_dsrl_td100_e3000` | nut on the peg within 400 steps | 1200 |
| Square, fast | `square_dsrl_td100_e3000` | the same within 250 steps | the same 1200 |

The benchmark success rate is recorded next to every other objective. The source size comes
from the pilots: 400 episodes were enough on Can but not on Square, and the score needs many episodes to be precise.

**Learner.** Identical for all interfaces, see `AGENT` in `scripts/make_jobs.py`: 5000 critic updates, then 5000 updates of critic and
actor, KL target 1 nat per steered decision. No hyperparameter depends on the phase or the condition.

**Runs.** `scripts/make_jobs.py` is the exact list.

| Stage | Methods | Conditions |
|---|---|---|
| single | frozen, everywhere (KL limit on average over all decisions, the usual setting), everywhere with the KL limit in every phase, reach, grasp, transport, place | all five |
| baselines | DSRL-style (bound 1.5, target entropy 18), response directions (PSS-style, k = 8), random directions (k = 8) | Can success, Square success |
| ablations | two and three best-scored phases (KL limit in every phase), per-phase directions (k = 8), the same directions given to the wrong phases, random directions per phase | Can success, Square success |
| data | selected phase (score from the same episodes) and everywhere, from only the first 100 and 300 source episodes | Can success, Square success |
| online | selected phase, everywhere, DSRL-style, action residual. 40k more steps on Can, 60k on Square. The residual's actor learns only from its own online data, because source rollouts contain no corrected actions. Residual scale 0.03 | Can success, Square success |

"Selected" always means the phase with the highest steering score of that replicate. For the offline stage this is one of the four
single-phase runs, looked up after the runs.

**Primary analyses.** The replicate is the unit. Mean and 95% Student-t interval over five replicates.

- P1, prediction: gain of the selected phase minus the mean gain of the other three phases, averaged over the five conditions. Gain
  is success minus the success of the frozen policy on the same episodes.
- P2, selection against steering everywhere: success of the selected phase minus success of steering everywhere, separately for Can
  success and Square success.

**Secondary analyses.**

- The gain of the phase that each alternative rule would pick: decision share, difference between the actions of successful and failed
  episodes (the signal of Probabilistic Chunk Masking), where failed episodes end, share of decisions, action response to noise, always the
  same phase, a random phase, the best phase of the other replicates in hindsight.
- Trying every phase on the robot instead of scoring: choose the phase by its first 5 to 100 evaluation episodes, measure on the last 100.
- Rank correlation between score and gain over the 20 phase-condition pairs.
- Selected phase against each baseline. Everywhere with the limit in every phase against everywhere with the average limit.
- Success against the number of source episodes (100, 300, 1200). Number of phases. Directions. Learning curves of the online stage.
- Harm to benchmark success under the other objectives, episode length, path length, placement distance, where failed episodes end, KL by phase.

**Robustness**, registered now, run after the main stages: scores from the first 100, 300 and 600 episodes, scores under
changed phase thresholds, constant errors of the
observed object position at evaluation (normal with 1 and 2 cm standard deviation per horizontal axis, 100 episodes per run, frozen, selected and
everywhere on Can success and Square success), a second Can checkpoint (`can_dppo_e8000`, precise, frozen, everywhere and single phases).

**Reporting.** Every run is reported, whatever its result. If P1 or P2 fails, the paper says so in the abstract.

## Deviations and additions

No registered run or analysis was changed so far. Exploratory additions, decided after the single-phase runs of replicate 1 had been seen
(2026-12-22) and labelled as such in the paper:

- Closing points: where the gripper closes on the object for the first time, with and without steering (`scripts/analyze_grasps.py`).
- Mixed actors: single-phase actors used together, and the actor trained everywhere used in one phase only (`scripts/eval_mixed.py`). They
  test whether steering everywhere fails because of the training or because of what it does in the other phases.
- KL control: steering everywhere with a limit of 0.3 nats was planned as well, and dropped before any run because the update budget
  explained the difference.
- Update budget (`make_jobs.py budget`, decided 2026-12-22 23:57 UTC): the registered runs give every method 10,000 gradient updates. A control
  for the mixed actors showed that this is too little for one actor that steers all phases: with four times the updates steering everywhere
  rose from 46.5% to 67.5% on Square in replicate 1 (limit per phase: 48.0% to 64.0%), which is above the selected phase with the
  registered budget (63.5%). P2 on Square may therefore measure how fast a method learns and not how good it becomes. All five replicates
  are now also run with four times and with a quarter of the updates, for the selected phase, steering everywhere, the DSRL-style actor (four
  times only) and the composed actors. After three replicates on Square had confirmed the effect, the four-times runs were extended to the
  other three conditions (selected phase and steering everywhere) and to every single phase on both benchmark objectives, to see whether the
  best phase depends on the budget. When the five replicates on Square were complete, with all methods between 64% and 67%, sixteen times the
  updates were added for the selected phase and for steering everywhere, to see whether these are final values, and four times the updates for two and
  three phases and for the two interfaces with eight directions. The registered analyses stay as they are and are reported together with this result. Two further
  controls (limit per phase with four times the updates, wider network) were dropped after replicate 1 of the first. The first was taken up again on
  2026-12-23 (05:00 UTC) for all replicates, because the runs with two and three phases use this limit and need it for a comparison with four.
- Smaller noise without learning (decided 2026-12-23 04:12 UTC, before any run of it): the actors may help only because they draw shorter noise vectors than
  the Gaussian prior, which needs no learning. The frozen policy is therefore also evaluated with zero noise, half the noise and the bounded noise of the
  untrained DSRL-style actor, in all phases and in the selected phase only (`eval_mixed.py`), on both benchmark objectives.
- Fewer source episodes with four times the updates (decided 2026-12-23 04:15 UTC, before any run of the registered data stage): the registered runs with 100 and
  300 source episodes use the small update budget as well, so they mix two effects. On a robot the episodes are the scarce resource. The same runs
  are therefore repeated with 40,000 updates.
- Selection and training with few episodes, separated (decided 2026-12-23 05:20 UTC, after three replicates of the data stage): with 100 or 300 episodes the score
  often names another phase than with 1200. Where it does, the phase of the 1200 episodes is also trained on the few episodes (`best_n100`, `best_n300`), with both
  update budgets. This shows how much is lost by the wrong phase and how much by the smaller training set. It is not a method, because it uses the score of all episodes.
- Second policy with four times the updates, selected phase and all phases (decided 2026-12-23 07:56 UTC, after the registered runs of the second policy had been seen): the
  same check of the update budget as for the other conditions.
- Noise scale, second part (decided 2026-12-23 10:18 UTC, after replicate 1 of the first part): on Can half the noise gave 70.0% without any learning (frozen 44.5%,
  steered grasp 77.0%), everywhere and also when it was used in the grasp phase only. So a large part of the gain on Can may not need an actor. Three additions for all
  five replicates, both benchmark objectives: a quarter and three quarters of the noise, half the noise on the second policy (precise), and the trained actors
  taken apart, once with only their mean and once with only their noise scale. The paper reports half the noise as a baseline, whatever the other replicates show.
- Noise scale, third part (decided 2026-12-23 10:52 UTC, with one replicate of Can and two of Square seen): half the noise in one phase only, for each of the four phases, both
  benchmark objectives, five replicates. It asks whether the phases differ in the same way when nothing is learned. If the same phase stands out, the
  answer to "where" belongs to the task and the policy and not to our learner.
