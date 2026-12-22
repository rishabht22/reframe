# Research plan

Version 0.1, 2026-12-22. **Provisional**: written before the updated literature review and before any new experiment.
Version 1.0 will be the registered confirmatory protocol (stage C). Changes are recorded in `DECISIONS.md`.

## 1. What the first phase leaves us

- Steering 8 informed noise directions learned about as fast as steering all 28 on three policies (3 seeds each).
- With PPO and 100,000 environment steps, success rose on Can e5000, hardly moved on Can e8000 (74.5% at the start) and did
  not move on Square. Most of those comparisons were between flat curves and could not separate methods.

So the new study needs a learner and a budget with which full steering visibly improves the policy, before any two
steering interfaces are compared.

## 2. Working question and hypotheses

**When a frozen diffusion policy is adapted through a few noise directions, should those directions change with the phase of the task?**

Approaching, grasping, transporting and placing need different corrections. A fixed basis must cover all of them with the
same few directions. The proposed method keeps one small basis per phase.

| ID | Hypothesis | Would be refuted by |
|---|---|---|
| H1 | The noise directions that most change the action differ between phases | Phase bases differ no more than bases from two halves of the same phase |
| H2 | At equal dimension, actor, observations and source data, phase-specific bases learn faster than one global basis | The paired difference in success AUC has an interval that includes zero |
| H3 | The benefit comes from matching bases to phases | Shuffled phase labels or random per-phase bases do as well |
| H4 | The benefit is largest for very few directions and vanishes at 28 | No trend with dimension |

Risk known in advance: the PSS paper reports that 8 fixed directions already keep at least 97.9% of the response of these
diffusion policies. If so, phase bases can only help at smaller dimensions. Gate G1 checks this before any training.

## 3. Method (simplest version)

1. Roll out the frozen policy and label each decision with a phase, using only the policy's own observations (gripper
   opening, gripper-object distance, object height, object-target distance).
2. For each phase, estimate how each noise direction changes the action chunk, and keep the top `k` directions. The global
   baseline does the same on all states pooled, from the same data.
3. Freeze the bases. A small actor outputs `k` numbers per decision; they are added along the current phase's directions.
   The remaining directions keep their original Gaussian noise. The diffusion policy is never changed.

Neighbouring phase bases are rotated to agree as closely as possible, so the actor's outputs keep their meaning at a phase
switch. This does not change the subspaces.

## 4. Stages and gates

| Stage | Content | Gate |
|---|---|---|
| A | Environment, checkpoint hashes, base success, determinism, PPO and evaluation audit, cost profile | A: base success within the first phase's 95% intervals |
| Lit | Updated review from primary sources, closest work, required baselines | Lit: no prior work already answers the question |
| B1 | Response per phase, `k` = 1, 2, 4, 8, on Can and Square. No training | G1: at some `k` <= 8, phase bases keep at least 10 percentage points more held-out response than the stronger of two global bases (natural or equal phase weights) in at least one phase, on at least one task, with a 95% episode-bootstrap interval above zero |
| B2 | Learner and budget chosen with **full** steering only, development seeds | G2: full steering gains at least 15 points of success on Can within an affordable budget |
| B3 | Phase against global bases on Can, 3 development seeds | Decides whether to register, simplify or change direction |
| C | Freeze version 1.0 of this plan | Committed before any confirmatory seed is used |
| D | Main experiments: Can and Square, source and held-out objectives, at least 5 seeds where affordable | |
| E | Ablations, robustness, failure analysis | |
| F | Manuscript, figures, review passes | |

If G1 or the literature check fails, the direction changes. Candidates, one to be chosen: (a) how many steering directions a
given interaction budget can use; (b) in which phases steering is needed at all; (c) transfer of a learned interface
between objectives.

## 5. Baselines

Frozen policy; full 28-direction steering; global response-ranked basis (PSS-style); global reward-informed basis; random
basis; residual correction in action space. DSRL-style steering (off-policy, full noise) if stage B2 shows it is affordable.
The first phase's nonlinear map is cited as a historical result and not re-run.

All methods share checkpoints, observations, source data, reward, reset seeds, evaluation episodes, actor and critic sizes
and tuning effort. The global baselines also receive the phase label as an input, so that a phase method cannot win through
extra information.

## 6. Seeds and data

| Use | Training seeds |
|---|---|
| First phase (never reused) | 0 to 32 |
| Development (stage B) | 100 to 109 |
| Confirmatory (stages D and E) | 200 to 209 |

Evaluation and source-data episodes use new seed streams tagged `redesign-v1`. Objectives are split into source, validation
and held-out sets in version 1.0, before confirmatory runs.

## 7. Metrics and statistics

Primary: area under the success curve up to a common number of environment steps. Secondary: final success, return,
placement error, completion time, path length, success on the original task. The unit of replication is the training seed.
Reported: every seed, means, paired differences with bootstrap intervals, evaluation episode counts, actual steps. Cost of
building an interface is reported separately and in the total.

## 8. Compute

Measured on 2026-12-22 with random actions: four simulator processes give about 390 environment steps per second together,
so at most 1.4 million steps per hour, before learning and evaluation. The experiment matrix is sized from measured cost and
seed-to-seed variability at the end of stage B.
