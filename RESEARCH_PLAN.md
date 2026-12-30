# Research plan

Version 2.0. **The current protocol is section 10 (phase three).** Sections 1 to 9 are version 1.0 of phase two, frozen 2026-12-23, 00:40 UTC, before any confirmatory seed was used; section 9 is its confirmatory protocol. A first version (0.9) was written after B3 and before any result of B4, B5 or B6; the choices it left open
were settled by the registered rules of B4 to B7 and B6b. Version 0.1 asked whether steering directions should depend on the task phase (D-049). Changes are
recorded in `DECISIONS.md`.

## 1. What the first phase leaves us

- Steering 8 informed noise directions learned about as fast as steering all 28 on three policies (3 seeds each).
- With PPO and 100,000 environment steps, success rose on Can e5000, hardly moved on Can e8000 (74.5% at the start) and did
  not move on Square. Most of those comparisons were between flat curves and could not separate methods.

So the new study needs a learner and a budget with which full steering visibly improves the policy, before any two
steering interfaces are compared.

## 2. Working question and hypotheses

**When a frozen diffusion policy can be steered along only a few noise directions, should they go to the gripper or to the arm?**

The published rule (PSS) picks the directions with the largest average effect on the action chunk. On the released Can and Square
policies that effect is almost entirely the gripper command switching between open and closed in a small share of states (C1). The
simulator uses only the sign of that command, so its size is not meaningful. A small raw-ranked basis therefore mostly steers gripper
timing. We compare it with a ranking in which every state counts equally, which mostly steers arm motion.

| ID | Hypothesis | Would be refuted by |
|---|---|---|
| H1 | Raw response ranking mostly selects gripper directions | C1. **Supported** on three policies |
| H2 | At equal small k, the balanced ranking adapts the policy faster than the raw ranking | The paired difference in success AUC has an interval that includes zero or lies below it |
| H3 | The difference comes from the action channel: gripper-only directions behave like raw ones (balanced and arm-only directions are already the same at k = 4) | Gripper-only and raw steering differ clearly |
| H4 | The difference shrinks as k grows, because raw bases reach the arm directions by k = 8 | No trend with k |

The opposite of H2 is a real possibility and equally informative: if grasp timing is what these policies get wrong, raw ranking
already picks the right directions.

## 3. Method (simplest version)

1. Roll out the frozen policy. At sampled states, measure how each noise direction changes the action chunk (forward differences).
2. **Raw** (PSS-style): average the squared responses over states and keep the top k directions. **Balanced** (ours): first divide each
   state's response by its total, then average. Nothing else differs. Controls: arm-only and gripper-only rankings, a random basis,
   and all 28 directions.
3. Freeze the basis. A small network adds a learned shift to the k chosen coordinates of the policy's random noise; the others are untouched.
   Training starts exactly at the frozen policy. The same PPO learner and setting trains every interface (D-050, D-051). The diffusion
   policy is never changed.

A per-phase version of the balanced ranking may be kept as an ablation.

## 4. Stages and gates

| Stage | Content | Gate |
|---|---|---|
| A | Environment, checkpoint hashes, base success, determinism, PPO and evaluation audit, cost profile | A: base success within the first phase's 95% intervals |
| Lit | Updated review from primary sources, closest work, required baselines | Lit: no prior work already answers the question |
| B1 | Response per phase, `k` = 1, 2, 4, 8, on Can and Square. No training | G1: at some `k` <= 8, phase bases keep at least 10 percentage points more held-out response than the stronger of two global bases (natural or equal phase weights) in at least one phase, on at least one task, with a 95% episode-bootstrap interval above zero |
| C1 | What the ranked directions control, on fresh episodes | Predictions in `EXPERIMENTS.md`. **Held** |
| B2 | Learner and budget chosen with **full** steering only, development seeds | G2: full steering gains at least 15 points of success on Can within an affordable budget |
| B3 | Raw against balanced directions on Can, small k, 3 development seeds | Decides whether to register, simplify or change direction |
| C | Freeze version 1.0 of this plan | Committed before any confirmatory seed is used |
| D | Main experiments: Can and Square, source and held-out objectives, at least 5 seeds where affordable | |
| E | Ablations, robustness, failure analysis | |
| F | Manuscript, figures, review passes | |

G1 passed by its rule but not in substance, and the direction changed (D-049).

## 5. Baselines

Frozen policy; full 28-direction steering with the same PPO learner; raw response ranking (PSS-style); random basis; residual
correction in action space. A constant-noise search (golden-ticket-style) if affordable.
The first phase's nonlinear map is cited as a historical result and not re-run.

All methods share checkpoints, observations, source data, reward, reset seeds, evaluation episodes, actor and critic sizes
and tuning effort. All of them receive the same inputs.

## 6. Seeds and data

| Use | Training seeds |
|---|---|
| First phase (never reused) | 0 to 32 |
| Development (stage B) | 100 to 109 |
| Confirmatory (stages D and E) | 200 to 209 |
| Phase three, exploratory (stage X, D-055) | 300 to 399 |
| Phase three, confirmatory (stage Y, D-055) | 400 to 449 |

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

## 9. Confirmatory protocol

Analysis: `scripts/confirmatory.py --spec configs/redesign/confirmatory.json`. Runs: `configs/redesign/d1_can_success.json`, `d2_can_precise.json`, `d3_can_fast.json`.

### Settings

| Setting | Frozen policy | Objective | Status of the objective | Budget |
|---|---|---|---|---|
| D1 | Can, 5000 epochs | benchmark success | development used it (B2, B3) | 100,000 steps |
| D2 | Can, 8000 epochs | precise placement | held out: directions, learner and sizes were chosen without it; only full steering is tried first (B5) | 100,000 steps |
| D3 | Can, 8000 epochs | finish within 173 steps (8.65 s) | held out in the same way: only full steering was tried first (B7) | 100,000 steps |

D3 was planned as Square. Full steering did not improve that policy (B4), so by the registered rule Square has no training comparison, and the deadline objective
took its place (D-053, B7). 173 steps is the median successful time of the frozen policy in the 200 episodes of `results/base_success`.

### Methods

| Method | Seeds | Note |
|---|---|---|
| balanced, k = 4 (ours) | 200 to 209 | |
| raw, k = 4 (PSS-style) | 200 to 209 | PSS ranking rule, our learner |
| gripper-only, random, k = 4 | 200 to 204 | controls |
| all 28 directions | 200 to 204 | strongest simple alternative |
| residual actions, size 0.05 | 200 to 204 | size chosen by B6b, evaluated without exploration noise |
| constant noise (golden-ticket-style, small budget) | 200 to 204 | 48 candidates, at most about 100,000 steps |
| frozen policy | all | the score at step 0, on the same episodes |

All learned methods share the learner, its setting (D-051), networks, reward, budget, reset seeds and evaluation episodes. Nothing is tuned per setting
or per method, except one size for the residual baseline. Directions come from 30 source rollouts of each frozen policy (512 states), before any reward is seen.

### Measurements

- Evaluation on the same 100 episodes at the start and after every 25,000 steps.
- **Primary metric:** area under the success curve over the budget (0 to 1); in D2 and D3 under the curve of the objective.
- **Primary comparison:** D = balanced minus raw, paired by seed. Per seed, D is averaged over the settings; the estimate is the mean over the 10 seeds
  with a 95% t interval. H2 is supported if the interval lies above zero, contradicted if it lies below, and unresolved otherwise. The expected half-width
  is about 0.03 (standard deviation 0.072 in B3, three settings).
- Secondary: D for each setting; final success or objective; balanced against all 28, gripper-only, random, residual and constant noise (5 seeds each, intervals,
  no claim of significance); in D2 and D3 the benchmark success; completion time; where failures happen.
- Every run is reported. A run that crashes is resumed or restarted with the same seed, and this is noted. No seeds are added.

### Stage E, after D1

| ID | Question | Runs |
|---|---|---|
| E1 | Does the difference between raw and balanced shrink as k grows (H4)? k = 2 and 8 on D1; C2 predicts a larger difference at 2 and none at 8 | 2 rankings, 2 sizes, seeds 200 to 204 |
| E2 | Do adapted controllers tolerate a wrong object position (10 and 20 mm)? Final controllers of D1, no training | frozen, raw, balanced, full; seeds 200 to 204; 100 episodes each |
| E3 | Which failures does adaptation remove, and how does the behaviour change? Paths and end states of D1 to D3 | from the run records, replays for paths |
| E4 | Final controllers and the frozen policy without random noise, as B8 requires | replays of D1 to D3, all steered and residual methods and seeds |

Predictions: H2 supported (55%); D positive in D1 (65%), D2 (65%) and D3 (60%); random is lowest among the k = 4 interfaces in every setting where full steering
improves (80%); balanced is within 0.05 AUC of all 28 directions (70%); the raw-balanced difference at k = 8 is within 0.03 (65%); constant noise ends at or above balanced steering in D1 (50%), D2 (35%) and D3 (35%).

Known limits of this design, stated before the runs: all three settings are one task (Can) and two checkpoints of one policy family. Both new objectives mostly ask for different arm
motion, so if the hypothesis is right they favour the balanced ranking more than benchmark success does; each setting is therefore also reported alone.

Cost: 45 runs per setting, about 42 minutes each and four at a time, is about 7.5 hours per setting. Stage E adds about 8 hours.

## 10. Phase three: confirmatory protocol (stage Y)

Version 2.0, frozen 2026-12-25, 10:26 UTC, before any seed from 400 to 449 was used. It follows D-056. Sections 2 to 5 and 9 belong to phase two and are finished.

### Question

How much of a frozen policy's success can be changed through its noise, and can recordings of the frozen policy tell, before any training, which controller will change it and which policy can be improved?

### Policies

- **Held back (14):** Can mh, Can ph, Can U-Net, Square td20, Square mh, Square ph, Square U-Net, Lift e5000, Lift e8000, Lift U-Net, Transport MLP, Transport U-Net, walker2d, half-cheetah. All hypotheses are judged on these alone.
- **Opened in stage X (4):** Can e5000, Can e8000, Square td100, hopper. Their numbers are shown next to the others and marked, and never enter a pass rule.
- **What had been seen of the held-back policies:** frozen success of all of them (X1, seed 300; the two locomotion policies on 40 episodes); half noise on the three Lift policies, Can mh, Can ph, Can U-Net and the two
  locomotion policies; the share of start luck of Square td20 was computed and committed (X3), but I have not read it. The first phase had evaluated Square td20, Lift e5000 and Lift e8000 (38%, and the runs listed in
  `docs/legacy/EXPERIMENTS.md`) and trained once on Lift e5000 with all directions, as a check of its pipeline (24,397 steps, 35 to 38 successes of 50). No judge was fitted to any of the fourteen.

### Runs

| Step | Config | Seeds | Content |
|---|---|---|---|
| Y1 | `configs/phase3/y1_recordings.json` | 400 | Recordings of the frozen policy: 128 starts with 24 noise sequences each (Transport 10, locomotion 32) |
| Y2a | `configs/phase3/y2_law.json`, `scripts/measure.py` | recordings of Y1 | Seven controller families fitted on one half of the starts and scored on the other, both ways. The fitted controllers are saved |
| Y2b | same, `scripts/deploy.py` | 401 | The saved controllers run at 1 and 3 nats, plus the frozen policy and half noise. 400 episodes per cell (Transport 200, locomotion 800) |
| Y3 | `configs/phase3/y3_training.json` | 410, 411 | PPO with all directions and with four balanced ones, 200,000 steps, 400 evaluation episodes before and after, on the eight held-back manipulation policies whose frozen success in X1 lies between 0.05 and 0.9 |

Lift e8000 and Lift U-Net are left out of Y3 because they succeed in more than 93% of episodes, Transport because 200,000 steps are only about 250 of its episodes.
**Y2a finishes and its results are committed before Y2b and Y3 start on a policy**, so the predictions are in the repository before the outcomes exist.

### Hypotheses and pass rules (`scripts/stage_y.py`)

| ID | Hypothesis | Pass rule | Expected |
|---|---|---|---|
| H1 | The start is the smaller part of luck: noise decides most of a frozen policy's successes and failures | The start explains less than half of the variance of success on at least 10 of the 12 manipulation policies | 80% |
| H2 | The efficiency law predicts controllers that were never run | Over all held-back policies and families at 1 nat, predicted and measured gains (in standard deviations of the frozen score) correlate at 0.7 or more, and the slope through zero of measured on predicted lies between 0.6 and 1.4 | 75% |
| H3 | Efficiency, measured before training, tells which policies PPO can improve | Spearman correlation over the eight policies between the measured efficiency (mean of the square roots over the two interfaces) and the gain of PPO is at least 0.643, the one-sided 5% value for eight points | 50% |
| H4 | Choosing a controller by its measured efficiency improves the frozen policy without any training in the loop | At 3 nats the family with the highest efficiency has a mean gain over the 14 policies whose 95% interval (resampling policies) lies above zero | 85% |

Secondary, without a pass rule: the law at 3 nats and for success policies alone; frozen success, room for improvement and start share as rival predictors for H3; half noise against the chosen controller; H5, whether the sign of the
correlation between an episode's noise energy and its outcome tells where half noise helps.

What stage X showed on the opened policies, for comparison: start shares 0.12, 0.13, 0.16 and 0.00; 18 controllers at 1 nat with correlation 0.96, slope 0.90 and an rms error of 0.037 where chance alone gives 0.050, at 3 nats
0.95, 0.70 and 0.115 (X10). At 3 nats the law is therefore expected to promise about a third too much. Half noise beat every controller at 3 nats on both Can policies (+0.33 and +0.17 success), so it is a baseline on every policy, and I expect
it to beat the chosen controller on some held-back policies and to do harm on others.

### Rules

- Every cell is reported. No seeds, episodes or policies are added after a result. A crashed job is run again with the same seed, and this is noted.
- If a hypothesis fails, the paper says so in the abstract or in the first section that uses it.
- The scripts run from a separate git worktree at the commit of this protocol, so later edits cannot change them.

### Addition of 25 December, 22:09 UTC (D-058)

One hypothesis was added before the first run of Y3: **H6**, the efficiency law holds for the 32 controllers trained by PPO in Y3, scaled to one nat (Y4, `configs/phase3/y4_trained.json`, seed 402), with the pass rule of H2. Nothing above was changed.

### Addition of 26 December, 04:34 UTC (D-059)

Two hypotheses about the cost of PPO were added after 14 of the 32 runs of Y3 were known: **H7** (Y5), the cost of the 18 remaining runs follows updates x limit x decisions, the pattern of a random walk; **H8** (Y6), a limit per episode instead of per decision prevents the damage on policies that decide in every simulator step. Rules and what was known are in D-059.

### Addition of 26 December, 12:58 UTC (D-060)

Steering in rounds on nine held-back policies: **H9**, the law predicts every step; **H10**, six rounds gain more than one on the six policies with an efficiency above zero; **H11**, rounds beat PPO with the same number of simulator steps on three policies. Seeds 420 (Y7, Y8) and 412 (Y9). Rules, expectations and what was known are in D-060.

### Addition of 26 December, 22:47 UTC (D-061)

A second seed for the rounds on the first group (Y10, seed 421) and for the long PPO runs (Y11, seed 413). **H12:** the rules of H9 and H10 hold for the second seed alone. Registered after Y7 and before any result of Y9.

### Addition of 28 December, 02:34 UTC (D-069)

The final algorithm is frozen. Its test on the nine held-out policies of Y7 with 1.0 million simulator steps (Y14, seeds 430 to 432, scoring seed 44000) has four hypotheses: **H16**, better than the better of two PPO variants with the same number of steps, averaged over the policies; **H17**, no policy worse than the frozen one, at least seven of nine better; **H18**, the efficiency law predicts the steps; **H19**, the score does not fall again within a run. Rules, expectations and what was known are in D-069, the code of the rules in `scripts/judge_y14.py`.

### Addition of 28 December, 03:05 UTC (D-070, D-071)

**H20** (D-070): the efficiency of the frozen policy and the share of failures that the final algorithm removes have a rank correlation of at least 0.7 over the seven held-out manipulation policies of Y14. **H21** and **H22** (D-071): the final algorithm improves policies that see through a camera, and the efficiency law predicts its steps there (Y15, seeds 440 to 442, scoring seed 45000). H14 and H15 are withdrawn before any run.

### Addition of 28 December, 03:57 UTC (D-073)

In Y14 and Y15, "1.0 million simulator steps" is a strict limit for the controller that is compared: ours is the one chosen at the last iteration boundary before the limit. The controller at the end of a run (up to 1.13 million steps) is scored too and reported as secondary.

### Addition of 28 December, 18:21 UTC (D-075)

The final algorithm is now version 5, with a critic trained by temporal differences. Its test (Y16) covers all 14 held-out policies with 1.0 million simulator steps, seeds 450 to 452, scoring seed 46000. **H23**, better than the better of two PPO variants with the same number of steps, averaged over the policies; **H24**, no policy worse than the frozen one and at least ten of 14 better; **H25**, the efficiency law predicts the steps (correlation at least 0.6, slope 0.6 to 1.4); **H26**, stable on at least twelve of 14; **H27**, the efficiency of the frozen policy ranks the manipulation policies by the share of failures removed (rank correlation at least 0.503). Nine of the 14 policies had been used with earlier versions, five had not. Rules, expectations and what was known are in D-075. Y15 uses version 5 as well. Y14 is completed with version 4.

**H28** (D-077, 28 December, registered after most of seed 450 and before seeds 451 and 452): over the steps of at most 30 nats with these two seeds, predicted and measured gains correlate at 0.6 or more, with a slope between 0.6 and 1.4.

**H29** (D-078, 30 December, before any run of Y17): with fixed steps of 12 nats, at least eight of the 14 held-out policies have more undone iterations than with the efficiency rule, and none has fewer.

**H30** (D-078): the score averaged over the whole run, in standard deviations of the frozen policy's outcome, is higher with the efficiency rule than with fixed steps of 12 nats (95% interval over the policies above zero).
