# Research plan

Version 0.2, 2026-12-22. **Provisional.** Version 0.1 asked whether steering directions should depend on the task phase; B1
answered that mostly negatively and pointed to the gripper instead (D-049). Version 1.0 will be the registered confirmatory
protocol (stage C). Changes are recorded in `DECISIONS.md`.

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
