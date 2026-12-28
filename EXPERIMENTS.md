# Experiment register

Redesigned project, from 2026-12-22. The first phase's register is `docs/legacy/EXPERIMENTS.md`.

A row is added when an experiment is registered, before it runs. Status: `registered`, `running`, `completed`, `failed`,
`excluded`. Failed and excluded runs keep their rows and a reason.

| ID | Question | Config | Registered at | Seeds | Status | Result file | Reading |
|---|---|---|---|---|---|---|---|
| A1 | Do the released policies reproduce the first phase's base success? | `scripts/eval_base.py`, 200 episodes, reset seeds 10000 to 10199 | audit, run before this register was opened | none (no training) | completed | `results/base_success/result.json` | Yes: 95, 151, 98 of 200 against 96, 149, 97 |
| B1-can | Do the influential noise directions differ between phases? Can e5000 | `configs/redesign/b1_can.json` | 3a3f92a | 100 (rollouts) | completed | `results/b1_can/result.json` | No cell passes; gains at most 0.008 |
| B1-square | The same, Square td100 | `configs/redesign/b1_square.json` | 3a3f92a | 100 (rollouts) | completed | `results/b1_square/result.json` | Passes in transport only (k = 1, 2, 4). Explained by the gripper channel, see D-049 |
| B1-can-e8000 | The same, second Can checkpoint | `configs/redesign/b1_can_e8000.json` | 3a3f92a | 100 (rollouts) | completed | `results/b1_can_e8000/result.json` | No cell passes |
| C1 | Do response-ranked directions control the gripper or the arm? Can e5000, Can e8000, Square td100 | `configs/redesign/c1_*.json` | 6ace95e | 101 (rollouts) | completed | `results/c1_*/result.json` | All three predictions hold on all three policies. Gripper share of the raw response 0.98, 0.97, 0.97 |
| B2 | Which learner settings let **full** 28-direction steering improve Can e5000 in 100,000 steps? | `configs/redesign/b2_can_learner.json` | 6ace95e | 100, 101 | done, G2 failed | `results/b2_can_learner/table.json` | Every setting ended below the frozen policy |
| B2b | Only if B2 fails (D-050): does the first phase's PPO learner improve **full** steering on Can e5000 in 100,000 steps? | `configs/redesign/b2b_can_ppo.json` | 8bc96ef | 100, 101 | done, G2 passed | `results/b2b_can_ppo/table.json` | Yes: 0.46 to 0.65 with KL 0.01 and 1,024 decisions per update |
| B3 | At k = 4 on Can e5000, which directions adapt the policy fastest: raw, balanced, gripper, random, or all 28? | `configs/redesign/b3_can_interfaces.json` | f31be4e | 100, 101, 102 | completed | `results/b3_can_interfaces/table.json` | Development result: balanced above raw by 0.031 AUC on average, but not in every seed. Balanced and all 28 end highest, random does not learn |
| B4 | Does **full** steering improve the Square policy within 200,000 steps, so that a comparison of directions there is informative? | `configs/redesign/b4_square_full.json` | ace53ce | 100, 101 | completed | `results/b4_square_full/table.json` | No: 0.54 at the start, 0.48 after 100,000 steps, 0.43 after 200,000. Square is left out of the training comparison |
| B5 | Does **full** steering improve a new objective, placing the can near the centre of its bin, with the stronger Can policy? | `configs/redesign/b5_can_precise_full.json` | ace53ce | 100, 101 | completed | `results/b5_can_precise_full/table.json` | Yes: the objective rises from 0.40 to 0.68, benchmark success from 0.76 to 0.83. Setting D2 stays |
| B6 | Which correction size suits the residual-action baseline, and does the constant-noise baseline run as intended? Can e5000 | `configs/redesign/b6_can_residual.json` | ace53ce | 100, 101 | completed | `results/b6_can_residual/table.json` | No size improved the policy when evaluated with its exploration noise (0.05 is least harmful; see B6b). Constant noise reached 0.69 on average, about level with full steering |
| B6b | The same choice of correction size, with the residual controller evaluated without its exploration noise. Can e5000 | `configs/redesign/b6b_can_residual_mean.json` | 4dbca64 | 100, 101 | completed | `results/b6b_can_residual_mean/table.json` | No size improves the policy in 100,000 steps (0.46 at the start, 0.39 to 0.41 at the end). Size 0.05 by the tie rule |
| B7 | Does **full** steering improve a second new objective, finishing before a deadline, with the stronger Can policy? | `configs/redesign/b7_can_fast_full.json` | 4dbca64 | 100, 101 | completed | `results/b7_can_fast_full/table.json` | Yes: the objective rises from 0.34 to 0.51, benchmark success stays (0.82, 0.80). It becomes setting D3 |
| B8 | How much of the gain comes from removing the random part of the noise? Finished B3 controllers and the frozen policy, evaluated with and without it | `configs/redesign/b8_noise_free.json` | 954d254 | 100 to 102 | completed | `results/b8_noise_free/` | None of it. Without noise every controller and the frozen policy fail almost always (0.01 to 0.07): the robot stops at the can with the gripper open |
| C2 | In physical units, what does a typical learned shift do inside each set of directions? Three policies, no training | `configs/redesign/c2_shift_effect.json` | 4ce176e | 102 | completed | `results/c2_shift_effect/result.json` | Balanced directions move the hand 1.7 to 4.2 times as far. They flip the gripper much less often on Square, but nearly as often as raw ones on Can |
| C3 | Which part of its random noise does the frozen policy need to grasp and succeed? Three policies, no training | `configs/redesign/c3_noise_parts.json` | 57e95a5 | 103 | completed | `results/c3_noise_parts/table.json` | Without noise all three policies do much worse. Noise in any four directions restores most of it on Can, random ones included. Without the noise in the balanced directions both Can policies do better than with all noise. "Lifted" is not valid for Square, see C3b |
| C3b | Repeat of two Square cases of C3 (all noise, none) with a corrected measure of "lifted" | `configs/redesign/c3b_square_lift.json` | 75a256e | 103 | completed | `results/c3b_square_lift/table.json` | Square lifts the nut in 82.5% of episodes with all noise and in 52.5% without noise. The prediction of fewer than 20% failed |
| C4 | Does the frozen policy get better, without training, when the noise inside four chosen directions is removed? Three policies, fresh episodes | `configs/redesign/c4_noise_removed.json` | 2cc3cb0 | 104 | completed | `results/c4_noise_removed/table.json` | Yes on Can (+20 and +14.5 points), not on Square. Removing four random directions also helps on Can (+12 and +10), so a part of the gain is general. Removing raw or gripper-only directions is worse than removing random ones on all three policies |
| C4b | Do finished controllers (B3) get better when the noise inside the directions they steer is removed at evaluation? | `configs/redesign/c4b_own_noise_removed.json` | 2cc3cb0 | 100 to 102 | completed | `results/c4b_acting_without_own_noise/table.json` | Yes for balanced (0.64 to 0.85), no for raw (0.58 to 0.11) and gripper-only (0.61 to 0.32); random does not change. The raw controllers then stop at the can with the gripper open |
| E5 | The same comparison for the final controllers of D1 to D3, and the frozen policy without the same noise. Added after C3 | `configs/redesign/e5_d*_own_noise_removed.json`, `e5_d*_frozen_noise_removed.json`, `e5_acting_without_own_noise.json` | f3603cd | 200 to 204 | completed | `results/e5_acting_without_own_noise/table.json`, `results/e5_failures/table.json` | Balanced gains without its own noise, raw collapses in D1 and D3; see "Outcome of E5" |
| C5 | Is it enough to scale all of the noise down? Frozen policies, five noise scales, fresh episodes. Added after the Can cases of C4 | `configs/redesign/c5_noise_scale.json` | 867cae9 | 105 | done | `results/c5_noise_scale/table.json` | All three predictions failed. Can e5000 47.0 to 67.5 at scale 0.5; Can e8000 84.5 to 90.0; Square 51.0 to 57.0 at 0.75 (interval includes 0). Published before us by DS-GRPO |
| E6 | The scale chosen in C5, applied to the frozen policy and to the final balanced and raw controllers of D1 to D3 | `configs/redesign/e6_d1_noise_scaled.json`, `e6_d2_noise_scaled.json`, `e6_d3_noise_scaled.json` | rule: 867cae9 | 200 to 204 | completed | `results/e6_d*_noise_scaled/table.json` | Halving the noise alone takes the frozen policy to 0.72 in D1; in D2 and D3 it does almost nothing and balanced controllers lead by 34 points |
| D1 | Main comparison, Can e5000, benchmark success: balanced, raw, gripper-only and random directions (k = 4), all 28, residual actions, constant noise | `configs/redesign/d1_can_success.json` | 3f7ba8d | 200 to 209 | completed | `results/d1_can_success/` | Balanced beats raw by 0.034 AUC [0.011, 0.056]; final success 0.68 against 0.57, frozen 0.45 |
| D2 | The same, Can e8000, precise placement | `configs/redesign/d2_can_precise.json` | 3f7ba8d | 200 to 209 | completed | `results/d2_can_precise/` | Balanced beats raw by 0.114 AUC [0.068, 0.160]; final objective 0.68 against 0.44, frozen 0.41 |
| D3 | The same, Can e8000, finish within 173 steps | `configs/redesign/d3_can_fast.json` | 3f7ba8d | 200 to 209 | completed | `results/d3_can_fast/` | Balanced beats raw by 0.091 AUC [0.066, 0.117]; final objective 0.54 against 0.38, frozen 0.34 |
| E1 | Raw against balanced with k = 2 and k = 8, setting D1 | `configs/redesign/e1_number_of_directions.json` | 3f7ba8d | 200 to 204 | completed 2026-12-24 | `results/e1_number_of_directions/` | Difference in AUC +0.061, +0.033, -0.003 for k = 2, 4, 8: shrinks as predicted, no single interval excludes zero |
| E2 | Final D1 controllers with an error of 10 or 20 mm in the observed object position | `configs/redesign/e2_object_error.json` | 3f7ba8d | 200 to 204 | completed 2026-12-24 | `results/e2_object_error/` | An error of 20 mm costs every controller 18 to 27 points; at both sizes every trained controller stays above the frozen policy |
| E3 | Which failures does adaptation remove? Final controllers of D1 to D3, replayed to record paths | `configs/redesign/e3_d1_paths.json`, `e3_d2_paths.json`, `e3_d3_paths.json`, `e3_failures.json` | 30fafc4 | 200 to 204 | completed | `results/e3_failures/table.json` | The three predictions held. In D1 training mostly turns episodes without a lift into successes, for raw as for balanced; in D2 and D3 balanced turns *missed* episodes into *met* ones and raw hardly does. |
| E4 | Final controllers of D1 to D3 and the frozen policy without random noise | `configs/redesign/e4_d1_noise_free.json`, `e4_d2_noise_free.json`, `e4_d3_noise_free.json` | 30fafc4 | 200 to 209 | completed | `results/e4_*/` | Without any noise every method does worse on average, in all three settings. One balanced controller of ten still reaches 0.54 in D1, so the prediction "all below 0.15" failed as worded |

## Registration notes

### B1 (2026-12-22, before any response was computed)

- Rollouts of B1-can and B1-square were collected first (60 episodes each). The phase thresholds were drafted from the task
  constants and then checked against positions, heights and gripper distances in the even (fit) episodes only. No threshold was
  changed after that check.
- Rule, unchanged from `RESEARCH_PLAN.md`: G1 passes if, at some k <= 8 and in some phase, the phase basis keeps at least 0.10 more of
  the held-out response than the stronger global basis, with a 95% episode-bootstrap interval above zero. B1-can and B1-square
  decide the gate. B1-can-e8000 only shows whether the reading depends on the checkpoint.
- The gate looks at up to 32 cells, so one passing cell is weak evidence. The size of the gains across k and phases will be reported
  in full, together with the split-half control ("half").
- Prediction: at k = 8 no phase gains more than 0.02. At k = 1 or 2 at least one contact phase (grasp or place) passes on at
  least one task.

**B1 outcome.** G1 passed by its rule, on Square's transport phase only. Both parts of the prediction were wrong. An exploratory
check of the same rollouts traced the result to the gripper channel (D-049), so the phase idea is not pursued as the main method.

### C1 (2026-12-22, before its analysis; 40 fresh episodes per policy, seed 101)

- Purpose: repeat the exploratory finding of D-049 on new episodes with the published recipe (64 states, forward differences,
  step 0.05), over 20 independent probe sets.
- Predictions, each for all three policies: (1) the gripper channel holds at least 70% of the raw response; (2) at k = 4 the raw basis
  keeps at least 0.10 less of the arm response than the balanced basis (mean over probe sets); (3) raw bases repeat less
  well across probe sets than balanced bases at k = 4.
- Reading: if (1) or (2) fails on two of the three policies, the finding is reported as not general and the training comparison is
  reconsidered.

**C1 outcome.** Mean over 20 probe sets, k = 4:

| Policy | Gripper share of raw response | Arm motion kept, raw / balanced | Overlap between probe sets, raw / balanced |
|---|---|---|---|
| Can e5000 | 0.981 | 0.53 / 0.72 | 0.71 / 0.95 |
| Can e8000 | 0.974 | 0.45 / 0.73 | 0.69 / 0.97 |
| Square td100 | 0.975 | 0.48 / 0.63 | 0.70 / 0.87 |

At k = 8, the setting used in the PSS paper, the arm motion kept differs less: 0.80 / 0.87, 0.82 / 0.89, 0.76 / 0.80.

### B2 (2026-12-22, before any training run on a robot task)

- Four settings: discount 0.99 or 0.9975 per environment step (0.9975 is about 0.99 per four-step chunk, the DSRL value) and target
  entropy 0 (DSRL) or -0.5 per dimension. Reward: -1 per step until success. Two seeds each, 100,000 steps, 5 updates per decision.
- The setting with the highest mean success AUC is used for **all** interfaces afterwards. Ties within 0.02 go to the DSRL value.
- Gate G2, unchanged: full steering must gain at least 15 points of success on Can. If no setting reaches it by 100,000 steps, the best
  setting may be continued once to 200,000 steps with new run names. If it still fails, the learner is redesigned.

Result of B2 (2026-12-22): **gate G2 failed.** Success over 100 final episodes against 50 starting episodes, seeds 100 / 101:

| Setting | AUC | Start | Final | Mean change |
|---|---|---|---|---|
| discount 0.99, entropy 0 | 0.289 | 0.60 / 0.38 | 0.27 / 0.33 | -0.19 |
| discount 0.99, entropy -0.5 | 0.215 | 0.60 / 0.38 | 0.13 / 0.10 | -0.38 |
| discount 0.9975, entropy 0 | 0.273 | 0.60 / 0.38 | 0.45 / 0.19 | -0.17 |
| discount 0.9975, entropy -0.5 | 0.168 | 0.60 / 0.38 | 0.22 / 0.15 | -0.31 |

All settings ended below the start on average, so by D-050 the optional 200,000-step continuation is skipped and B2b runs.

### B2b (2026-12-22, after seed 100 of B2, before any PPO run in this container)

Run only if B2 fails as described in D-050.

- Full 28-direction steering with mean-shift PPO on Can e5000. Four settings: change per update (KL) 0.01 or 0.03, and 2,048 or 1,024
  decisions per update. Everything else as in `configs/rl/default.yaml`, except at most 40 actor epochs per update so that the
  KL target can be reached. Reward: 1 on success, discount 0.99 per step (the first phase's values). Seeds 100 and 101, 100,000 steps.
- Evaluation on the same 100 episodes at 0, 25,000, 50,000, 75,000 and 100,000 steps.
- Selection: highest mean success AUC. Ties within 0.02 go to the first phase's setting (0.01; 2,048).
- Gate G2: for the selected setting, final minus starting success, averaged over the two seeds, is at least 0.15. If not, the selected
  setting is run once with 200,000 steps under new names. If that fails too, the training comparison is reconsidered.
- Prediction: the first phase's setting gains 0.10 to 0.25. The larger KL learns faster (higher AUC) with moderate confidence. No prediction
  for the number of decisions.

Result of B2b (2026-12-22): **gate G2 passed.** Success over the same 100 episodes, seeds 100 / 101 (start 0.50 / 0.42 in every row):

| Setting | AUC | Final | Mean change |
|---|---|---|---|
| KL 0.01, 2,048 decisions (first phase) | 0.521 | 0.65 / 0.45 | +0.09 |
| **KL 0.01, 1,024 decisions (selected)** | 0.549 | 0.64 / 0.66 | +0.19 |
| KL 0.03, 2,048 decisions | 0.476 | 0.58 / 0.55 | +0.11 |
| KL 0.03, 1,024 decisions | 0.510 | 0.56 / 0.50 | +0.07 |

- The selected setting leads by 0.029, more than the registered tie margin of 0.02. Its gain of 0.19 is the best of four settings on two
  seeds, so it is probably somewhat too high.
- Both predictions missed. The first phase's setting gained 0.09, just under the predicted 0.10 to 0.25. The larger KL gave a **lower**
  AUC in both comparisons.
- Every run ended above its start, and the KL target was met in every update (mean 0.010 and 0.030).

### B3 (2026-12-22, before any training run with fewer than 28 directions in the redesign)

- Can e5000, reward 1 on success, the PPO setting selected in B2b, 100,000 steps, evaluation on the same 100 episodes every 25,000 steps.
  Four interfaces with k = 4 (raw, balanced, gripper, random) from `results/can_v1/interfaces.json`, and full steering. Seeds 100 to 102.
- The arm-only ranking is left out: at k = 4 it spans the same directions as the balanced one (overlap above 0.99 on Can and Square).
  Balanced steering is therefore arm steering here. Raw and gripper-only overlap by 0.86, raw and balanced by 0.27.
- `full` with seeds 100 and 101 repeats two B2b runs exactly. They must give identical results; this checks reproducibility. Those two
  seeds were also used to select the setting, which slightly favours `full`.
- Main reading: D = success AUC of balanced minus raw, paired by seed. This is a development experiment with three seeds, so it is not
  evidence for the paper's claim. It fixes the design of the confirmatory experiment as follows:
  1. All four k = 4 interfaces and `full` stay in the confirmatory experiment, whatever their results here.
  2. If mean D is at least +0.02, H2 is registered as written (balanced better). If mean D is at most -0.02, the opposite is registered
     (raw better, because grasp timing matters). In between, the confirmatory question is registered without a direction.
  3. If no k = 4 interface gains at least 0.10 (final minus start, mean over seeds), the confirmatory budget is raised to 200,000 steps.
  4. The number of confirmatory seeds is chosen from the seed-to-seed spread of D so that the expected 95% interval is about 0.04 to
     either side, with at least 5 and at most 10 seeds.
- Predictions: balanced beats raw by 0.02 to 0.06 (low confidence, 55%). Gripper is within 0.04 of raw (60%). Random is
  the lowest of the four (65%). Reason for the low confidence: near the bin the gripper command flips between decisions even
  where its local response is tiny (`results/c1_can/episode.json`), so the balanced ranking may leave out noise that matters.

Result of B3 (2026-12-22, 19:40 UTC). All 15 runs finished. The matrix was stopped once by a two-hour limit and resumed from its checkpoints.
Success on the same 100 episodes; seeds 100 / 101 / 102; start 0.50 / 0.42 / 0.43 in every row:

| Directions | AUC | Mean AUC minus raw | Final | Mean gain |
|---|---|---|---|---|
| raw, k = 4 | 0.586 / 0.480 / 0.509 | | 0.61 / 0.54 / 0.58 | +0.13 |
| balanced, k = 4 | 0.538 / 0.572 / 0.559 | +0.031 | 0.61 / 0.67 / 0.65 | +0.19 |
| gripper-only, k = 4 | 0.581 / 0.564 / 0.511 | +0.027 | 0.61 / 0.64 / 0.57 | +0.16 |
| random, k = 4 | 0.488 / 0.421 / 0.431 | -0.079 | 0.53 / 0.44 / 0.43 | +0.02 |
| all 28 | 0.583 / 0.515 / 0.505 | +0.009 | 0.64 / 0.66 / 0.65 | +0.20 |

- The two repeated runs (`full`, seeds 100 and 101) equal B2b in every recorded number except wall time.
- All three predictions held: balanced minus raw is +0.031, gripper is within 0.04 of raw, random is lowest.
- This is weak evidence: balanced was *below* raw with seed 100 (-0.048) and above it with the other two (+0.093, +0.050).
- Consequences, applied as registered: (1) all five stay. (2) Mean D is at least 0.02, so H2 is registered as written: balanced better.
  (3) Four of the five gain at least 0.10, so 100,000 steps are kept on this policy. (4) D has a standard deviation of 0.072 over seeds. An interval of 0.04 to
  either side would need about 15 seeds, more than the registered maximum, so the comparison of balanced with raw gets **10 seeds**, with an expected
  interval of about 0.05 to either side. An effect of 0.03 may therefore stay unresolved on a single task.

### B4, B5 and B6 (2026-12-22, 18:29 UTC, while B3 is running; eight of its 15 runs were finished and seen)

These runs settle where a comparison of directions can say anything. They use full steering or other baselines only, so none of them
can favour raw or balanced directions. The learner setting is the one selected in B2b, with no tuning per task.

**B4, Square, benchmark success.** Full steering, 200,000 steps, evaluation on the same 100 episodes every 25,000 steps.
- Rule, on the gain over the starting success (mean of two seeds): at least 0.10 at 100,000 steps, Square enters the confirmatory
  experiment with 100,000 steps; otherwise at least 0.10 at 200,000 steps, it enters with 200,000 steps; otherwise the training comparison
  uses the two Can policies only, and B4 is reported as a task on which this learner did not improve the policy.
- Prediction: gain below 0.10 at 100,000 steps (80%). Gain of at least 0.10 at 200,000 steps (40%). The first phase saw no gain in 100,000.

**B5, Can e8000, precise placement.** Reward 1 if the can is inside the middle half of its bin compartment at the moment the simulator first reports
success, else 0. The limits are about 5 cm by 6 cm to either side of the centre. The episode ends at the first success either way.
- Why this objective: in rollouts of the frozen policy (`results/c1_can_e8000` and B1 episodes) it was met in 30 to 38% of the episodes, against
  about 80% for the benchmark success, so there is room to improve and the frozen policy already reaches it sometimes. The policy was never
  trained for it, and the directions were ranked without it.
- Rule: a gain of at least 0.10 in the objective after 100,000 steps (mean of two seeds) puts it into the confirmatory experiment. Otherwise the
  objective is replaced once, by finishing within the frozen policy's median successful time, under the same rule.
- Prediction: passes (65%). Benchmark success stays within 0.10 of its start (70%).

**B6, baselines on Can e5000, benchmark success.** Residual actions with correction size 0.05, 0.1 and 0.2 in normalised action units; the size with the
highest mean success AUC is used from then on, ties within 0.02 go to 0.1. This is about as much tuning as full steering had (four settings).
The constant-noise search has no setting to tune; 48 candidates, sequential halving, at most 100,000 robot steps.
- Prediction: the best residual size gains less than full steering (0.19) after 100,000 steps (65%). Constant noise ends between the
  frozen policy and full steering (60%).

**B4 outcome.** Seeds 100 / 101: start 0.58 / 0.50, after 100,000 steps 0.48 / 0.47 (mean gain -0.07), after 200,000 steps 0.38 / 0.47 (mean gain -0.12).
By the rule Square stays out of the training comparison and is reported as a task on which this learner did not improve the policy. Both predictions
held (the second gave a gain a 40% chance). The reason is not established. C2 offers one candidate: a shift of the same size changes this policy's actions about
half as much as on Can (gripper flips 2.3% against 5 to 6%, hand 4.5 mm against 7 to 8 mm, all directions).

**B5 outcome.** Objective, seeds 100 / 101: 0.34 / 0.45 at the start, 0.69 / 0.67 after 100,000 steps (mean gain 0.29). Benchmark success 0.81 / 0.70 at the start,
0.84 / 0.81 at the end. Passed, both predictions held. D2 stays as planned.

### B6b and B7 (2026-12-22, 21:46 UTC; B4 and B5 finished, B6 half finished: its seed-100 runs were seen, except the end of size 0.2)

**B6b, a fairer evaluation of the residual baseline.** In B6 the residual controller is evaluated with the noise it explores with, so its untrained score is
0.41, 0.31 and 0.11 for sizes 0.05, 0.1 and 0.2, where the frozen policy scores 0.50. Steering has no such cost, because its exploration noise is the
policy's own noise. Residual policies are normally evaluated without exploration noise, so B6 treats this baseline unfairly. This was a design mistake
of B6, not a result. B6 is finished and reported as registered, but it no longer sets the size.
- Change: during evaluation the correction is its mean, `scale * mu(s)`. At step 0 this is exactly the frozen policy, on the same episodes and noise as every other method.
  Training is unchanged.
- Sizes 0.025, 0.05 and 0.1. Size 0.2 is replaced by 0.025, because with 0.2 only 15% of the training episodes succeed.
- Rule: the size with the highest mean success AUC, ties within 0.02 go to 0.05, the middle one. It is used in all confirmatory settings.
- Prediction: the best size gains less than full steering's 0.19 after 100,000 steps (60%).

**B6b outcome.** Means of two seeds; the untrained score is exactly that of the frozen policy (0.50 and 0.42), as intended.

| Size | Start | After 100,000 steps | Success AUC |
|---|---|---|---|
| 0.025 | 0.46 | 0.405 | 0.408 |
| 0.05 | 0.46 | 0.390 | 0.409 |
| 0.1 | 0.46 | 0.395 | 0.420 |

All three lie within 0.02, so 0.05 is used. The prediction held. Residual actions learn nothing useful in this budget with this learner. That is no statement about
residual reinforcement learning at its usual scale of millions of steps.

**B7, a second new objective.** Reward 1 if the can is placed (benchmark success) within 173 steps, which is 8.65 s at 20 Hz, else 0. 173 is the median successful time of the
frozen Can e8000 policy in the 200 episodes of `results/base_success`, so it meets the deadline in 38.5% of the episodes.
- Why: Square drops out, so only two settings would be left. A third one narrows the interval of the primary comparison (plan, section 9) and tests a different kind of
  change, speed instead of position. This objective was already named in the B5 rule as the replacement. Decided before any confirmatory seed was used (D-053).
- Rule, the same as for B5: a gain of at least 0.10 in the objective after 100,000 steps (mean of two seeds) makes it setting D3. Otherwise there are two settings.
- Prediction: passes (60%). Benchmark success stays within 0.10 of its start (65%).

**B6 outcome.** Means of seeds 100 and 101 (frozen policy 0.46, full steering 0.65 after 100,000 steps):

| Baseline | Untrained, with exploration noise | After 100,000 steps | Success AUC |
|---|---|---|---|
| Residual 0.05 | 0.42 | 0.37 | 0.366 |
| Residual 0.1 | 0.34 | 0.28 | 0.308 |
| Residual 0.2 | 0.15 | 0.14 | 0.146 |
| Constant noise | - | 0.58 and 0.79, mean 0.69 | - |

- The rule selects 0.05. B6b replaces this choice, for the reason given in its note.
- The residual prediction held (no size gained). The constant-noise prediction **failed**: it ended slightly above full steering, not between the two.
- One residual run (0.2, seed 100) stopped at a resume, because another run was writing the shared basis file at that moment. It was resumed from its checkpoint
  with unchanged code and finished. The file is now written in one step.

**B7 outcome.** Objective, seeds 100 / 101: 0.32 / 0.35 at the start, 0.44 / 0.57 after 100,000 steps (mean gain 0.17). Benchmark success 0.78 / 0.85 at the start,
0.73 / 0.87 at the end. The median time of a successful episode fell from 176 / 178 to 161 / 162 steps. Passed, so it becomes D3. Both predictions held.

### Log of the final runs D1 to D3

Interruptions are noted here, as the plan requires. None of them depended on a result.

- 2026-12-23, 02:17 UTC: the container restarted. Six D1 runs of seed 200 were finished. The runs in progress had no checkpoint yet (balanced and raw, seed 201; constant noise, seed 200) and were
  started again from step 0 with the same seeds. The C3 case in progress was also repeated from its start.
- 2026-12-23, about 04:18, 06:18, 08:18, 10:18, 12:18, 14:18 and 16:18 UTC: this environment ends every background command after two hours. The driver was started again each time with the same command. Runs with a
  checkpoint (saved every 10,000 steps) continued from it, exactly; the starting point of each is in the run's `resumes.jsonl`. Runs without one, and constant-noise searches, which keep no checkpoint, began again from
  step 0 with the same seed. From 14:19 UTC on the driver uses four processes instead of three; this changes the wall-clock time of a run, not its result. Further stops of this kind are not listed one by one.

### Outcome of D1 to D3 (all 135 runs finished 2026-12-24, 05:23 UTC; analysed once, at 05:24 UTC)

**Primary comparison: balanced minus raw = +0.080 AUC, 95% interval [0.064, 0.095], 10 seeds. H2 is supported.** The difference averaged over the settings is positive for every seed (0.051 to 0.115).
Script: `scripts/confirmatory.py`, output `results/confirmatory/analysis.json`. A second script written from scratch, which starts from the outcomes of the single episodes, gave the same numbers.

| | D1 benchmark success | | D2 precise placement | | D3 within 173 steps | |
|---|---|---|---|---|---|---|
| Method | AUC | end | AUC | end | AUC | end |
| Balanced, k = 4 (10 seeds) | 0.583 | 0.678 | 0.538 | 0.675 | 0.461 | 0.536 |
| Raw, k = 4 (10 seeds) | 0.549 | 0.571 | 0.424 | 0.444 | 0.370 | 0.380 |
| Gripper-only, k = 4 | 0.547 | 0.598 | 0.448 | 0.460 | 0.370 | 0.368 |
| Random, k = 4 | 0.434 | 0.428 | 0.408 | 0.436 | 0.346 | 0.372 |
| All 28 directions | 0.559 | 0.628 | 0.517 | 0.596 | 0.414 | 0.498 |
| Residual actions | 0.449 | 0.476 | 0.437 | 0.438 | 0.370 | 0.374 |
| Constant noise | - | 0.278 | - | 0.256 | - | 0.336 |

Methods without a note have five seeds. The means of balanced and raw over the same five seeds are within 0.016 AUC of those above.

Predictions (`RESEARCH_PLAN.md`, section 9):

- H2 supported (55%): **held**.
- Balanced minus raw positive in D1 (65%), D2 (65%) and D3 (60%): **held** in all three, each interval above zero.
- Random lowest among the k = 4 interfaces in every setting (80%): **held**, but in D2 and D3 only by 0.016 and 0.024 AUC. There raw and gripper-only learn little more than random.
- Balanced within 0.05 AUC of all 28 directions (70%): held in D1 (+0.019) and D2 (+0.016). **Failed in D3**, where balanced is better by 0.062 [0.009, 0.115].
- Constant noise at or above balanced at the end (D1 50%, D2 35%, D3 35%): **did not happen** in any setting.
- H3 (no probability was registered): raw and gripper-only steering do not differ clearly. Raw minus gripper-only over the same five seeds: -0.003 [-0.045, 0.039], -0.021 [-0.056, 0.015] and
  -0.000 [-0.026, 0.025] AUC. This agrees with H3. The average over the settings (-0.008 [-0.027, 0.011]) was computed afterwards.

Read with care:

- Benchmark success is not improved everywhere. With balanced directions it rises in D1 (+0.228) and D2 (+0.053) and falls in D3 by 0.040 [-0.082, +0.002]: the controller trades some reliability for speed.
- Balanced against gripper-only in D1 is not resolved (+0.030 [-0.017, +0.078], five seeds).
- Constant noise was far worse than in B6 (0.58 and 0.79 there, 0.12 to 0.47 in D1), with the same code. The search is short: at this budget it stops with three to six candidates left after 12 to 16 episodes each,
  and the winner scores lower on fresh episodes in 13 of the 15 searches. The two development seeds were lucky. The original paper uses far larger searches, so this says nothing about the method at its own budget.
- Checks: at step 0 all learned methods of a seed have identical episode outcomes; all runs used the same `reframe/` source files (the residual runs load one more module); no run crashed. The run D2 raw, seed 200, is marked "dirty"
  because an unrelated new script had not been committed yet.

### Outcome of E1 (all 20 runs finished 2026-12-24, about 09:18 UTC; analysed at 09:23 UTC)

Setting D1, seeds 200 to 204; k = 4 is taken from D1 with the same seeds. Script `scripts/number_of_directions.py`, output `results/e1_number_of_directions/table.json`. Intervals are 95% t intervals.

| k | Balanced AUC | Raw AUC | Difference in AUC | Balanced end | Raw end | Difference at the end |
|---|---|---|---|---|---|---|
| 2 | 0.592 | 0.531 | +0.061 [-0.026, 0.149] | 0.730 | 0.562 | +0.168 [0.064, 0.272] |
| 4 | 0.578 | 0.545 | +0.033 [-0.010, 0.076] | 0.660 | 0.552 | +0.108 [0.012, 0.204] |
| 8 | 0.577 | 0.580 | -0.003 [-0.061, 0.055] | 0.636 | 0.646 | -0.010 [-0.144, 0.124] |

- Prediction, difference at k = 8 within 0.03 (65%): **held** (-0.003).
- H4, the difference shrinks as k grows: the **means follow the prediction**, but with five seeds no single AUC interval excludes zero. The difference at k = 2 minus the difference at k = 8 is
  +0.065 [-0.010, 0.139]; this number was not registered. H4 is supported in direction, not established.
- The raw ranking improves with more directions; the balanced one does not need more than two here. Two balanced directions end at 0.73, the highest mean in D1, but this was not a planned comparison.
- Checks: the numbers were recomputed from the outcomes of the single episodes; at step 0 every run has the same episode outcomes as D1 with the same seed.

### Outcome of E2 (all 40 replays finished 2026-12-24; analysed at 11:03 UTC)

The D1 controllers of seeds 200 to 204 act on a wrong object position: one horizontal offset per episode, of fixed length and random direction. Same 100 episodes as in training evaluation. Script `scripts/replay_table.py`,
output `results/e2_object_error/table.json`. Success, with 95% t intervals over five seeds for the differences:

| | no error | 10 mm | 20 mm | change at 20 mm | minus frozen at 10 mm | minus frozen at 20 mm |
|---|---|---|---|---|---|---|
| Frozen policy | 0.442 | 0.366 | 0.258 | -0.184 [-0.219, -0.149] | | |
| Balanced, k = 4 | 0.660 | 0.560 | 0.388 | -0.272 [-0.358, -0.186] | +0.194 [0.121, 0.267] | +0.130 [0.077, 0.183] |
| Raw, k = 4 | 0.552 | 0.488 | 0.308 | -0.244 [-0.293, -0.195] | +0.122 [0.063, 0.181] | +0.050 [0.008, 0.092] |
| All 28 directions | 0.628 | 0.532 | 0.388 | -0.240 [-0.347, -0.133] | +0.166 [0.025, 0.307] | +0.130 [0.090, 0.170] |

- Prediction, 20 mm costs every controller and the frozen policy at least 0.10 (70%): **held**.
- Prediction, at 10 mm balanced still beats the frozen policy (75%): **held**.
- Not registered: balanced minus raw is +0.072 [-0.056, 0.200] at 10 mm and +0.080 [0.030, 0.130] at 20 mm.
- Training does not make the policy more robust. The controllers lose at least as many points as the frozen policy at 20 mm; they stay ahead because they start higher.

### Outcome of E3 (all 75 replays finished 2026-12-24; analysed at 12:20 UTC)

How the 100 evaluation episodes end, in percent, mean of five seeds. In brackets the change from the frozen policy. Script `scripts/failure_analysis.py`, output `results/e3_failures/table.json` (with 95% intervals).

| | met | missed | held | dropped | not lifted |
|---|---|---|---|---|---|
| **D1** frozen | 44.4 | 0.0 | 14.6 | 11.0 | 30.0 |
| Balanced | 66.8 (+22.4) | 0.0 | 8.0 (-6.6) | 11.8 (+0.8) | 13.4 (-16.6) |
| Raw | 55.4 (+11.0) | 0.0 | 14.4 (-0.2) | 15.6 (+4.6) | 14.6 (-15.4) |
| Gripper-only | 59.8 (+15.4) | 0.0 | 10.6 (-4.0) | 14.6 (+3.6) | 15.0 (-15.0) |
| All 28 | 63.4 (+19.0) | 0.0 | 9.2 (-5.4) | 12.2 (+1.2) | 15.2 (-14.8) |
| **D2** frozen | 41.6 | 35.0 | 5.6 | 7.6 | 10.2 |
| Balanced | 69.8 (+28.2) | 13.2 (-21.8) | 3.6 (-2.0) | 4.0 (-3.6) | 9.4 (-0.8) |
| Raw | 46.4 (+4.8) | 32.4 (-2.6) | 6.4 (+0.8) | 5.4 (-2.2) | 9.4 (-0.8) |
| Gripper-only | 45.6 (+4.0) | 31.8 (-3.2) | 6.8 (+1.2) | 5.8 (-1.8) | 10.0 (-0.2) |
| All 28 | 59.4 (+17.8) | 16.8 (-18.2) | 4.6 (-1.0) | 8.6 (+1.0) | 10.6 (+0.4) |
| **D3** frozen | 34.2 | 42.8 | 5.8 | 8.0 | 9.2 |
| Balanced | 57.8 (+23.6) | 14.8 (-28.0) | 4.8 (-1.0) | 8.2 (+0.2) | 14.4 (+5.2) |
| Raw | 37.4 (+3.2) | 39.8 (-3.0) | 5.6 (-0.2) | 7.6 (-0.4) | 9.6 (+0.4) |
| Gripper-only | 36.8 (+2.6) | 38.6 (-4.2) | 5.0 (-0.8) | 8.8 (+0.8) | 10.8 (+1.6) |
| All 28 | 49.8 (+15.6) | 25.0 (-17.8) | 3.6 (-2.2) | 6.2 (-1.8) | 15.4 (+6.2) |

- Prediction (1), in D1 the share without a lift falls by at least half of the gain in success, for balanced and for raw (75%): **held** (16.6 against 11.2 needed, 15.4 against 5.5).
- Prediction (2), in D2 balanced lowers *missed* (75%), and by more than gripper-only does (60%): **held** (21.8 points against 3.2).
- Prediction (3), in D3 balanced lowers *missed* (65%): **held** (28.0 points).
- Not registered, seen in the table: in D1 all four kinds of directions help the robot to lift the can about equally often. Balanced is ahead of raw after the lift: it leaves fewer cans in the air (-6.4 [-12.7, -0.1] points) and
  drops fewer (-3.8 [-6.2, -1.4]); the difference in cans not lifted is small (-1.2 [-6.6, 4.2]).
- The faster controllers of D3 pay a price: balanced leaves the can on the table more often than the frozen policy (+5.2 [-0.2, 10.6]), and so does steering all 28 directions (+6.2 [-0.8, 13.2]). Neither interval excludes zero.
- Check: compared with the evaluations at the end of training, 78 of the 7,500 replayed episodes have a different outcome, and no mean moves by more than 1.2 points (for example 66.8 against 66.0 for balanced in D1).
  The replays evaluate the policy one state at a time instead of eight, which changes the last digits.

### Outcome of E4 (all 150 replays finished 2026-12-24; analysed at 18:25 UTC)

Score of the objective in percent when all of the random noise is set to zero (the learned shift stays), mean over training seeds, in brackets the change from acting with noise. Script `scripts/replay_table.py`,
output `results/e4_d*_noise_free/table.json` (with 95% intervals).

| Method | seeds | D1 | D2 | D3 |
|---|---|---|---|---|
| Frozen policy | 10 | 6.1 (-38.9) | 27.9 (-13.2) | 2.2 (-31.8) |
| Balanced | 10 | 8.8 (-59.0) | 43.8 (-23.7) | 30.5 (-23.1) |
| Raw | 10 | 5.5 (-51.6) | 30.2 (-14.2) | 7.6 (-30.4) |
| Gripper-only | 5 | 2.4 (-57.4) | 31.6 (-14.4) | 5.8 (-31.0) |
| Random | 5 | 5.4 (-37.4) | 34.2 (-9.4) | 3.2 (-34.0) |
| All 28 | 5 | 0.4 (-62.4) | 39.2 (-20.4) | 12.2 (-37.6) |
| Residual actions | 5 | 8.2 (-39.4) | 31.0 (-12.8) | 2.6 (-34.8) |

- Prediction (1), every steered controller stays below 0.15 in D1 (80%): **failed as worded**. The means of all methods are below 0.09, but one balanced controller of ten reaches 0.54 (seed 202) and one raw controller is at
  0.15 (seed 203). The other 33 controllers stay below 0.15.
- Prediction (2), no method scores higher without noise than with it in D2 and D3 (70%): **held** for the mean of every method. In D2 the loss of raw, gripper-only and random is not certain (the 95% intervals
  include zero), and five single controllers there score higher without noise (balanced seed 208, raw 203 and 205, gripper-only 201, random 204).
- Reading: a trained controller does not replace the random noise. Even the ones that steer all 28 directions need it. This is why the paper separates "without all noise" (E4) from "without the noise in the steered
  directions" (E5).

### Outcome of E5 (all 120 replays finished 2026-12-24; analysed at 20:25 UTC)

Score in percent, seeds 200 to 204, mean over seeds with 95% t intervals. "Without" means without the random noise in the controller's own four directions; the frozen policy loses the noise in the same directions.
Script `scripts/own_noise.py`, output `results/e5_acting_without_own_noise/table.json`.

| Directions | Controller, with noise | Controller, without | Change | Frozen policy, without | Controller minus frozen, both without |
|---|---|---|---|---|---|
| **D1** Balanced | 66.0 | 78.6 | +12.6 [-1.7, 26.9] | 67.6 | +11.0 [-0.2, 22.2] |
| Raw | 55.2 | 12.2 | -43.0 [-62.3, -23.7] | 31.6 | -19.4 [-33.4, -5.4] |
| Gripper-only | 59.8 | 18.4 | -41.4 [-60.1, -22.7] | 46.0 | -27.6 [-47.8, -7.4] |
| Random | 42.8 | 48.8 | +6.0 [1.1, 10.9] | 46.8 | +2.0 [-7.3, 11.3] |
| **D2** Balanced | 70.2 | 87.2 | +17.0 [9.9, 24.1] | 60.0 | +27.2 [19.8, 34.6] |
| Raw | 45.2 | 46.8 | +1.6 [-15.8, 19.0] | 40.4 | +6.4 [-17.3, 30.1] |
| Gripper-only | 46.0 | 53.2 | +7.2 [-11.4, 25.8] | 52.4 | +0.8 [-14.1, 15.7] |
| Random | 43.6 | 45.6 | +2.0 [-1.3, 5.3] | 42.6 | +3.0 [-10.2, 16.2] |
| **D3** Balanced | 57.8 | 65.6 | +7.8 [-6.0, 21.6] | 19.2 | +46.4 [32.7, 60.1] |
| Raw | 37.2 | 20.6 | -16.6 [-30.6, -2.6] | 10.6 | +10.0 [1.3, 18.7] |
| Gripper-only | 36.8 | 20.6 | -16.2 [-27.7, -4.7] | 14.6 | +6.0 [-1.3, 13.3] |
| Random | 37.2 | 37.4 | +0.2 [-4.3, 4.7] | 35.4 | +2.0 [0.0, 4.0] |

| Setting | Frozen policy, with noise | Balanced minus raw, with noise | Both without | Each in its better mode |
|---|---|---|---|---|
| D1 | 44.2 | +10.8 [1.2, 20.4] | +66.4 [52.4, 80.4] | +23.4 [11.4, 35.4] |
| D2 | 41.2 | +25.0 [20.1, 29.9] | +40.4 [21.0, 59.8] | +40.4 [21.0, 59.8] |
| D3 | 34.0 | +20.6 [16.1, 25.1] | +45.0 [36.3, 53.7] | +28.4 [11.8, 45.0] |

- Prediction (1), balanced gains at least 0.10 in D1 (90%), 0.05 in D2 (65%) and in D3 (55%): **held** for the means (12.6, 17.0, 7.8 points). Only the gain in D2 is certain; in D1 and D3 the interval includes zero (one of five
  controllers loses in each: seeds 200 and 203).
- Prediction (2), raw loses at least 0.10 in D1 (90%), D2 (60%) and D3 (60%): **failed in D2** (+1.6), held in D1 (-43.0) and D3 (-16.6). In D2 the five raw controllers differ a lot (changes from -17 to +21 points).
- Prediction (3), without that noise the trained balanced controllers beat the frozen policy by at least 0.10 in D1 (75%), 0.05 in D2 (60%) and in D3 (55%): **held** for the means (11.0, 27.2, 46.4). In D1 the interval just
  includes zero (-0.2). There the frozen policy without the balanced noise already reaches 67.6 with no training at all, as much as the trained controller with noise (66.0). In D1 most of the benefit therefore
  comes from the choice of directions, not from the training. In D2 and D3 training adds a clear gain.
- Prediction (4), each method in its better mode, balanced minus raw positive in all three (70%): **held**.
- The frozen policy without the balanced noise gets worse in D3 (19.2 against 34.0): it places the can more often but too late (next table).

How the episodes end (`configs/redesign/e5_failures.json`, output `results/e5_failures/table.json`; percent of episodes, change from the frozen policy with noise in brackets):

| Setting, controller without its own noise | Objective met | Can not lifted |
|---|---|---|
| D1 balanced / raw / gripper-only / random | 78.6 / 12.2 / 18.4 / 48.8 | 13.4 (-16.6) / 81.0 (+51.0) / 74.6 (+44.6) / 24.4 (-5.6) |
| D2 balanced / raw / gripper-only / random | 87.2 / 46.8 / 53.2 / 45.6 | 5.4 (-4.8) / 28.0 (+17.8) / 21.0 (+10.8) / 9.8 (-0.4) |
| D3 balanced / raw / gripper-only / random | 65.6 / 20.6 / 20.6 / 37.4 | 9.2 (0.0) / 23.6 (+14.4) / 16.2 (+7.0) / 9.4 (+0.2) |

- Without the noise in the raw directions, which mostly move the gripper, the robot often never lifts the can: 49.4% for the frozen policy in D1 (30.0% with noise) and 81.0% for the trained raw controllers. Without the noise in
  the balanced directions this does not happen (10.6% and 13.4%).
- In D3 the frozen policy without the balanced noise succeeds only after the deadline in 71.8% of the episodes (42.8% with noise) and leaves the can on the table less often (3.4 against 9.2): more careful, but slower.
- For this analysis `scripts/failure_analysis.py` got an option to take rows from other replays of the same episodes ("also"). The E3 table it writes is byte for byte the same as before.

### Outcome of E6 (all 45 replays finished 2026-12-24; analysed at 21:14 UTC)

Score in percent with all random noise multiplied by one number, seeds 200 to 204, in brackets the change from acting with full noise. Script `scripts/replay_table.py`, output `results/e6_d*_noise_scaled/table.json`.

| Setting | Scale | Frozen policy | Balanced | Raw | Balanced minus frozen, both scaled | Raw minus frozen, both scaled | Balanced minus raw, both scaled |
|---|---|---|---|---|---|---|---|
| D1 | 0.5 | 72.0 (+27.8 [18.7, 36.9]) | 81.2 (+15.2 [3.2, 27.2]) | 75.0 (+19.8 [7.9, 31.7]) | +9.2 [-2.2, 20.6] | +3.0 [-1.8, 7.8] | +6.2 [-7.0, 19.4] |
| D2 | 0.75 | 46.0 (+4.8 [-1.9, 11.5]) | 80.4 (+10.2 [5.3, 15.1]) | 52.6 (+7.4 [0.1, 14.7]) | +34.4 [25.6, 43.2] | +6.6 [-1.5, 14.7] | +27.8 [20.4, 35.2] |
| D3 | 0.75 | 32.6 (-1.4 [-6.6, 3.8]) | 67.4 (+9.6 [1.3, 17.9]) | 39.2 (+2.0 [-5.9, 9.9]) | +34.8 [22.2, 47.4] | +6.6 [0.5, 12.7] | +28.2 [17.2, 39.2] |

- Prediction (1), the frozen policy gains at least 0.05 in all three settings (60%): **failed**. It gains 27.8 points in D1, 4.8 in D2 and loses 1.4 in D3.
- Prediction (2), balanced controllers beat the frozen policy with the same scale by at least 0.05 in at least two settings (65%): **held** in all three (9.2, 34.4, 34.8). In D1 the interval includes zero.
- Prediction (3), balanced minus raw is positive in at least two settings (70%): **held** in all three (6.2, 27.8, 28.2). In D1 the interval includes zero.
- What this means for the claims. For benchmark success (D1), halving the noise takes the frozen policy to 72.0 without any training. That is above every trained controller that acts with full noise (balanced: 66.0 on these
  seeds). Training adds at most a little on top, and with scaled noise the choice of directions is not decided there. For the two new objectives, less noise does almost nothing for the frozen policy, and
  the trained balanced controllers are 34 points ahead. So: less noise repairs the old task; a new objective needs steering, and it needs directions that move the arm. The paper says both.
- Caveat: the scales come from C5, where they were the best of four on 200 development episodes of benchmark success. No scale was searched for the new objectives.

### C4, C4b and E5 (2026-12-23, 04:20 UTC; seen: C3 except four of its Square cases, D1 seeds 200 and 201)

**Why.** In C3 the best of the eight conditions on both Can policies was the one that keeps all noise *except* the part inside the four balanced directions: success 0.655 against 0.405 with
all noise (Can e5000) and 0.895 against 0.765 (Can e8000), without any training. It was the best of several conditions, so it needs new episodes and controls. If it is real it matters for the
paper in two ways. It is a baseline that costs no training and may be as good as a trained controller. And our controllers add a shift but keep the random noise inside the steered directions,
while PSS and DSRL replace it there; the trained controllers may therefore be better than their sampled evaluation shows.

- **C4.** Frozen policies, 200 new episodes each (seed 104), same initial states and sampled noise in every condition: all noise; without the part inside the 4 balanced, raw or gripper-only
  directions; without the part inside 4 random directions, for three different draws (this also checks our single random subspace).
- C4 predictions: (1) without the balanced part, success rises by at least 0.10 on Can e5000 and by at least 0.05 on Can e8000 (75%); (2) on both Can policies this gain is larger than the
  mean gain over the three random draws by at least 0.05 (70%) and larger than the gain without the raw part (60%); (3) on Square it is at least 0.05 (35%).
- **C4b.** The twelve B3 controllers with k = 4 replay their own 100 evaluation episodes with `w = (I - U U^T) eps + U mu(s)`. Predictions: the balanced controllers gain at least 0.05 on
  average over their final training score (60%), and gain more than the raw ones (55%).
- **E5, decided now.** If removing the balanced part raises the frozen policy by at least 0.05 on one of the Can policies in C4, or if the balanced or the raw controllers gain at least 0.05 in C4b, the
  same two evaluations are made for D1 to D3 with seeds 200 to 204, on the evaluation episodes of the runs: the frozen policy without the part inside the balanced, raw, gripper-only and random
  directions, and the final controllers with k = 4 without the noise in their own directions. They are reported for all these methods as a secondary result, marked as added after C3. The primary
  comparison, its metric and its seeds do not change.

**C4 outcome** (2026-12-23, 11:02 UTC; success in percent, 200 new episodes per cell; changes are paired by episode, 95% intervals in brackets; `results/c4_noise_removed/changes.json`):

| Noise removed inside | Can e5000 | Can e8000 | Square |
|---|---|---|---|
| Nothing (all noise) | 45.0 | 74.0 | 51.0 |
| 4 balanced | 65.0, +20.0 [+10.3, +29.7] | 88.5, +14.5 [+8.3, +20.7] | 48.5, -2.5 [-11.3, +6.3] |
| 4 random (mean of 3 draws) | 56.7, +11.7 [+5.8, +17.6] | 83.7, +9.7 [+4.2, +15.2] | 51.3, +0.3 [-6.1, +6.7] |
| 4 gripper-only | 43.5, -1.5 [-11.0, +8.0] | 76.0, +2.0 [-5.4, +9.4] | 42.0, -9.0 [-16.9, -1.1] |
| 4 raw | 32.5, -12.5 [-21.7, -3.3] | 66.0, -8.0 [-15.4, -0.6] | 41.0, -10.0 [-18.4, -1.6] |

- Prediction (1), +0.10 on Can e5000 and +0.05 on Can e8000: held.
- Prediction (2): larger than without the raw part, held on both; larger than the mean of the random draws by at least 0.05, held on Can e5000 (+8.3) and **failed on Can e8000** (+4.8). The prediction asked for both,
  so this half failed.
- Prediction (3), at least +0.05 on Square (35%): did not happen (-2.5).
- Not predicted, but the clearest result: removing the noise in the raw directions is worse than removing it in random ones on all three policies, by 24, 18 and 10 points, and the intervals exclude zero. The same holds for
  the gripper-only directions (13, 8 and 9 points).
- Reading: more than half of the gain on Can comes from having less noise in any directions; C5 tests the simplest form of that. Compared with removing the same amount of noise in random directions, the noise in the raw and
  gripper-only directions helps the policy, and on Can the noise in the balanced directions hurts it. This fits C4b, where controllers with raw or gripper-only directions fail without the noise in their own directions.
- What this does not explain: "gripper noise helps, arm noise hurts" would make removing the gripper-only directions the worst case, because they hold most of the gripper response (89% on Can e5000, raw 73%, balanced 57%).
  Removing the raw directions is worse. So the paper reports the measurement and does not claim this simple mechanism.
- It corrects the reading of C3 ("it hardly matters in which directions"). C3 showed that four directions of any of the tested kinds are enough *on their own*. It did not test all noise but the raw part, which is worse
  than any four directions alone on Can e5000.

**C4b outcome** (2026-12-23, 06:13 UTC; success in percent, mean of seeds 100 to 102, 300 episodes per cell; the frozen policy scores 45.0 on them):

| Steered directions, k = 4 | With all noise (as trained) | Without the noise in its own directions | Change |
|---|---|---|---|
| Balanced | 64.3 | 85.0 | +20.7 (seeds +25, +18, +19) |
| Raw | 57.7 | 11.0 | -46.7 |
| Gripper-only | 60.7 | 31.7 | -29.0 |
| Random | 46.7 | 47.3 | +0.7 |

- Both predictions held, and the difference between the rankings is far larger than expected.
- Checks: the part of the noise inside the steered directions is removed exactly and the learned shift is kept; the random directions serve as a control and do not change.
- How the episodes end (from the recorded paths, not registered): without their own noise the raw controllers never lift the can in 84% of the episodes. In the median such episode the hand stops 2 cm from
  the can with the gripper open. The balanced controllers drop the can in 1% of the episodes instead of 14%, and fail to lift it in 7% instead of 15%.
- Reading: all steered controllers send the closing command less often than the frozen policy. With gripper directions, only the random noise then still closes the gripper, so it has to stay. The noise in the balanced
  directions mainly moves the arm; it disturbs the motion, and the noise in the other 24 directions is enough to trigger the grasp.
- In reinforcement learning it is common to act with the mean of the trained controller. That is what removing this noise means. Whether the ranking matters depends on it: with sampled noise the two rankings are close,
  with the mean only the balanced one works. If each method acts in its better way, balanced leads raw by 27 points in these three seeds.
- These are development seeds. The rule for E5 is met.

**E5 predictions** (2026-12-23, 06:15 UTC; no replay of a final controller has been made). E5 runs as registered above, analysed by `scripts/own_noise.py`:
1. The balanced controllers gain at least 0.10 in D1 (90%) and at least 0.05 in D2 (65%) and in D3 (55%).
2. The raw controllers lose at least 0.10 in D1 (90%), in D2 (60%) and in D3 (60%). The effect should be weaker there, because Can e8000 depends less on noise (C3).
3. Without that noise, the trained balanced controllers beat the frozen policy without the same noise by at least 0.10 in D1 (75%) and 0.05 in D2 (60%) and in D3 (55%). If this fails, training adds
   little to simply removing the noise, and the paper says so.
4. With each method in its better mode, balanced minus raw is positive in all three settings (70%).

E5 stays a secondary result. The primary comparison uses sampled noise, as frozen, whatever E5 shows. How the episodes end is also reported for the E5 replays, with the script of E3.

### C5 and E6 (2026-12-23, 10:14 UTC; seen: all Can cases and four Square cases of C4, D1 up to seed 207 for balanced and 206 for raw)

**Why.** In C4 removing the noise in the balanced directions raised both Can policies again (+20 and +14.5 points), but removing four *random* directions also raised them (+8 to +14 points). So a part of the gain
may only come from having less noise. The simplest way to have less noise is to multiply all of it by a number below 1. It needs no training, no ranking and no directions, so it is a baseline that every steering
method, ours included, should be compared with. We did not have it.

- **C5.** Frozen policies, 200 new episodes each (seed 105), noise multiplied by 1, 0.9, 0.75, 0.5 or 0.25, same start states and same sampled noise in every condition.
- C5 predictions: (1) on both Can policies the best scale below 1 beats full noise by at least 0.10 (75%); (2) on both Can policies this gain is not smaller than the gain from removing the balanced part in C4 minus
  0.05 (50%); (3) on Square no scale beats full noise by 0.05 or more (60%).
- **Rule for E6, decided now.** For each Can policy the scale below 1 with the highest success in C5 is used; in a tie, the larger one. E6 replays, with this scale, the evaluation episodes of D1 to D3 (seeds 200 to 204)
  for the frozen policy and for the final balanced and raw controllers (the learned shift is not scaled). E6 is run whatever C5 shows, and is reported for all settings as a secondary result added after C4. The primary
  comparison does not change.
- E6 predictions: (1) the frozen policy gains at least 0.05 in all three settings (60%); (2) the balanced controllers with scaled noise beat the frozen policy with the same scale by at least 0.05 in at least two of the
  three settings (65%); (3) with scaled noise, balanced minus raw is positive in at least two settings (70%). If (2) fails, training for 100,000 steps gives little that turning down the noise does not, and the paper says so.

**C5, outcome** (Can cases written 2026-12-23, 13:02 UTC; Square 14:17 UTC; 200 episodes per cell, success in percent; in brackets the change from full noise with its 95% interval, paired by episode):

| Noise multiplied by | 1 | 0.9 | 0.75 | 0.5 | 0.25 |
|---|---|---|---|---|---|
| Can e5000 | 47.0 | 50.5 (+3.5 [-2.8, +9.8]) | 63.5 (+16.5 [+8.9, +24.1]) | 67.5 (+20.5 [+11.6, +29.4]) | 47.0 (0.0 [-8.7, +8.7]) |
| Can e8000 | 84.5 | 87.5 (+3.0 [-1.2, +7.2]) | 90.0 (+5.5 [+0.1, +10.9]) | 90.0 (+5.5 [+0.4, +10.6]) | 85.0 (+0.5 [-5.7, +6.7]) |
| Square | 51.0 | 52.0 (+1.0 [-6.0, +8.0]) | 57.0 (+6.0 [-1.1, +13.1]) | 48.0 (-3.0 [-11.8, +5.8]) | 35.0 (-16.0 [-24.7, -7.3]) |

- **Prediction 1 failed:** the gain is at least 0.10 on Can e5000 only. **Prediction 2 failed:** on Can e8000 scaling gains 5.5 points, and the prediction asked for 9.5. **Prediction 3 failed:** Square gains 6.0 points
  at 0.75, and the prediction said less than 5; the interval includes 0, so this is not evidence that Square gains either.
- The best of four scales was picked on the same episodes, so the best cells are a little too good. E6 uses other episodes. Removing the balanced part (C4) and scaling (C5) were measured on different episodes, where the
  same frozen Can e8000 policy scored 74.0 and 84.5; their gains can be compared only roughly.
- **This is a replication, not a finding of ours.** A search after the runs found DS-GRPO (arXiv 2612.30695, 18 December 2026, App. B.4, Table 9): frozen policies released with DPPO (the files are not named; our Square policy
  comes from the DSRL release and may be a different one), also with 8 DDIM steps, at scales 1, 0.5 and 0.25. Can: 41.5, 69.5, 47.5; Square: 52.5, 51.5, 37.5. Our Can e5000 and Square numbers are close to theirs. LoRN (arXiv 2611.23628) also notes that RoboMimic policies do best at smaller noise. The paper credits both.
- By the rule, E6 uses 0.5 for Can e5000 (D1) and 0.75 for Can e8000 (D2, D3; a tie with 0.5, so the larger one). The three configurations were written at 13:02 UTC, before any replay.

### E2, E3 and E4 (2026-12-23, 02:00 UTC; three of the 135 final runs were seen: D1 seed 200, balanced, raw and gripper-only)

E1 to E4 are part of the frozen plan. This note fixes what the plan left open. Nothing here changes D1 to D3.

- **E3.** The final controllers (frozen, balanced, raw, gripper-only, all 28; seeds 200 to 204) replay their 100 evaluation episodes while the paths are recorded. Each episode gets exactly
  one outcome: objective *met*; benchmark success but objective *missed*; lifted and still *held* when time ran out; lifted and *dropped* outside its compartment; *not lifted* by 2 cm. The
  script `scripts/failure_analysis.py` was written and tried on the B8 replays of the development controllers. There the frozen policy never lifted the can in 35% of the episodes and the
  balanced controllers in 15%.
- E3 predictions: (1) in D1, for balanced and for raw, the share of episodes without a lift falls by at least half of the gain in success (75%); (2) in D2, balanced lowers the
  share of *missed* placements (75%) and lowers it more than gripper-only does (60%); (3) in D3, balanced lowers the share of *missed* deadlines (65%).
- **E4.** All steered and residual controllers and the frozen policy, all their seeds, 100 episodes each, with the random part of the noise set to zero. Constant noise is left out: it has no random part.
- E4 predictions: without noise every steered controller stays below 0.15 success in D1 (80%), as in B8. In D2 and D3 no method scores higher without noise than with it (70%).
- **E2** predictions: an error of 20 mm costs every controller and the frozen policy at least 0.10 success (70%); at 10 mm the balanced controller still beats the frozen policy (75%).
- `scripts/replay_controllers.py` gained the field `more_seeds`, because balanced and raw have ten seeds and the other methods five.

### B8 (2026-12-22, 22:30 UTC; seven of the eight B6 runs seen)

In B6 the constant-noise search ended at 0.58 and 0.79, from 0.50 and 0.42 for the frozen policy. That is level with full steering after the same number of steps (0.64 and
0.66). A constant vector removes all randomness from the policy, while our controllers keep it (`w = eps + U mu(s)`), so part of this gain may have nothing to do with
which vector is chosen. B8 separates the two, without training: the final B3 controllers and the frozen policy replay their own 100 evaluation episodes, once with `eps`
sampled as in training and once with `eps = 0`.
- Predictions: the frozen policy without noise gains at least 0.05 (50%). The three kinds of controllers gain at least 0.05 on average without noise (55%). With sampled noise the replays
  give the scores of the training runs, within 0.03 (95%).
- Consequence, fixed now: the primary measure of the confirmatory experiment stays as planned, with sampled noise. If removing the noise changes the mean score of the frozen policy or of the
  controllers by 0.05 or more in either direction, the final controllers of the confirmatory experiment are also evaluated without noise, as a secondary result
  for every method, and the frozen policy without noise becomes an extra baseline.

**B8 outcome** (success, mean of seeds 100 to 102, 300 episodes per cell):

| Controller | Sampled noise | No noise | Score at the end of training |
|---|---|---|---|
| Frozen policy | 0.447 | 0.067 | - |
| Raw, 4 | 0.573 | 0.017 | 0.577 |
| Balanced, 4 | 0.637 | 0.027 | 0.643 |
| All 28 | 0.643 | 0.007 | 0.650 |

- Two predictions **failed**, in the opposite direction: removing the noise does not help, it makes the policy fail. The hand travels about a third of the usual
  distance (0.35 m against 1.1 m) and stays at the can. The gain of the constant vector therefore comes from which vector was chosen. The third prediction held: the replays reproduce the training scores within
  0.02 (not exactly, because the policy is evaluated one state at a time instead of eight).
- The learned shift alone does not replace the noise either. The controllers have learned to bias the noise, not to act without it.
- Consequence as registered: after the confirmatory runs, all final controllers and the frozen policy are also evaluated without noise, as a secondary result.

### C3 (2026-12-22, 22:47 UTC; nine of the 24 B8 replays seen)

The first B8 replays (Can e5000) show that the policy almost never succeeds without noise (4 of 100 episodes, against 49 with it). In the recorded paths the hand moves
to the can and then stays there with the gripper open. So the noise seems to trigger the grasp. C3 tests this directly on all three frozen policies, with new episodes.
- Conditions, 200 episodes each, the same initial states and the same sampled noise: all of the noise; none; only its part inside the 4 gripper-only, raw, balanced or
  random directions; everything except the 4 gripper-only or the 4 balanced directions. The directions are the training interfaces, built before.
- Measured: share of episodes in which the object is ever lifted by 2 cm, and success. 95% Wilson intervals.
- Predictions, for each of the two Can policies: (1) without noise the object is lifted in fewer than 20% of the episodes (85%); (2) noise in the 4 gripper-only directions brings
  back at least half of the lifts lost without noise (60%); (3) noise in 4 random directions brings back less than half (60%). For Square: (1) holds as well (55%).
- Descriptive. It decides nothing about the training experiments and is meant to explain what steering a direction can achieve.

**C3 outcome** (2026-12-23, 05:18 UTC; 200 episodes per cell, success / lifted in percent; a 95% interval is about 5 to 7 points to either side):

| Noise | Can e5000 | Can e8000 | Square (success only) |
|---|---|---|---|
| All 28 directions | 40.5 / 67.5 | 76.5 / 88.0 | 49.0 |
| None | 6.5 / 11.0 | 34.0 / 39.0 | 20.0 |
| Only 4 gripper-only | 54.0 / 73.0 | 83.0 / 91.0 | 43.5 |
| Only 4 raw | 51.0 / 73.0 | 84.0 / 93.0 | 48.5 |
| Only 4 balanced | 42.0 / 67.0 | 82.5 / 92.0 | 45.5 |
| Only 4 random | 45.5 / 73.0 | 79.5 / 89.0 | 34.5 |
| All but 4 gripper-only | 51.5 / 70.5 | 75.5 / 87.0 | 36.5 |
| All but 4 balanced | 65.5 / 88.5 | 89.5 / 96.5 | 45.5 |

- Prediction (1), no noise means fewer than 20% lifts: **held on Can e5000, failed on Can e8000** (39%). Not measured on Square (see below).
- Prediction (2), the gripper-only directions bring back at least half of the lost lifts: held on both Can policies; they bring back all of them.
- Prediction (3), four random directions bring back less than half: **failed on both Can policies**; they also bring back all of them.
- **Measurement error, Square.** The simulator releases the nut 6 cm above the table, so the rule "2 cm above its resting height" was met in the first step of every episode and "lifted" reads
  100% everywhere. The Square column of "lifted" in the committed table is invalid and is not used. Success is not affected, nor is Can, where the can starts at rest. The phase labels of B1 also require
  the hand to be near the object and are not affected. The script now counts a lift only after the object has come to rest, with a test. C3b repeats the two Square cases that prediction (1) needs, on new
  episodes of the same seed. The prediction stays as registered (fewer than 20% lifts without noise, 55%).
- Reading: the policies need *some* randomness, but on Can it hardly matters in which directions. The idea that the noise acts through the gripper directions in particular is not supported.
  Removing the noise in the balanced directions helps on both Can policies (+25 and +13 points) and not on Square (-3.5). C4 tests this on new episodes.
- **C3b outcome** (Square, 200 new episodes per case; success / lifted in percent): all noise 47.5 / 82.5, no noise 24.5 / 52.5. The prediction of fewer than 20% lifts without noise **failed** on Square
  too, so prediction (1) held on one policy of three. Without noise the Can e5000 policy hardly ever grasps; the other two still lift the object in 39% and 52.5% of the episodes, but succeed about half as often as
  with noise.

### C2 (2026-12-22, before it was computed; B3 still running)

- Purpose: say in physical terms what the directions do. C1 measured shares of a squared response, which is hard to picture and mixes the
  gripper command with arm motion.
- States: every decision of the 40 C1 episodes per policy. The training interfaces were built from other episodes (B1).
- The noise is shifted by one unit in a random direction inside the k steered directions. One unit is typical: in the finished B3 runs the controllers
  ended with an average KL of 0.3 to 0.5 to the frozen policy's noise, that is, shifts of about 0.8 to 1 unit.
- Measured: how often the gripper command changes sign within the four actions, and how far the commanded hand translation moves (mm). 95% intervals
  resample episodes.
- Predictions at k = 4, each for all three policies: (1) a shift inside the raw directions flips the gripper at least 1.5 times as often as one inside the
  balanced directions; (2) a shift inside the balanced directions moves the hand at least 1.1 times as far. Moderate confidence (65% and 75%).
- Descriptive. It decides nothing about the training experiments.

**C2 outcome** (k = 4, share of decisions with a gripper flip / hand translation):

| Policy | Raw | Balanced | Gripper-only | Random | All 28 |
|---|---|---|---|---|---|
| Can e5000 | 14.4% / 8.2 mm | 12.6% / 21.2 mm | 14.0% / 9.3 mm | 5.3% / 5.5 mm | 6.2% / 7.7 mm |
| Can e8000 | 10.3% / 4.6 mm | 9.5% / 19.5 mm | 10.4% / 6.2 mm | 4.0% / 5.1 mm | 5.1% / 7.1 mm |
| Square | 5.4% / 6.5 mm | 1.0% / 11.4 mm | 5.2% / 2.7 mm | 1.9% / 3.3 mm | 2.3% / 4.5 mm |

- Prediction (2) held on all three policies, by much more than expected: ratios 2.6, 4.2 and 1.7.
- Prediction (1) **failed on both Can policies** (ratios 1.1) and held on Square (5.4). On Can, shifts along the balanced directions also change when the
  gripper closes, although the gripper hardly enters their ranking. So "balanced" is not "arm instead of gripper" on Can: it moves the arm much more and
  gives up little gripper control. A steep local response at a switch (what raw ranking rewards) is not the same as many switches.
- At k = 8 raw and balanced are nearly equal in both numbers, on every policy. If these numbers matter for learning, the two rankings should learn equally
  well at k = 8.

# Phase three, stage X (exploratory, D-055)

Seeds 300 to 399. These runs are for looking, not for claims: they have no pass rules, and the paper may not rest on them. Every run is listed, including
stopped ones. All use the simulator `reframe/fastsim`.

| ID | Question | Config | Seed | Status | Result | Reading |
|---|---|---|---|---|---|---|
| X1 | How often do the 15 released policies succeed, and what happens when their noise is made smaller, removed, or held constant for an episode? | `configs/phase3/x1_noise_treatments.json` | 300 | paused on 25 Dec, 03:03 UTC, to let X2 run first; finished files are kept and the same command continues | `results/x1_noise_treatments/` | Normal noise measured for all 15: 0.04 to 0.955 (corrected on 25 Dec, 08:53 UTC; the row said 0.09, which left out the two Transport policies with 0.04 and 0.06 on 100 episodes). Half noise measured for all Lift and Can policies: Can e5000 0.43 to 0.69, Can e8000 0.825 to 0.95, Can ph 0.825 to 0.885, Can mh and Can U-Net 0.585 to 0.57, Lift e5000 0.76 to 0.40, Lift e8000 0.955 to 0.935, Lift U-Net 0.935 to 0.925. Other treatments still open |
| X2 | From one state, how much does the noise of the next decision change the chance of success, and through which directions? 256 states, 128 draws, two continuations each | `configs/phase3/x2_branching.json` | 300 | Can e5000 done (256 states). Paused at 04:22 UTC before Square and Can e8000, to run X3 first | `results/x2_branching/can_dppo_e5000.json` | First-order part 0.0021 per decision [0.0012, 0.0030]. Share of it inside 4 directions: balanced 0.83, raw 0.65, gripper 0.44, random 0.14 expected. Raw and balanced are equal at k = 8. **Against us:** raw captures more at k = 1, and at k = 2 they tie although balanced trained better in phase two |
| X3 | How much of a policy's success is decided by the start alone? 128 starts, 24 noise sequences each (Transport 10) | `configs/phase3/x3_start_luck.json` | 301 | Can e5000 done. Paused at 04:37 and 04:47 UTC during Square (finished blocks are kept) so that X5 and X6 could run; continued at 06:10 UTC with Square td100 moved forward; paused at 06:41 UTC for X8. **Correction, 25 Dec, 08:42 UTC:** this row first said "after three policies"; it was four. Square td20 finished at 06:33 UTC and its file was committed at 06:40 without being read | `results/x3_start_luck/` | Share of the variance of success that the start explains: Can e5000 0.12 [0.09, 0.16], Square td100 0.16 [0.13, 0.19], Can e8000 0.13 [0.07, 0.19]. Starts that never succeed: 2%, 0%, 0% |
| X5 | Controllers learned once from the X3 recordings, no new interaction: choose among 4 or 16 candidates with a judge of actions or of noise, or shift the noise. 200 fresh episodes | `configs/phase3/x5_one_shot.json` | 302 | Can e5000 done, Square open | `results/x5_one_shot/` | **My expectation failed**: always taking the best of 16 by the action judge falls from 0.51 to 0.16. Small doses help (0.3 nats: 0.59; 2.9 nats: 0.70; 4.4 nats: 0.74), large ones destroy the policy (133 nats: 0.16; 261 nats: 0.09) |
| X6 | Does a price per nat of KL to the frozen noise help PPO? Prices 0, 0.001, 0.01, 0.05; all 28 directions and 4 balanced ones; 200,000 steps | `configs/phase3/x6_price.json` | 310 (311 planned) | Seed 310 complete, 12 runs. Stopped at 06:09 UTC before seed 311 gave a result, to free the processors for X3 | `results/x6_price/` | **The price does not help as hoped.** Can, frozen 0.42 to 0.45: full 0.60, with price 0.001, 0.01, 0.05: 0.63, 0.50, 0.41; balanced 0.71, with 0.01: 0.57. Square, frozen 0.44 to 0.46: full 0.37, with price 0.42, 0.48, 0.45; balanced 0.39, with 0.01: 0.46. The price prevents the loss on Square but nothing is learned there. One seed, 100 episodes |
| X4 | First comparison of rankings on eight settings with the new trainer | `configs/phase3/x4_training.json` | 310, 311 | written, not run | `results/x4_training/` | open |
| X7 | From recordings alone: which share of the outcome's variance does each kind of controller predict (its efficiency), and what success should it reach per nat? Judges fitted on half of the starts, scored on the other | `scripts/law.py`, recordings of X3 | 301 | Can e5000 done twice. In the first version the critic behind the training targets had seen the test starts (`can_dppo_e5000__first_version.json`); the second one is strict and uses the value four decisions later as target | `results/x7_law/can_dppo_e5000.json` | Efficiency, strict version: action judge 0.088, shift in 4 balanced 0.046, 4 raw 0.040, all 28 0.034, noise judge 0.034, 4 gripper 0.025, constant 0.018, 4 random 0.002; limit 0.88. The first version gave the same order. Same order as the training results of phase two. **Square td100: between 0.000 and 0.003 for every judge**, limit 0.84. This would explain why no controller learned anything on Square (B4, X6); found after those runs, so it needs a test on other policies |
| X7b | Which training target and size of the action judge predicts best? Can e5000 | scratch script, first (not strict) split | 301 | done | here | Target: outcome 0.078, value 1, 4, 16 decisions later 0.106, 0.110, 0.090. Half of the data 0.047, a quarter 0.060. One network 0.077, width 512 0.080, 10 epochs 0.099, 2 epochs 0.079, strong decay 0.077 |
| X8 | Does the law hold when the controllers are run? Five judges, doses 0.3, 1, 3, 10 nats, 400 fresh episodes each | `configs/phase3/x8_deploy.json` | 303 | Can e5000 and Square td100 done; the other policies of the config are left for the confirmatory stage (D-056) | `results/x8_deploy/` | **The law holds.** Predicted against measured gain, 10 controllers per dose: correlation 0.85, 0.94, 0.96, 0.97 and slope 1.09, 1.02, 0.91, 0.70 at 0.3, 1, 3, 10 nats; rms error 0.024, 0.025, 0.035, 0.096 (chance alone 0.024 to 0.029). Can reaches 0.75 to 0.79 from 0.435 at 10 nats without online training; Square gains at most 0.09, as predicted. At 10 nats the law promises too much. **Flaw, found on 25 Dec, 08:42 UTC (also in X8-hopper):** the deployed controllers were not the scored ones. The efficiency came from controllers fitted on half of the starts; the deployed ones were fitted again on all of them, and `shift_random4` even used other random directions (the raw, balanced and gripper directions came from another sample of decisions). The agreement is therefore between controllers of the same kind, not between a controller and its own prediction. X10 deploys exactly the scored files |
| X3-hopper | Start luck on locomotion (hopper; the score is a sum of rewards). 128 starts, 8 and then 32 noise sequences each | `configs/phase3/x3_start_luck.json`, `configs/phase3/x3_hopper.json` | 301 | done | `results/x3_start_luck/hopper.json`, `results/x3_hopper/` | The start explains 0.00 [-0.01, 0.01] of the variance |
| X7-hopper | Efficiency of the judges on hopper, with 512 and with 2,048 training episodes | `scripts/law.py` | 301 | done | `results/x7_law/hopper.json`, `results/x7_hopper/` | All directions 0.010, then 0.060; 4 raw 0.006, then 0.013; 4 random 0.001, then 0.021; action judge 0.002, then 0.045; constant 0. With enough data all directions win. Four random directions scored above the four raw ones here, but that was one random basis; with another one (X9) it was the other way round, 0.003 against 0.017 |
| X8-hopper | Does the law hold for a real-valued score? 800 episodes per controller | `configs/phase3/x8_hopper.json` | 303 | first attempt killed at 08:08 UTC by a restart of the session before any result; second attempt complete at 08:23 UTC | `results/x8_hopper/` | **Partly.** Four controllers per dose, gains in points of score (frozen 1,165). At 1, 3, 10 nats: correlation 0.79, 0.70, 0.68, slope 0.92, 0.80, 0.59, rms error 17, 36, 90 where chance alone gives 10. The action judge follows the law up to 3 nats (+84 and +129, predicted +75 and +129). The shift in 4 random directions gained +19 and +26 where +51 and +88 were predicted: the deployed random directions were not the scored ones (see the flaw below), so this pair says nothing about the law |
| X9 | How does the efficiency of a learned shift grow with the number of training episodes? Fit of eta^2 / (eta + d / N) | `scripts/data_curve.py` | 301 | Can e5000, Square td100, hopper done | `results/x9_data/` | **Works on Can only.** Can: all directions eta 0.37, d 5,339; 4 raw 0.065, 44; 4 balanced 0.069, 51; 4 random 0.006, 27; the fitted curve is within 0.003 at every N. Few directions win with little data and all directions should win with much more. On hopper (all directions) and on Square (4 raw, 4 random) the two numbers cannot be determined: the fit runs off to infinity. Raw and balanced are equal on Can, so this does not explain the lead of balanced in phase two |
| X10 | Rehearsal of the confirmatory pipeline: controllers are fitted, scored, saved and then deployed from the same files | `configs/phase3/x10_rehearsal.json` | 301, 304 | done, 42 cells of 400 episodes on Can e5000, Can e8000, Square td100 | `results/x10_rehearsal/`, `results/x10_deploy/` | **The law holds with identical controllers.** 18 controllers per dose, gains in standard deviations of the outcome. 1 nat: correlation 0.96, slope 0.90, rms error 0.037 (chance alone 0.050). 3 nats: 0.95, 0.70, 0.115 (0.053): the order stays, the size is overrated. **Half noise is better than every controller at 3 nats on Can:** 0.745 against at most 0.640 (frozen 0.417) and 0.905 against 0.865 (0.740); on Square nothing changes (0.495, frozen 0.495) |
| X11 | Steer, record, repeat: does the one-shot shift improve further when it is fitted again on its own episodes? | `configs/phase3/x11_rounds.json` | 320 | done, three rules of six rounds with 1,024 episodes each | `results/x11_rounds/` | **Works on this policy, with a ceiling.** Success before and after each round: all directions at 3 nats per round 0.405, 0.598, 0.706, 0.799, 0.794, 0.834, 0.828; 4 balanced 0.405, 0.629, 0.688, 0.807, 0.795, 0.829, 0.813; all at 10 nats 0.405, 0.683, 0.761, 0.835, 0.797, 0.864, 0.840 (standard error 0.011 to 0.015). Four directions are no better than all of them. After about 700,000 steps every rule stays between 0.79 and 0.87. Not shown: that this beats PPO. PPO reached 0.60 (all) and 0.71 (balanced) at 200,000 steps in X6; one round uses 262,000. One seed, one policy |
| X12 | The law on hopper with exactly the scored controllers (replaces X8-hopper, which had the flaw), and a first run of the noise-energy and price measurements on the three opened manipulation policies (`x12_check`, no new episodes) | `configs/phase3/x12_hopper.json`, `configs/phase3/x12_check.json` | 301, 305 | done | `results/x12_hopper/`, `results/x12_deploy/`, `results/x12_check/` | **The law holds for a real-valued score.** Five controllers per dose, 800 episodes each, gains in standard deviations: 1 nat correlation 0.97, slope 0.94, rms error 0.035 (chance 0.040); 3 nats 0.99, 0.86, 0.061 (0.042). Half noise 1,334 against 1,289 for the best controller at 3 nats (frozen 1,164). Average price of certain success: Can e5000 0.94, Can e8000 0.29, Square td100 0.84 nats. Correlation of noise energy with the outcome: -0.044, -0.036, -0.013, hopper -0.054; effect of half noise +0.33, +0.17, 0.00, +170 points |
| X13 | Do less noise and steering add up? The policy with half of its noise is treated as a new frozen policy (`<policy>@0.5`): recorded, measured and steered like the others | `configs/phase3/x13_quiet_recordings.json`, `configs/phase3/x13_quiet.json` | 306, 307 | written on 25 Dec, 11:42 UTC; runs after stage Y, on the four opened policies only | `results/x13_*` | open. My guess: on both Can policies the best judge at 3 nats ends above half noise alone (60%), on Square nothing helps (75%) |
| X14 | Does the compiled simulator give the success rates of robosuite? Every episode twice, same start and noise. Pass rule: pooled over the three policies, the difference in success lies within two standard errors of zero | `configs/phase3/x14_simulators.json`, `scripts/compare_simulators.py` | 308 | written on 25 Dec, 17:45 UTC, promised in D-055 and late: runs in the gap after Y2b | `results/x14_simulators/` | done, 26 Dec, 07:05 UTC. **Passes.** Success in the compiled simulator and in robosuite: Can e5000 33.5% and 34.0%, Lift e5000 73.5% and 73.0%, Square td100 45.5% and 45.0%; pooled difference +0.17 points, standard error 0.65. 585 of 600 episodes end the same way. The compiled simulator is 3.9 to 5.0 times faster per robot step in this run, not seven times as some earlier notes say |
| X15 | Check of a tool: `scripts/measure_resumable.py` runs the frozen `scripts/measure.py` and stores what the frozen network returned, so that a measurement can go on after an interruption. Repeats the committed measurement of Lift e8000 | `y2_law.json` under another name | none (reads Y1) | complete, 25 Dec, 18:07 UTC | `results/x15_memory_check/` | identical to `results/y2_law/lift_dppo_e8000.json` in every digit except the run time |
| X16 | Rehearsal of Y4 on the twelve PPO controllers of X6 (Can e5000, Square td100): their efficiency on recordings of the frozen policy, then the same controllers scaled to one nat | `configs/phase3/x16_trained.json`, `scripts/trained_law.py` | 309 | measured on 25 Dec, 22:08 UTC; controllers run from 26 Dec, 02:21 UTC, in a free simulator slot | `results/x16_trained/` | efficiency 0.002 to 0.019 for the six Can controllers, zero for all six Square controllers, whose training had failed; run at one nat: correlation 0.91, slope 0.93, rms 0.034 with 0.042 from chance alone. Done, 26 Dec, 08:02 UTC (interrupted once after the first cell for Y3) |
| X17 | **Post hoc, planned on 26 Dec, 02:30 UTC, after the results of Y2 and before this computation.** Is the law better than importance sampling? The controllers of Y2b that shift the noise have a known density ratio, so their score can also be estimated by reweighting the recordings of Y1. No new episodes. Expected: at one nat importance sampling correlates less with the measured gains than the law (80%), because its weights leave about one episode in seven; at three nats its correlation is below 0.4 (80%). If it predicts better at one nat, the paper must say so and recommend it there | `scripts/importance.py configs/phase3/y2_law.json` | recordings of 400, runs of 401 | done, 26 Dec | `results/x17_importance.json`. **The law predicts better.** 68 controllers. One nat: correlation 0.78 for the law, 0.68 for importance sampling, rms error 0.062 and 0.078 (first guess right). Three nats: 0.84 and 0.48, 0.073 and 0.180 (second guess, below 0.4, **missed**). Median share of effective episodes 16% and 2.5%. Added after seeing this, for fairness: with negative estimates set to zero, as the law does by construction, importance sampling reaches 0.70 and 0.49, rms 0.074 and 0.166 |
| X18 | Steer, record, fit again, with a prediction for every step (registered 26 Dec, 02:40 UTC). Rehearsal of a possible confirmatory stage on held-back policies. Six rounds of 2,048 episodes; the efficiency of the next step comes from five-fold cross-validation, the step uses all episodes of the round at 3 nats. Expected: Can and Hopper improve far beyond one step, Square stays within 0.1 standard deviations of where it began (70%); over the 18 steps, predicted and measured gains correlate at 0.7 or more with a slope between 0.6 and 1.4 (55%), because later steps should have small predictions and gains | `configs/phase3/x18_path.json`, `scripts/path.py` | 330 | done, 26 Dec, 12:57 UTC (started 10:28 with two workers, stopped at 11:26 after Can to go on with four) | `results/x18_path/` | **The law holds step by step: correlation 0.90, slope 0.90, rms 0.082 (0.031 from chance alone).** Success or score before and after each round: Can 0.412, 0.670, 0.789, 0.841, 0.883, 0.884, 0.881; Hopper 1,156, 1,289, 1,347, 1,408, 1,449, 1,556, 1,656; Square td100 0.507, 0.531, 0.540, 0.573, 0.582, 0.580, 0.576. The expectation for Square was missed: it gained 0.14 standard deviations, more than 0.1, in steps that were predicted. When the efficiency reaches zero, the gains stop |
| X19 | Does the efficiency depend on what the judges are fitted to? Learned shifts with a look-ahead of 4, 16 (used everywhere) and 64 simulator steps, and with the outcome itself. No new episodes; the four policies of the exploration and Lift e5000 (registered 26 Dec, 05:05 UTC). Expected: 16 is within the interval of the best choice on every policy (70%), and fitting the outcome directly is worse on Can and Lift (75%) | `configs/phase3/x19_target.json`, `scripts/judge_target.py` | recordings of 301, 302 and 400 | after the second computation of the law | `results/x19_target/` |
| X20 | Why do the runs of Y6 pay more than planned? Registered 26 Dec, 08:30 UTC, after 8 of the 16 runs of Y6: they were set to 30 nats and paid 56 to 317. The step per update is exactly the limit, but the distance is 2 to 10 times K delta T, so with a small limit successive updates share a direction. Suspected cause: Adam's momentum, which outlives an update when an update needs only a few gradient steps. PPO on Square td100 with limits 0.01 and 0.001, with the usual momentum (0.9) and without, two seeds; the change of every update is measured on fixed states | `configs/phase3/x20_persistence.json`, `scripts/persistence.py` | 340, 341 | done, 26 Dec, 11:23 UTC (started 09:50, paused from 09:58 to 10:28) | `results/x20_persistence/` | expected: with limit 0.001 the path is at least twice as long (squared length over the sum of squared steps) with momentum as without (70%); with limit 0.01 it stays below 1.5 with either (65%). **The first expectation holds, the second does not (1.50 without momentum, 2.0 with it).** In all eight runs the measured cost is close to K delta T (1 + 2 sum C_j) with the measured C_j of the first 20 lags. Limit 0.001: squared length of the path over the sum of squared steps 4.1 with momentum, 0.87 without; cost over K delta T 4.1 and 0.78; two successive updates share 0.74 and -0.01 of their direction. Limit 0.01: 2.0 with momentum (expected below 1.5) and 1.5 without, shared 0.37 and 0.01 |

# Phase three, stage Y (confirmatory, D-057)

Protocol: `RESEARCH_PLAN.md`, section 10. Runs from the worktree at commit 0165eee, seeds 400 to 449.

| ID | Content | Config | Seeds | Status | Result |
|---|---|---|---|---|---|
| Y1 | Recordings of the 14 held-back policies | `configs/phase3/y1_recordings.json` | 400 | running since 10:35 UTC on 25 Dec; stopped by the two-hour limit at 12:35 UTC during Square ph and resumed in the same minute with the finished blocks kept; stopped again at 14:35 UTC during Transport U-Net, resumed at 14:36; complete at 15:18 UTC. MuJoCo reported one unstable moment in an episode of Transport U-Net (time 28.64 s); the episode is kept as it ended | `results/y1_recordings/`. Start shares of the 12 manipulation policies: transport_mlp 0.01, transport_unet 0.08, lift_dppo_e8000 0.14, lift_dppo_e5000 0.15, square_dppo_td20_e8000 0.20, square_mh_h1 0.22, square_ph_h1 0.22, square_unet 0.26, lift_unet 0.26, can_unet 0.27, can_mh_h1 0.42, can_ph_h1 0.46 |
| Y2a | Efficiency of seven controller families per policy, controllers saved | `configs/phase3/y2_law.json` | from Y1 | **complete, 25 Dec, 19:48 UTC**; ran one policy at a time as its recording ended; stopped in the same way during Square U-Net and at 14:35 during Square mh, which started again from their recordings; at 16:36 during Transport U-Net, which started again. At 18:03 that run was stopped by hand: this policy has 224 noise dimensions and needs longer than the two hours one run may last. It started again at 18:07 through `scripts/measure_resumable.py` (X15), from the same frozen checkout | `results/y2_law/` |
| Y2b | The saved controllers at 1 and 3 nats, frozen policy, half noise | `configs/phase3/y2_law.json` | 401 | **complete, 26 Dec, 02:27 UTC**; ran from 15:18 UTC on 25 Dec, first on the 13 policies whose predictions were committed in 9138057; Transport U-Net runs after its own prediction, committed with this line; stopped by the two-hour limit at 17:18 UTC with six policies done and Can U-Net half done, resumed at once; stopped again at 19:18 during Square U-Net, resumed at once; stopped again at 21:18 during Transport MLP, resumed at once; stopped again at 23:18 during Square mh, resumed at once; stopped again at 01:18 on 26 Dec during Transport U-Net, resumed at once | `results/y2_deploy/` |
| Y3 | PPO, all and four balanced directions, eight policies, two seeds | `configs/phase3/y3_training.json` | 410, 411 | running since 02:28 UTC on 26 Dec. (It had started by itself at 02:27 inside the time window of Y2b, was stopped within a minute without any output, and began again with a full window); stopped by the two-hour limit at 04:28 with 14 of 32 runs done, resumed at once; the two unfinished runs (Square mh) start again from the beginning; stopped at 06:28 with 31 of 32 done, the last one (Square mh, balanced, seed 411) starts again; **complete at 07:11 UTC** | `results/y3_training/` |
| Y4 | **Added to the protocol on 25 Dec, 22:09 UTC (D-058), before the first run of Y3.** The efficiency law for the 32 controllers that PPO produces in Y3: efficiency on the recordings of Y1, committed; then each controller scaled to one nat, and the frozen policy, on new starts | `configs/phase3/y4_trained.json`, `scripts/trained_law.py` | 402 | **complete, 26 Dec, 09:50 UTC**; all 32 controllers measured, predictions committed before any of them ran; controllers run from 07:12 UTC on 26 Dec with one worker, stopped at 08:03 after the eight frozen policies to go on with two; the container restarted at about 08:27 with 16 of 32 controllers done, resumed at 08:28 | `results/y4_trained/`, `results/y4_deploy/`, `results/y4_trained.json` |
| Y5 | **Added on 26 Dec, 04:34 UTC (D-059), after 14 of the 32 runs of Y3 were known and before the other 18 existed.** Does PPO walk at random? Its cost in nats, predicted as updates x KL limit x decisions per episode of the frozen policy, and the growth of its distance from the frozen noise, for the 18 unseen runs | `configs/phase3/y5_walk.json`, `scripts/walk.py`, prediction in `results/y5_walk/prediction.json` | 410 (Square mh), 411 | **complete, 26 Dec** | `results/y5_walk/outcome.json` |
| Y6 | **Added on 26 Dec, 04:34 UTC (D-059).** The same PPO with a KL limit that gives 30 nats per episode by the formula of Y5, on the four policies whose usual limit costs more than 100 nats; same seeds and starts as Y3, so runs are paired | `configs/phase3/y6_budget.json` | 410, 411 (paired with Y3) | **complete, 26 Dec, 10:28 UTC** (started 06:28); the container restarted at about 08:27 with 8 of 16 runs done, the two unfinished Can ph runs started again at 08:28 | `results/y6_budget/` |
| Y7 | **Registered 26 Dec, 12:58 UTC (D-060).** Steering in rounds on nine held-back policies: six rounds of 3 nats, 2,048 episodes each, every step predicted before it runs (H9, H10) | `configs/phase3/y7_rounds.json`, `scripts/path.py`, `scripts/rounds_judge.py` | 420 | **complete, 26 Dec, 22:19 UTC**; started 12:58. In round 2 of Lift e5000 the worker pool hung (idle workers, jobs without a result, 13:05 to 13:17); rounds 0 and 1 were saved, `scripts/path.py` now starts new processes for every step and stops with an error if one is lost; resumed at round 2 with the same seeds. Stopped by the two-hour limit at 15:17 UTC after round 1 of Walker2d at 17:17 after round 2 of Can U-Net, at 19:17 after round 4 of Square td20, and at 21:17 after round 3 of Square U-Net, resumed in the same minute each time | `results/y7_rounds/`, `results/y7_rounds.json` |
| Y8 | Control (D-060): the first judge of Y7 alone at 18 nats, on the starts of the last evaluation | the same, `scripts/one_big_step.py` | 420 | first group done, 26 Dec, 22:38 UTC; second group done, 27 Dec, 03:35 UTC | `results/y7_rounds_big/` |
| Y9 | PPO with the simulator steps that the six rounds recorded on Lift e5000 (1.32 million), Can ph (1.59) and Can mh (2.50), two settings, last evaluation compared with that of the rounds (H11, D-060). "usual": 328, 1,548 and 2,442 updates of 1,024 decisions, limit 0.01. "large": 200 updates, batches 1.6, 7.8 and 12.2 times as large with four minibatches each, limit 30 / (K T) | `configs/phase3/y9_long_ppo.json` (written 16:49 UTC on 26 Dec from Y7 by `scripts/long_ppo.py config`, before any run), `scripts/train_matrix.py`, `scripts/long_ppo.py judge` | 412 | **done 27 Dec, 01:30 UTC; H11 passes.** Started 22:38 UTC on 26 Dec. At 23:10 and 23:15 the kernel killed two workers for lack of memory: each kept up to 4,000 start states of 0.9 MB. The cache now holds 100 (the starts are recomputed from their seeds, so results do not change), a lost worker ends the job with an error, and the runs went on at 23:17 from their last evaluation. At 01:05 they were stopped after an evaluation and resumed, because of the two-hour limit | `results/y9_long_ppo/`, `results/y9_long_ppo.json` |
| Y10 | **Stopped 28 Dec, 03:10 UTC (D-072): two of six policies finished (Can ph 93.9%, Lift e5000 97.6%); H12 undecided.** **Paused 27 Dec, 05:14 UTC, in round 5 of Can mh, because X22 and X24 need the cores (D-067); it goes on later.** **Registered 26 Dec, 22:47 UTC (D-061).** The rounds on the six policies of the first group with a second seed (H12) | `configs/phase3/y10_repeat.json`, `scripts/path.py`, `scripts/rounds_judge.py` | 421 | running since 01:31 UTC on 27 Dec. At about 02:45 UTC on 27 Dec the container was restarted; Y10, X21 and the last policy of Y8 went on at 02:45 from their last finished round, with the same seeds | `results/y10_repeat/`, `results/y10_repeat.json` |
| Y11 | **Stopped 27 Dec, 05:13 UTC, after 1.25 million steps of Can mh `usual`; not continued (D-072).** The PPO runs of Y9 with a second seed (D-061) | `configs/phase3/y11_long_ppo_repeat.json` | 413 | running since 03:35 UTC on 27 Dec, beside Y10 because a core was free | `results/y11_long_ppo_repeat/` |
| Y12 | **Withdrawn 28 Dec, 03:10 UTC, before any run (D-072); H13 undecided.** **Registered 27 Dec, 04:20 UTC (D-065).** PPO with the simulator steps of the rounds on the three policies of the first group that Y9 leaves out: Lift e8000 (1.07 million), Walker2d (9.42), HalfCheetah (12.29); the same two settings (H13) | `configs/phase3/y12_ppo_more.json`, `scripts/long_ppo.py more` and `judge_more` | 412 | waits for free cores | `results/y12_ppo_more/`, `results/y12_ppo_more.json` |
| Y13 | **Registered 27 Dec, 04:54 UTC (D-066).** The rounds on policies that see through a camera: all three released MLP image policies for one arm (Lift, Can, Square), same algorithm and settings as Y7; the critic sees the policy's 128 visual features and the arm's own state, never the poses of objects (H14, H15) | `configs/phase3/y13_camera.json`, `scripts/path.py`, `reframe/fastsim/vision.py`, `reframe/generators/image_policies.py` | 422 | **withdrawn 28 Dec, 03:05 UTC, before any run (D-071); Y15 takes its place** | `results/y13_camera/` |
| Y14 | **Registered 28 Dec, 02:34 UTC (D-069), before any run.** The final algorithm (`pull` of X47, unchanged settings) against PPO on the nine held-out policies of Y7, 1.0 million simulator steps each, three seeds, two PPO variants as in Y9 (H16 to H19; H20 was added at 02:49 UTC, D-070). All final controllers, the frozen policy and the frozen policy with noise scales 0.7 and 0.5 are scored on the same 1,024 new initial states (seed 44000). Learning curves are drawn beside the published ones of DSRL and DPPO for Lift e5000, Walker2d and HalfCheetah | `configs/phase3/y14_ours.json`, `y14_ppo.json`, `y14_final.json`, `scripts/iterate.py`, `scripts/train_matrix.py`, `scripts/final.py`, `scripts/judge_y14.py`, `scripts/y14_table.py` | 430, 431, 432 | started 02:34 UTC | `results/y14_ours/`, `results/y14_ppo/`, `results/y14_final/`, `results/y14.json` |
| Y15 | **Registered 28 Dec, 03:05 UTC (D-071), before any run.** The final algorithm, with the settings of Y14, and PPO in both variants on the three released policies that see through a camera, 1.0 million simulator steps, three seeds; scoring on 1,024 new initial states (seed 45000) (H21, H22) | `configs/phase3/y15_ours.json`, `y15_ppo.json`, `y15_final.json`, `scripts/stage_y15.py` | 440, 441, 442; lengths 357 | waits for Y14 | `results/y15_ours/`, `results/y15_ppo/`, `results/y15_final/`, `results/y15.json` |
| X23 | Success of the frozen image policies, 48 episodes each (exploratory, 27 Dec, 04:38 to 04:53 UTC): Lift 81%, Can 88%, Square 12%; with the reflection of the floor drawn: Can 90%, Square 10%. Fast rendering takes 12 ms per wrist image instead of 64 | scratch script, `tests/fastsim/test_vision.py` | 337 | done | here |
| X24 | Exploratory, registered 27 Dec, 05:22 UTC (D-067). Does iterative steering improve when it reuses the rollouts of all iterations? 24 iterations of 512 rollouts, as many rollouts as X18 (12,288), on three development policies; steps of 3 or 8 nats; with and without learning the noise scale; without reuse as the control. Tested on the 2,048 starts of X18. Expected: with reuse Can e5000 ends above the 88% of X18, Hopper above 1,656, Square td100 above 58%; 8 nats better than 3; learning the scale helps only on Hopper; without reuse no better than X18 | `configs/phase3/x24_iterate.json`, `scripts/iterate.py`, `reframe/luck/iterate.py` | 340 | **Can stopped by me at 06:31 UTC after 10 and 10 of 25 evaluations, because the result was clear; the other policies not started, see X26.** Success in percent on 512 rollouts, 3 nats: 43.9, 59.6, 70.7, 76.2, 84.2, 83.6, 84.6, 86.1, 83.2, 82.6; 8 nats: 43.9, 60.9, 75.4, 75.0, 80.5, 75.4, 78.3, 70.3, 75.0, 74.4. Reuse makes the first iterations about twice as data-efficient (84% after 2,560 rollouts, X18 needed 6,144), but it levels off below the 88% of X18; **8 nats are worse, against my expectation**. Running since 05:22 UTC on 27 Dec | `results/x24_iterate/`, `results/x24_iterate_test/` |
| X25 | Offline comparison of critic designs on recordings of development policies (exploratory, 27 Dec, 05:18 to 05:42 UTC). Learning the noise scale: Hopper 0.056 to 0.063, Can e5000 0.050 to 0.048, Square td100 0.003 to 0.001. Square td100, horizon of the advantage 4 to 128 steps, longer training, larger networks: 0.002 to 0.008, all within the uncertainty. A critic on actions, distilled into a noise controller, on Can e5000: critic 0.111, distilled mean 0.054, distilled mean and scale 0.058, direct fit 0.050; the loss is due to the restriction to a Gaussian controller, so the direct fit is kept. **By mistake the last test was also started on Can mh, a held-out policy; it was stopped after 11 minutes and its output was not read**. Settings of the direct fit on Can e5000, Can e8000 and Hopper (1,024 or 1,536 rollouts): 15 instead of 6 epochs for the value function are better on all three (0.057 / 0.017 / 0.050 against 0.049 / 0.016 / 0.027); the best horizon of the advantage is 4 to 8 steps on Can and 32 to 64 on Hopper; the size of the networks, the number of epochs and the regularisation matter little. Advantages, 512 rollouts of Can e5000 and Hopper, 1,536 of Can e8000 (27 Dec, 07:35 UTC): generalised advantage estimation with factor 0.9 instead of a fixed horizon of 16 steps raises the efficiency of the mean shift from 0.037 to 0.056 on Hopper and from 0.024 to 0.031 on Can e5000, that of the action critic from 0.074 to 0.083 on Can e8000 (Can e5000: factor 0 is best there, 0.084 against 0.064 for 16 steps); averaging four shift networks gives about 10% more; ten value networks on random subsets are slightly better than four folds on Can and equal on Hopper. Forms of the critic on candidates (27 Dec, 08:50 UTC; 512 rollouts, factor 0.9): network on the action 0.075 on Can e5000 and 0.018 on Hopper; the same with its last layer started at zero 0.077 and 0.029; plus a term linear in the noise 0.069 and 0.055. The best factor of the advantage estimate with the last form: 0.5 on Can (0.097, against 0.058 with 0.95), 0.95 on Hopper (0.063 against 0.012 with 0.5; with 1,536 rollouts 0.087 against 0.025). Averaging networks for two factors loses part of the gain. On Square td100 all efficiencies stay below 0.005 with 1,536 rollouts | scratch scripts | - | done | here |
| X26 | Exploratory, registered 27 Dec, 06:31 UTC (D-068). Iterative steering by selection: in every decision the frozen policy proposes 32 action chunks and a critic, fitted to the rollouts of all iterations, decides which one is executed. 24 iterations of 512 rollouts on three development policies, steps of 3 or 8 nats. On 27 Dec, 07:03 UTC, the run with 8 nats was stopped after it had fallen from 67.4 to 59.2% in the second iteration, and a third setting was added: 6 iterations of 2,048 rollouts with 3 nats, for a direct comparison with X18. Expected: Can e5000 above 90%, Hopper no better than X18, Square td100 above 65% | `configs/phase3/x26_select.json`, `scripts/iterate.py`, `reframe/luck/select.py` as of commit 4eb9f9b (fixed horizon of 16 steps, 15 epochs for the value function; later commits replace both) | 341 | **The runs on Can stopped by me at 08:53 UTC, because the result was clear and X27 improves the critic; Square and Hopper were not started with this version.** Success in percent, 512 rollouts per evaluation, 3 nats: 41.6, 65.2, 68.6, 69.3, 82.2, 90.0, 94.5, 95.5, 94.5, 94.9. **Expected above 90%: yes, after 2,560 rollouts (0.4 million steps); about 95% from 3,072 on.** 8 nats: 41.6, 67.4, 59.2. 2,048 rollouts per iteration, 3 nats: 41.7, 76.4. Running since 06:31 UTC on 27 Dec | `results/x26_select/`, `results/x26_select_test/` |
| X27 | Exploratory, registered 27 Dec, 08:53 UTC. X26 with an improved critic: starts at zero, has a term linear in the noise, and in the first four iterations the factor of the advantage estimate (0.5, 0.8 or 0.95) is chosen by the cross-validated efficiency. All four development policies. Expected after 12,288 rollouts: Can e5000 95 to 97% and 90% after at most 2,560 rollouts; Can e8000 above 85%; Hopper above 2,000 (version 1: 1,656); Square td100 above 65% (version 1: 58%; 55%) | `configs/phase3/x27_select.json`, `scripts/iterate.py`, `reframe/luck/select.py` | 342 | Restarted at 08:56 UTC on 27 Dec, before any result was looked at, because the candidates are now decoded three to four times faster (`reframe/generators/fast.py`). **Stopped by me at 09:41 UTC because of a flaw: the value function got its inputs without standardisation and learned far too slowly (efficiency 0.032 instead of 0.089 on 512 recorded rollouts of Can e5000; with version X26 the inputs were standardised).** Scores until then, one evaluation per 512 rollouts: can_dppo_e5000: 43.9, 62.3, 76.0, 80.1; can_dppo_e8000: 77.1, 89.5, 90.2, 89.1, 86.9; hopper: 1164, 1285, 1352, 1407, 1497; square_dsrl_td100_e3000: 50.6, 46.3. Running since 08:53 UTC on 27 Dec | `results/x27_select/`, `results/x27_select_test/` |
| X28 | Exploratory, registered 27 Dec, 09:01 UTC. The variant of DSRL that the authors use for these tasks (DSRL-NA): a critic on actions is distilled into a critic on the noise, which trains the actor. Hopper with the authors' settings (layers of 128 units, 20 + 10 gradient steps per 32 simulator steps) for 1 million steps; Can e5000 with layers of 256 instead of 2,048 units, because larger ones are not feasible without a GPU, for 0.6 million steps. Expected: Hopper reaches at least 2,000 (their Figure: about 3,000), Can at least 70% | `configs/phase3/x28_dsrl_na.json`, `scripts/dsrl_matrix.py`, `reframe/luck/dsrl_na.py` | 343 | Started 27 Dec, 10:39 UTC (Hopper) and 11:13 UTC (Can). Hopper paused by me at 13:24 UTC after 0.43 million steps, because it is flat near 3,000 since 0.3 million and the core is needed; it resumes. Scores so far: Hopper 1,165 (0), 1,684 (0.1 M), 2,593 (0.2 M), 3,024 (0.3 M), 3,000 (0.4 M); Can e5000 41.0 (0), 13.5 (0.06 M), 12.0 (0.12 M). **Can stopped by me at 14:00 UTC: our training episodes ended at success, those of the authors do not.** Their environment (DPPO's wrapper) never reports the end of an episode at success; it runs to the time limit with reward 0 while the task is solved, so that many recorded states are solved ones. Ours left one per episode. Their published curve on Can dips to about 30% and is back at 50% after 0.1 million steps. X34 repeats Can with this corrected. Hopper is not affected and matches the published curve (about 2,900 after 0.3 million steps) | `results/x28_dsrl_na/` |
| X29 | Exploratory, registered 27 Dec, 09:41 UTC. X27 with standardised inputs for all networks, value networks of 64 instead of 128 units (as good on the recordings, half the time) and 4 instead of 5 folds. Expected after 12,288 rollouts, as for X27: Can e5000 95 to 97% and 90% after at most 2,560 rollouts; Can e8000 above 95%; Hopper above 2,000 (version 1: 1,656); Square td100 above 65% (version 1: 58%; 50%) | `configs/phase3/x29_select.json`, `scripts/iterate.py`, `reframe/luck/select.py`, `value.py` | 344 | Can e8000 paused by me at 10:39 UTC and Can e5000 and Hopper at 11:12 UTC, because their results are clear and the cores are needed for X28 and X30; Square paused at 11:23 UTC for X31. Scores, with the simulator steps used so far in brackets: can_dppo_e5000: 43.4 (0.13 M), 66.8 (0.25 M), 82.0 (0.35 M), 92.0 (0.46 M), 94.5 (0.56 M), 95.9 (0.66 M), 97.9 (0.76 M), 98.4 (0.85 M), 98.2 (0.95 M); hopper: 1174 (0.20 M), 1321 (0.41 M), 1399 (0.64 M), 1519 (0.89 M), 1656 (1.17 M), 1809 (1.47 M), 1937 (1.79 M), 2013 (2.12 M), 2064 (2.47 M), 2100 (2.82 M); can_dppo_e8000: 78.7 (0.11 M), 86.1 (0.21 M), 93.2 (0.30 M), 97.1 (0.38 M), 97.3 (0.47 M), 99.0 (0.55 M); square_dsrl_td100_e3000: 49.2 (0.17 M), 55.5 (0.32 M), 55.7 (0.48 M), 64.6 (0.62 M), 65.2 (0.77 M), 71.9 (0.90 M). Running since 09:41 UTC on 27 Dec | `results/x29_select/`, `results/x29_select_test/` |
| X30 | Exploratory, registered 27 Dec, 11:12 UTC. X29 with (1) iterations of 64,000 simulator steps instead of 512 rollouts, so that robots with long episodes learn as often as others (the first iteration has 256 rollouts), (2) a critic that is trained further in every iteration instead of from scratch, 2,000 gradient steps each. On the rollouts of X29 on Hopper, 1,000 further steps gave a correlation of 0.22 on held-out rollouts, 3,000 steps from scratch 0.20, 8,000 steps 0.26. 24 iterations, about 1.55 million steps. Expected: Hopper above 2,400 at the end and above the scores of X29 at equal steps (60%); Can e5000 at least 95% after 0.7 million steps and at least 97% at the end | `configs/phase3/x30_select.json`, `scripts/iterate.py`, `reframe/luck/select.py` | 345 | Offline on its Hopper rollouts (iteration 1, cross-validated correlation; stopped by me at 12:20 UTC before the other iterations): critic as used 0.380, value function fitted to the last iteration only 0.355, to the last 512 rollouts 0.380, critic learned by temporal differences from all rollouts (4,000 steps, discount 0.99) 0.022. Temporal differences are not used. Hopper paused by me at 12:31 UTC after iteration 15, because X32 is faster and needs the core; it resumes later: 1197 (0.10 M), 1329 (0.17 M), 1436 (0.24 M), 1562 (0.31 M), 1685 (0.38 M), 1831 (0.45 M), 1918 (0.52 M), 2081 (0.59 M), 2097 (0.65 M), 2187 (0.72 M), 2230 (0.79 M), 2356 (0.85 M), 2346 (0.92 M), 2358 (0.98 M), 2547 (1.05 M), 2550 (1.12 M). Running since 11:12 UTC on 27 Dec | `results/x30_select/`, `results/x30_select_test/` |
| X31 | Exploratory, registered 27 Dec, 11:23 UTC. X30 with larger steps: 12 or 40 instead of 3 nats per rollout and iteration. Reason: DSRL-NA (X28) reaches 1,684 on Hopper after 0.1 million steps, and 3 nats are only about 0.03 nats per decision there. With candidates of the frozen policy a wrong critic costs less than with a mean shift, because it can only choose among actions that this policy proposes. Expected: on Hopper both faster than 3 nats, above 2,400 after 1 million steps for at least one (55%); on Can e5000 12 nats about as good as 3, 40 nats worse in the first iterations | `configs/phase3/x31_steps.json`, `scripts/iterate.py` | 346 | Hopper with 12 nats, stopped by me at 12:02 UTC because it had levelled off: 1146 (0.10 M, 0 nats), 1419 (0.17 M, 11 nats), 1492 (0.24 M, 40 nats), 1706 (0.31 M, 89 nats), 1879 (0.39 M, 144 nats), 1968 (0.45 M, 197 nats), 2113 (0.52 M, 262 nats), 2079 (0.59 M, 308 nats). The prediction (above 2,400 after 1 million steps) failed for 12 nats. Reason found: choosing among 32 candidates costs at most log 32 = 3.5 nats per decision, and at iteration 7, 44% of the decisions were above 2.0 (18% above 3.0). The runs with 40 nats and on Can were not started, because more nats meet the same limit; X32 removes it. Was running since 11:23 UTC on 27 Dec | `results/x31_steps/` |
| X32 | Exploratory, registered 27 Dec, 12:02 UTC. X31 with 12 nats and shifted proposals: the part of the critic that is linear in the noise is applied by moving the mean of the proposals, which is exact and has no limit of log n nats; the rest by selection as before (each noise coordinate moved by at most 3 standard deviations). Expected: Hopper does not level off near 2,100 and is above 2,400 after 1 million steps (60%); it is still slower than DSRL-NA (2,593 after 0.2 million steps). Can e5000 with 12 nats at least 95% after 0.7 million steps (65%) | `configs/phase3/x32_shift.json`, `scripts/iterate.py`, `reframe/luck/select.py` | 347 | Can e5000, stopped by me at 13:23 UTC: 41.4 (0.07 M, 0 nats), 75.4 (0.12 M, 17 nats), 86.5 (0.17 M, 36 nats), 84.8 (0.24 M, 94 nats), 95.9 (0.30 M, 95 nats), 90.5 (0.36 M, 174 nats), 90.1 (0.43 M, 264 nats), 82.0 (0.50 M, 457 nats). Fast at first and then worse, while the cross-validated efficiency is about zero: steps of 12 nats without evidence do harm. The prediction for Can (at least 95% after 0.7 million steps) failed. Hopper (finished 27 Dec, 13:43 UTC): 1181 (0.10 M, 0 nats), 1364 (0.17 M, 12 nats), 1633 (0.25 M, 47 nats), 2051 (0.33 M, 125 nats), 2470 (0.41 M, 252 nats), 2755 (0.48 M, 435 nats), 2755 (0.54 M, 628 nats), 2736 (0.61 M, 835 nats), 2807 (0.68 M, 1061 nats), 2809 (0.74 M, 1297 nats), 2814 (0.80 M, 1501 nats), 2848 (0.87 M, 1734 nats), 2832 (0.93 M, 2067 nats), 2860 (1.00 M, 2316 nats), 2817 (1.06 M, 2587 nats), 2729 (1.13 M, 2798 nats), 2562 (1.19 M, 2929 nats), 2532 (1.25 M, 3166 nats), 2521 (1.32 M, 3385 nats), 2349 (1.38 M, 3425 nats), 2332 (1.44 M, 3569 nats), 2447 (1.51 M, 3960 nats), 2237 (1.57 M, 3919 nats), 2398 (1.63 M, 4319 nats), 2408 (1.70 M, 4529 nats). It rises to 2,860 and then falls to 2,408, also while the efficiency is about zero. Above 2,400 after 1 million steps, as predicted, and much faster than without the shift. Square not started, replaced by X33. Ran from 12:02 UTC on 27 Dec | `results/x32_shift/` |
| X33 | Exploratory, registered 27 Dec, 13:23 UTC. How large should each step be? X32 with three rules: `law`, min(12, 480 R2) nats, where R2 is the cross-validated efficiency of the change (this maximises the predicted gain minus sd/31 per nat); `guard`, 12 nats if R2 is positive and none otherwise; `fixed3`, always 3 nats. First on Can e5000 and Hopper; the best rule then on Square td100 and Can e8000. Best means the higher mean of the last 8 iterations, both robots weighted equally after dividing by the frozen score. Expected: `law` is best, reaches at least 95% on Can and at least 2,700 on Hopper, and loses at most 3% of its best score by the end; `guard` still drifts (it steps in half of the iterations without evidence); `fixed3` is stable but slower on Hopper | `configs/phase3/x33_step_rule.json`, `scripts/iterate.py` | 348 | Stopped by me at 14:35 UTC, because three flaws of the step rule showed. Can e5000, `law`: 39.8 (0.07 M, 0 nats), 76.7 (0.12 M, 15 nats), 88.9 (0.18 M, 35 nats), 88.1 (0.24 M, 35 nats), 96.5 (0.30 M, 47 nats), 96.9 (0.36 M, 84 nats), 97.5 (0.43 M, 131 nats), 98.9 (0.49 M, 130 nats), 94.3 (0.56 M, 265 nats), 88.2 (0.63 M, 431 nats). Can e5000, `guard`: 39.8 (0.07 M, 0 nats), 76.7 (0.12 M, 15 nats), 89.2 (0.18 M, 45 nats), 86.3 (0.24 M, 50 nats), 88.1 (0.31 M, 70 nats), 95.1 (0.37 M, 110 nats), 95.6 (0.43 M, 105 nats). Hopper, `law`: 1143 (0.10 M, 0 nats), 1399 (0.17 M, 12 nats), 1484 (0.24 M, 32 nats), 1816 (0.32 M, 87 nats), 2220 (0.40 M, 162 nats), 2505 (0.47 M, 253 nats), 2812 (0.54 M, 452 nats), 2775 (0.61 M, 443 nats), 2755 (0.67 M, 504 nats), 2750 (0.74 M, 641 nats), 2671 (0.80 M, 816 nats), 2492 (0.86 M, 793 nats), 2596 (0.93 M, 800 nats), 2587 (0.99 M, 829 nats), 2590 (1.06 M, 829 nats), 2538 (1.12 M, 870 nats). `fixed3` had not started. By mistake the three runs went on until 14:43 UTC, from 14:36 on partly with the corrected code; the iterations of those minutes are not used, and the lists above end before them. Very fast rises (Can 96.5% after 0.33 million steps), then losses: the prediction that `law` loses at most 3% of its best score failed. Flaws: (1) the cost of a step was estimated from the 32 candidates; when earlier changes make the selection prefer one candidate, the estimate is too low, and steps of 12 nats really cost 24 to 29; (2) at 98.9% success the efficiency comes from two or three failures, and the rule still took 12 nats although only 1.1 points were left to gain; (3) without a signal the squared correlation of N rollouts is 1/N on average, not zero. Ran from 13:23 UTC on 27 Dec | `results/x33_step_rule/` |
| X35 | Exploratory, registered 27 Dec, 14:35 UTC. X33 with the three flaws corrected: the shift counts with its exact cost; the step is min(12, 480 (R2 - 1/N) min(1, Var(y) / Var of the frozen policy)) nats, which is the best step when every nat must bring at least 1/31 standard deviation of the frozen policy's outcome. Compared with `fixed3`, always 3 nats (exact cost as well). Can e5000 and Hopper with both rules, then Square td100 and Can e8000 with `law`. Expected: `law` reaches at least 96% on Can within 0.5 million steps (70%) and ends within 3 points of its best score (75%); on Hopper at least 2,700 and an end within 5% of its best score (55%); `fixed3` is slower on both (80%) | `configs/phase3/x35_step_rule.json`, `scripts/iterate.py`, `reframe/luck/select.py` | 350 | Ran from 14:43 UTC on 27 Dec. Square was stopped at 15:38 UTC: 46.1% (0), 55.8% (0.08 M), 53.8% (0.14 M), 53.1% (0.21 M); in three of the four iterations the rule took no step, because about 220 rollouts are too few to see an efficiency below 0.01. Can e5000 and Hopper paused at 15:42 UTC, the two-hour limit of a background run; they continue after the runs of X36, to about 1.0 million steps, the length of X36. `fixed3` and Can e8000 are not run here but in X36. | `results/x35_step_rule/` |
| X36 | Exploratory, registered 27 Dec, 15:38 UTC, before any run. The step rule of X35 with an efficiency pooled over the newest four iterations: the correlations are averaged, then squared, and N counts the rollouts of all four. Reason: over the 116 recorded steps of X29 to X35 the correlation between estimated and realised gain is 0.41 with the newest iteration and 0.64 with four (`scripts/pooling.py`). 16 iterations, about 1.0 million simulator steps. `pooled` on Square td100, Hopper, Can e5000 and Can e8000; `fixed3` (always 3 nats) on Hopper, Can e5000 and Square td100. Criterion for the final rule: higher mean score of the last 8 iterations, divided by the score of the frozen policy, averaged over the three policies that both rules run. Expected: `pooled` wins (65%); Square at least 65% at the end (55%); Can e5000 at least 96% within 0.5 million steps (65%); Hopper at least 2,700 within 1.0 million (60%); `pooled` ends within 3 points (Can) and 5% (Hopper) of its best score (70%) | `configs/phase3/x36_pooled.json`, `scripts/iterate.py` | 351 | `pooled` on Square td100 finished: 46.1 (0.00), 53.3 (0.08), 57.8 (0.14), 62.7 (0.21), 62.4 (0.27), 61.7 (0.33), 72.9 (0.40), 69.6 (0.46), 78.5 (0.52), 76.7 (0.58), 78.7 (0.65), 77.4 (0.71), 78.5 (0.78), 77.8 (0.84), 86.3 (0.90), 88.1 (0.96), 88.9 (1.02 million steps); that prediction (at least 65%) held. Can e5000 so far 97.0% at 0.43 and 96.7% at 0.81 million (prediction held). Running since 15:38 UTC on 27 Dec; Hopper paused at 16:14 UTC after iteration 3 to let X38 run first | `results/x36_pooled/` |
| X37 | Exploratory, registered 27 Dec, 15:57 UTC, before any run. `pooled` of X36 without the limit of 12 nats, same seed, so that iteration 0 is identical. Reason: in the first five iterations on Hopper the rule asked for 17 to 30 nats and got 12 or less; without the limit the method also has one setting less. Seen before the registration: X36 after one or two iterations. Hopper, Can e5000, then Square td100. The final rule is chosen among `pooled`, `uncapped` and `fixed3` with the criterion of X36. Expected: Hopper at least 2,700 within 0.5 million steps (55%); Can at least 96% within 0.4 million steps and an end within 3 points of its best score (55%); `uncapped` has the higher criterion value of the two (55%) | `configs/phase3/x37_uncapped.json`, `scripts/iterate.py` | 351 | not run: X38 and the improved value function of X39 made it obsolete before it started | `results/x37_uncapped/` |
| X38 | Exploratory, registered 27 Dec, 16:14 UTC, before any run. Larger steps: as `uncapped` of X37 with the constant 2,000 instead of 480 (`k2000`), and the same with iterations of 32,000 instead of 64,000 steps, 128 instead of 256 first rollouts and the efficiency pooled over eight iterations (`k2000_short`). Reasons: (1) The constant 480 says that a nat must bring 1/31 standard deviation. In X32, steps taken without any efficiency lost 452 points of return on Hopper in ten steps and 14 points of success on Can in three; at the real size of these steps, about 25 nats, that is roughly 1/150 and 1/300 standard deviation per nat. The constant 2,000 corresponds to 1/63. (2) The published curves of DSRL for the same checkpoints (`results/published/dsrl.json`, read exactly from the vector figures) are much faster on the walking robots: Hopper 2,061 after 0.1 and 2,510 after 0.2 million steps. Same seed as X36 and X37. Hopper, Can e5000, then Square td100. **Criterion for the choice of the step rule among X36 to X38, fixed now:** the average score over the first 1.0 million simulator steps (area under the curve), divided by the score of the frozen policy, averaged over Hopper, Can e5000 and Square td100, because the published methods differ mostly in speed; the criterion registered in X36 is reported as well. Expected: `k2000` reaches 2,700 on Hopper within 0.4 million steps (50%) and 95% on Can within 0.3 million (55%); it has a higher area than `pooled` (65%); `k2000_short` is faster than `k2000` (50%) | `configs/phase3/x38_larger.json`, `scripts/iterate.py` | 351 | Hopper with `k2000` finished: 1168 (0.00 M), 1477 (0.10 M), 1983 (0.18 M), 2418 (0.26 M), 2435 (0.34 M), 2457 (0.41 M), 2436 (0.48 M), 2258 (0.54 M), 2276 (0.60 M), 2381 (0.66 M), 2383 (0.73 M), 2315 (0.80 M), 2315 (0.86 M), 2287 (0.92 M), 2456 (0.99 M), 2435 (1.06 M), 2385 (1.12 M). Much faster than `pooled` (1,409 after 0.17 M), but level from 0.26 M on; the prediction of 2,700 within 0.4 M failed. From then on 5 to 10% of the rollouts fall early, only about 80 rollouts fit into an iteration, and the estimated efficiency is zero. Can with `k2000` had run for eight minutes (first rollouts only, no result) when the queue stopped at 17:42 UTC; it and the other runs are not continued, because X39 replaces the critic | `results/x38_larger/` |
| X39 | Exploratory, registered 27 Dec, 17:42 UTC, before any run. Two changes, both found with recorded rollouts only. (1) `precise`: the efficiency is estimated decision by decision (score of the critic times advantage estimate with factor 0.95) instead of from whole rollouts. Over 17 recorded iterations of X36 and X38 its average is close to that of the correlation on Hopper (0.087 against 0.086) and Square (0.051 against 0.054) and higher on Can (0.123 against 0.088, inside the noise of five iterations); its standard error is smaller: 0.044 against 0.099, 0.031 against 0.068, and 0.042 against 0.057. Factor 0.8 would be more precise still but reads clearly higher on Hopper (0.134) and Can (0.152), so 0.95 is used. The square of the standard error replaces 1/N. (2) `value_knows`: the value function learns from all rollouts and is told the mean score of the controller that made them. In iteration 3 of X38 on Hopper it explains 82% instead of 63% of the variance of the return still to come, and the critic trained with it correlates at 0.31 instead of 0.17 with the outcome; in iteration 4 neither critic shows any efficiency (-0.01 and -0.08). The recorded rollouts are those of X38 and X36, so this evidence is not independent of the choice. No limit on the step, constant 2,000 (`k2000`) or 480 (`k480`), efficiency pooled over four iterations, iterations of 64,000 steps, 16 iterations. Same seed as X36 to X38. Hopper, Square td100, Can e5000; the better rule also on Can e8000. Criterion for the final rule as fixed in X38 (area under the curve over 1.0 million steps), among `pooled` of X36, `k480` and `k2000`. Expected: `k2000` reaches 2,700 on Hopper within 0.4 million steps (65%) and 2,900 within 1.0 million (50%), 95% on Can within 0.3 million (65%), 80% on Square within 0.6 million (55%); it has a larger area than `k480` (70%) | `configs/phase3/x39_knows.json`, `scripts/iterate.py`, `reframe/luck/select.py`, `reframe/luck/value.py` | 351 | 19:42 UTC: `k2000` on Hopper finished (score, million steps): 1168 (0.00), 1468 (0.10), 2077 (0.18), 2680 (0.27), 2722 (0.35), 2791 (0.42), 2713 (0.49), 2606 (0.55), 2743 (0.61), 2677 (0.68), 2715 (0.75), 2636 (0.81), 2650 (0.87), 2481 (0.94), 2671 (1.00), 2596 (1.07), 2536 (1.13); the first prediction held (2,680 at 0.27, 2,722 at 0.35), 2,900 was missed. `k2000` on Can e5000 finished: 45.3 (0.00), 67.2 (0.06), 90.2 (0.12), 89.4 (0.18), 94.8 (0.24), 93.2 (0.30), 96.5 (0.37), 97.1 (0.43), 97.1 (0.49), 96.5 (0.56), 95.7 (0.62), 98.3 (0.69), 97.7 (0.75), 97.7 (0.81), 97.2 (0.88), 97.7 (0.94), 98.3 (1.01); 95% within 0.3 million was just missed (94.8). `k2000` on Square td100 finished: 46.1 (0.00), 58.9 (0.08), 51.6 (0.14), 59.0 (0.21), 61.8 (0.27), 65.5 (0.33), 63.8 (0.39), 70.4 (0.46), 69.7 (0.52), 69.7 (0.58), 76.5 (0.65), 77.9 (0.71), 78.0 (0.77), 72.8 (0.84), 67.6 (0.90), 72.7 (0.97), 63.6 (1.03): the prediction of 80% within 0.6 million failed, and it lost 14 points at the end (see X42). The runs with `k480` are not continued (Square had reached iteration 1 or 2, nothing on Can and Hopper): the registered rule of X40 chose the constant 2,000, and X43 changes the direction of the step. Started 17:42 UTC on 27 Dec | `results/x39_knows/` |
| X40 | Exploratory, registered 27 Dec, 18:11 UTC, before the runs. How much one step gains as a function of its size. Reason: on Can the first step of X39 (88 nats) reached 67.2%, while 12 nats had reached 77.0% in X36 from the same first rollouts; the next step (56 nats) reached 90.2%. On Hopper large steps are clearly better. Method: the newest critic of six recorded iterations of X39 `k2000` (Can e5000 iterations 0 and 1, Hopper 0 and 2, Square td100 0 and 2) is applied with 0, 3, 12, 50 and 200 nats; every version is evaluated on the same new initial states (400 rollouts, Hopper 200). The gain predicted by the law is recorded next to it. **Decision, fixed now:** candidate rules are the constants 480 and 2,000, each with and without the limit `certain`: on tasks with a success rate p, never more than the budget at which the law already predicts success in every rollout, (1 - p) / (2 p R2). For every point, the measured gain at the budget of a rule (linear interpolation in log(1 + nats)) is divided by the largest measured gain of the point; the rule with the highest average is proposed for the final algorithm. If this is a rule with the limit, complete runs with it follow (seed 351) and the criterion of X38 decides. A first check of the script with 16 rollouts was seen before this entry (Hopper iteration 2: 2,118 to 2,652 with 50 nats; Can iteration 0: 44% to 88% with 50 nats). Expected: on Can iteration 0 the best size is 12 or 50 and 200 is worse than 50 (70%); on Hopper 50 or 200 is best at both points (75%); beyond 12 nats the gain is smaller than the law predicts at four or more of the six points (85%); a rule with the limit is chosen (55%) | `configs/phase3/x40_step_response.json`, `scripts/step_response.py` | 352 | Finished. Score with 0, 3, 12, 50, 200 nats: Can iteration 0: 48.0, 63.8, **78.2**, 73.2, 36.0; Can iteration 1: 64.0, 74.5, 84.5, **85.2**, 75.2; Hopper iteration 0: 1,166, 1,280, 1,327, 1,394, **1,559**; Hopper iteration 2: 2,123, 2,393, 2,456, **2,744**, 2,711; Square iteration 0: 49.0, 48.8, **57.0**, 56.0, 51.2; Square iteration 2: 60.2, 60.2, 63.2, **64.0**, 57.8. Share of the best measured gain reached by the rules: 480: 0.51, 480 with limit 0.49, 2,000: 0.74, **2,000 with limit 0.82, chosen by the registered rule**. Predictions: Can iteration 0 best at 12 and 200 worse than 50 held; Hopper best at 50 or 200 held; smaller gain than the law beyond 12 nats at four or more points held; a rule with the limit was chosen, held | `results/x40_step_response/` |
| X41 | Exploratory pilot, registered 27 Dec, 18:52 UTC, before any run. Is the full noise of our controllers what limits them? X39 on Hopper levels off near 2,700, the published DSRL curve reaches 3,031. Our controllers draw their candidates from a normal distribution with a learned mean and always standard deviation 1. The pilot repeats trained controllers of X39 `k2000` (Hopper after 5 and 16 iterations, Square td100 after 7, Can e5000 after 2) with standard deviations 1, 0.7, 0.4 and 0 around the same mean, on the same new initial states (200 to 300 rollouts). If a smaller value improves Hopper by at least 100 points of return at either controller, the critic gets a quadratic term in the noise, which changes the standard deviation exactly as the linear term moves the mean, and a complete run is registered. Expected: Hopper improves by at least 100 with 0.7 or 0.4 (60%); Square and Can change by less than five points with 0.7 (60%); 0 is worse than 1 on Can and Square (60%) | `configs/phase3/x41_smaller_noise.json`, `scripts/smaller_noise.py` | 353 | Score with noise 1, 0.7, 0.4, 0: Hopper after 5 iterations 2,672, **2,830**, 2,556, 2,146; Hopper after 16 iterations 2,627, **2,741**, 2,573, 844; Square after 7 iterations 69.0, 71.0, 50.0, 17.7; Can after 2 iterations **89.3**, 83.7, the rest not run (stopped at 20:34 UTC for X44). The first prediction held (158 and 114 points); Can changed by more than five points, so the second failed; the third held on Square. **Change of plan:** the quadratic term is not built. Going from 1 to 0.7 on Hopper costs about 270 nats per episode for 0.3 standard deviations, an efficiency of about 0.0002, so the step rule would never choose it (an offline check in D-067 had found the same). Instead the noise scale is measured directly, either for the finished controller (option `deploy` in `scripts/iterate.py`) or for the policy from which steering starts (X44) | `results/x41_smaller_noise/` |
| X42 | Exploratory pilot, registered 27 Dec, 20:10 UTC, before any run. Why X39 on Square td100 fell from 78.0% (0.77 million steps) to 63.6% (1.03). The budgets of its steps sum to about 64 nats, but the controller ended 222 nats from the frozen policy (X36: 59 nats and 88.9%); one step with a budget of 2.9 nats moved it 46 nats further. The controller is the sum of the critics of all iterations, and every critic starts from the previous one, so their errors point in the same direction and add up; nothing ever removes them. The pilot takes finished controllers (Square after 16 iterations of X39 and of X36, Hopper after 16 and Can after 5 iterations of X39) and evaluates them with all weights scaled by 0.5 or 0.25 (`all`), and with only the newest critic, which gets 1, 0.5 or 0.25 of the total weight (`newest`), on the same new initial states. Expected: on Square (X39) at least one variant beats the controller by 8 points (70%); `newest` with 0.5 is at least as good as `all` with 0.5 on Square and Hopper (55%). Use: if a variant is clearly better, the algorithm gets a term that pulls the controller back to the frozen policy, or replaces the sum by the newest critic, and a complete run is registered | `configs/phase3/x42_reweight.json`, `scripts/reweight.py` | 354 | Hopper (X39, 1,206 nats from the frozen policy, 2,589): `all` 0.5 gives 2,696 at 393 nats, 0.25 gives 2,223; `newest` 1, 0.5, 0.25 give 2,134, 2,070, 1,975. Square (X39, 201 nats, 69.3%): **`all` 0.5 gives 82.0% at 53 nats, `newest` 0.5 gives 82.3% at 92 nats**. The first prediction held (13 points); the second held on Square only. Consequence: the direction of every step becomes the critic minus b times the log-ratio of the current controller and the frozen policy, with the constant b of the step rule (`fade`, THEORY.md section 12); averaging over iterations is kept, because `newest` is worse on Hopper. Can (X39, after 5 iterations, 140 nats, 96.7%): `all` 0.5 gives **98.0% at 37 nats**, `newest` 1 and 0.5 give 91.3 and 96.0. `newest` 0.25 and `all` 0.25 on Square (X39): 74.3% and 76.3%; `newest` 1: 72.7%. Square (X36, 61 nats, 88.3%): `all` 0.5 gives 83.0%, `all` 2 gives 65.7%, `newest` 1 gives 84.3%, so this controller, which is close to the frozen policy, was already at the right distance. All registered variants finished. Started 20:10 UTC | `results/x42_reweight/` |
| X43 | Exploratory, registered 27 Dec, 20:30 UTC, before any run. **Candidate for the final algorithm:** as `k2000` of X39 with the limit at certain success (X40) and the pull back to the frozen policy (X42). Every iteration maximises the gain expected by the critic minus b' KL(new, current) minus b KL(new, frozen); the solution is (1 - lambda b) Phi + lambda A, where Phi is the log-ratio of the current controller and the frozen policy. b is the smallest gain per nat of the step rule, sd / sqrt(2 x 2,000). The run ends after 1.0 million training steps. Seeds 351 and 352; Square td100, Hopper, Can e5000 with both, then Can e8000 with 351. **The algorithm is frozen with this rule if, averaged over the three policies with seed 351, the criterion of X38 (area under the curve over 1.0 million steps divided by the frozen score) is not lower than that of X39 `k2000`, and on every policy the mean of the last four iterations is within 5 points of success or 5% of return of the best four in a row.** Expected: this holds (60%); Square ends (mean of the last four) at 80% or more with seed 351 (55%) and above the 67.6 of X39 (80%); Hopper ends at 2,650 or more (55%) and less than 700 nats from the frozen policy (75%); Can ends at 96% or more (75%) | `configs/phase3/x43_fade.json`, `scripts/iterate.py`, `reframe/luck/select.py` | 351, 352 | Seed 351 finished on all three, 1.0 million steps. **By its rule not the final algorithm:** criterion 1.818 against 1.860 for X39, and on Hopper the mean of the last four iterations is 93.7% of the best four in a row (95% required). Can e5000: 45.3, 73.4 (0.06 million steps), 85.5, 94.7 (0.18), 97.0 (0.24), then 95 to 98.5, at the end 20 nats from the frozen policy (X39: 167); the prediction of 96% or more at the end held (97.1). Square: 46.1, 58.9, 55.8, 57.2, 62.7, then 55 to 66 without steps, because the rule found no efficiency; both predictions for Square failed (61.3 at the end). Hopper: up to 2,830 (0.61 million steps), end 2,618; the prediction of 2,650 failed, that of less than 700 nats held (252). Seed 352 and Can e8000 are not run. Started 20:30 UTC | `results/x43_fade/` |
| X44 | Exploratory, registered 27 Dec, 20:34 UTC, before any run. Should steering start from the frozen policy with less noise? Known: Can e5000 43% with full and 69% with half noise, Can e8000 82.5% and 95% (X1, 200 rollouts). Part 1: the frozen Hopper, Square td100, Can e5000 and Can e8000 with noise 1, 0.7, 0.5 and 0.3 on the same 300 new initial states. Part 2: complete runs as X43 (seed 351), but the frozen policy that is steered decodes v times the noise, where v is the best scale of part 1 for this policy, if it is not 1. The theory does not change: the policy with less noise is again a frozen policy that draws standard normal noise. **Rule:** if, averaged over the policies with v below 1, the area under the learning curve of part 2 (criterion of X38, both divided by the score of the policy with full noise) is higher than in X43, the final algorithm starts with a comparison of the noise scales, whose simulator steps count. Expected: Hopper gains at least 100 with 0.7 or 0.5 (60%), Square less than five points (60%); part 2 has the higher area (60%), because the start is higher, although smaller noise means less exploration | `configs/phase3/x44_frozen_noise.json`, `scripts/final.py`; `configs/phase3/x44_start_noise.json`, `scripts/iterate.py` | 355, 351 | started 20:34 UTC ; part 1 finished, score with noise 1, 0.7, 0.5, 0.3: Hopper 1,174, 1,266, **1,324**, 1,304; Square 48.3, 50.3, **51.3**, 40.7; Can e5000 41.0, 65.3, **71.7**, 58.7; Can e8000 78.3, 89.7, **91.3**, 87.3. Part 2 uses 0.5 everywhere. Hopper from half noise: 1,343, 1,318, 1,329, 1,327 in the first four iterations (0.29 million steps), the step rule found no efficiency and took no step in three of them; X43 was at 2,506 by then. Paused at 21:34 UTC in favor of X46; Can and Square not started | `results/x44_frozen_noise/`, `results/x44_start_noise/` |
| X45 | Exploratory, registered 27 Dec, 21:24 UTC, before any controller of X43 is finished. The noise of the policy lets the critic learn, but a finished controller does not need it. The final controllers of X43 (seed 351) on Hopper, Square td100 and Can e5000 act with proposals of noise scale 1, 0.7 and 0.5 around the learned mean, on the same 400 new initial states. **Rule:** for every policy the better scale is chosen on the first 200 starts, among 1 and v, and its gain over scale 1 is measured on the other 200, in standard deviations of the frozen outcome. If the average over the three policies is above 0.05 for v = 0.7 or v = 0.5, the final algorithm ends with this choice (the scale v with the higher average; `deploy` in `scripts/iterate.py`, about 64,000 of the 1.0 million steps). Known: X41, where 0.7 brought 114 and 158 points on Hopper, 2 points on Square and -5.6 points on Can after two iterations. Expected: Hopper gains with 0.7 (75%); no gain on Can and Square (60%); the rule includes the choice (55%) | `configs/phase3/x45_deploy_noise.json`, `scripts/final.py` | 356 | **finished 28 Dec, 01:56 UTC. Not included.** Scale 1 is better on the first 200 starts for every policy, so both averages are 0. Scores with scale 1 / 0.7 / 0.5 on all 400 starts: Hopper 2,654 / 2,266 / 1,951, Square 62.7 / 61.0 / 60.3%, Can 98.3 / 97.8 / 93.3%. The expectation for Hopper (75%) and that of the choice (55%) were wrong, the one for Can and Square was right. The help that X41 saw after two iterations is gone in finished controllers | `results/x45_deploy_noise/` |
| X46 | Exploratory, registered 27 Dec, 21:34 UTC, before any run. Two corrections of X43. Seen before: X43 on Hopper rose to 2,830 (0.61 million steps; first written as 0.55) and then fell to 2,640, because steps of 23 and 18 nats went mostly into shrinking the controller (factors 0.41 and 0.29); on Can it reached 97.0% after 0.25 million steps. (1) `fade5`: the smallest gain per nat is 1/100 instead of 1/63 standard deviation of the frozen outcome, that is, the constant 5,000 instead of 2,000. On the six measurements of X40 this constant reaches 0.91 of the best measured gain of a step (2,000: 0.82; 3,000: 0.87; 8,000: 0.91), and the charge for distance is smaller. This use of X40 was not planned. (2) `along5`: in addition the efficiency is measured for the direction in which the step is taken, critic minus b times log-ratio, and not for the critic alone. If going back towards the frozen policy lowers the score, this direction has no efficiency and the controller stays. **Rule for the final algorithm:** among `k2000` (X39), `fade` (X43), `fade5` and `along5`, the highest criterion of X38 with seed 351 (average over Hopper, Square td100, Can e5000) among those that also meet the stability condition of X43; if `along5` is within 0.03 of the best, `along5`, because its predictions belong to the steps that are taken. Seed 352 then repeats the chosen variant and does not change the choice. Expected: both are better than `fade` on Hopper (75%) and end there above 2,700 (65%); `along5` meets the stability condition on all three (65%) and is chosen (55%); Square ends at 80% or more with the chosen variant (50%) | `configs/phase3/x46_one_percent.json`, `scripts/iterate.py`, `reframe/luck/select.py` | 351, 352 | started 21:34 UTC. `along5` on Hopper: 1,168, 1,675 (0.10 million steps), 2,340, 2,758 (0.28), **2,831 (0.36)**, 2,728, 2,655, then the same controller three times: 2,570, 2,351, 2,496, then 2,620 (0.74), 2,622, 2,606 (0.87). `along5` on Square: 46.1, 65.5 (0.08), 64.7, 69.5, **77.0 (0.27)**; both go on, Can follows. **Hopper finished:** peak 2,831, last four 2,635, stable. **Square finished:** 46.1, 65.5, 64.7, 69.5, 77.0, 71.4, 74.1, 75.3, 79.9 (0.52), 80.6, 80.7, 83.1, 82.1, 81.6, 84.0 (0.90), 83.8, 83.0 (1.03): the best end on Square within one million steps, stable. **Can finished 28 Dec, 03:20 UTC:** 45.3, 73.4, 82.8, 94.7, 96.2, 98.6, 98.1, 98.0, 97.5, 97.8, 98.9, 99.2, 99.4, 96.7, 98.6, 99.2, 98.9; last four 98.3%. Criterion of `along5` 1.936, stable, below that of `pull` (1.947), so the choice of X47 stands. State at 22:43 UTC `fade5` is not run (final: it was not run, because `along5` contains its change): the steps of X43 on Hopper show that the efficiency has to be measured along the direction taken. The three losing steps on Hopper had budgets of 33, 9 and 7 nats; the newest iterations alone showed correlations of 0.046, -0.003 and 0.003, only the average over four iterations was clearly positive. In X43 the steps after 2,830 were predicted with the efficiency of the critic but went mostly towards the frozen policy | `results/x46_one_percent/` |
| X47 | Exploratory, registered 27 Dec, 22:43 UTC, before any run. Simpler version of X46, after an analysis of the 52 steps of X39 and X46 (`predicted` against measured gain, in standard deviations of the frozen outcome): from iteration 5 on, the steps gained -0.01 on average, although 0.17 was predicted; the newest estimate of the efficiency alone predicts gains with a slope of 0.57, the average over four iterations with 0.44, at about the same correlation (0.83 and 0.81). The average was introduced for the older estimate, which was three times noisier. Changes: (1) only the newest iteration counts (`pool` 1); (2) no choice of the advantage estimate: each of the three networks of the critic learns from its own factor (0.5, 0.8, 0.95); on eight recorded iterations of X43 the mean correlation with the outcome is 0.069 for this mixture and 0.060, 0.065, 0.062 for the single factors, and the first iterations take a third of the time; (3) `undo`: if the rollouts show that the score of a controller is lower than that of the best one so far by more than two standard errors of the difference, the run goes back to the best one and keeps the rollouts. Constant 5,000 as in X46. `law`: steps along the critic. `pull`: steps along critic minus b times log-ratio, as `along5`. Seed 351, Square td100, Hopper, Can e5000. **Rule for the final algorithm** (replaces that of X46): among `k2000` (X39), `fade` (X43), `along5` (X46), `law` and `pull`, the highest criterion of X38 among those that meet the stability condition of X43; if `law` is within 0.03 of the best, `law`, because it is simpler. Seed 352 then repeats the choice without changing it. Expected: Hopper at 2,700 or more in the mean of the last four with both (65%); `law` on Square at 78% or more (50%); both meet the stability condition (70%); `law` is chosen (55%) | `configs/phase3/x47_newest.json`, `scripts/iterate.py`, `reframe/luck/select.py` | 351, 352 | started 22:43 UTC. **`law` finished:** Hopper 2,863 after 0.35 million steps, last four 2,856; Can 94.4% after 0.18, last four 98.8%; Square last four 71.2% against 76.7% for the best four, which is not stable (5.6 points), so `law` is out. **`pull`:** Hopper 2,872 after 0.42, last four 2,852; Square 78.8% after 0.40, last four 81.8%; Can 93.4% after 0.12, 97.6% after 0.24, last four 98.5%; stable on all three. **Outcome of the rule (`scripts/choose.py`, `results/choice.json`), 28 Dec, 02:34 UTC:** criterion `pull` 1.947, `law` 1.927 (not stable on Square), `same` 1.922, `k2000` 1.860 and `fade` 1.818 (not stable). `along5` still runs on Can; with 100% success in every remaining iteration it would reach 1.943, so it cannot change the choice. **`pull` is the final algorithm (D-069).** The expectation that `law` is chosen (55%) was wrong, those for Hopper (65%) and for the stability of both versions (70%) were half right: `law` fails the condition on Square | `results/x47_newest/` |
| X48 | Exploratory, registered 27 Dec, 23:40 UTC, before any run. `law` of X47 with one change: the efficiency is averaged over the iterations that ran the same controller. X47 forgets the measurement of an iteration without a step, although the next iteration runs the same controller and measures the same quantity; now the evidence adds up until it justifies a step. Seen before: `law` on Hopper finished (1,168; 2,863 after 0.35 million steps; 2,832 to 2,901 since then; 2,854 at the end), on Square 46.1, 55.8, 57.9, 60.9, 67.1, 68.5 (0.33), 74.4, 66.4, the last three with the same controller and correlations of 0.03, 0.02, 0.02 (standard error 0.035 each). Up to the first iteration without a step both versions are identical, so the runs are copied from X47 up to that iteration (`scripts/fork.py`) and go on from there. Seed 351, Square td100, Hopper, Can e5000. **Rule:** `same` takes the place of `law` in the rule of X47 if its criterion is not lower and it meets the stability condition. Expected: Square ends higher than with `law` (65%), at 78% or more (50%); Hopper stays within 60 points of `law` in the mean of the last four iterations (75%); `same` replaces `law` (55%) | `configs/phase3/x48_same.json`, `scripts/fork.py`, `scripts/iterate.py` | 351 | started 23:40 UTC. **Hopper finished:** 2,899 after 0.42 million steps, one step lost (2,554) and was undone, last four 2,801. **Square finished:** last four 75.1%, best four 76.2%. **Can finished:** 97.1% after 0.30 million steps, last four 98.4%. Criterion 1.922, stable. It is lower than that of `law` (1.927), so `same` does not take its place. Expected: Square higher than with `law` was right (75.1 against 71.2%), 78% or more was wrong | `results/x48_same/` |
| X49 | Exploratory, registered 28 Dec, 02:40 UTC, before any run. **Ablations of the final algorithm** (D-069) on Hopper, Square td100 and Can e5000, one change each: `fixed`, every step has 12 nats (no rule for the step size, no limit at certain success, no pull back, because all three follow from the efficiency); `shift`, the critic is linear in the noise, so the controller only moves the mean of the noise; `selection`, the controller only chooses among 32 candidates of the frozen policy; `newest`, critic and value function learn from the newest iteration only; `no_undo`, losing steps are kept (on Square and Can no step of `pull` was undone, so only Hopper has to be run). The version without the pull back is `law` of X47. First seed 351, for which the final algorithm is known (criterion 1.947); then seed 352 for the final algorithm, the repeat that X47 asks for, and for the ablations in the same order as far as time allows. **Measure:** criterion and stability as in X47 (`scripts/choose.py`). The final algorithm does not change any more, whatever comes out. Expected: `fixed` has a lower criterion (80%) and is unstable on at least one policy (75%); `shift` is lower on Can (85%); `selection` is lower on Hopper (80%); `newest` is lower on Square (80%); `no_undo` on Hopper is within 60 points of the final algorithm in the mean of the last four iterations (60%); the final algorithm with seed 352 is stable on all three (65%) and its criterion is within 0.10 of 1.947 (65%) | `configs/phase3/x49_ablations.json`, `scripts/iterate.py`, `reframe/luck/select.py` | 351, 352 | waits for Y14 | `results/x49_ablations/` |
| X50 | Exploratory, registered 28 Dec, 04:54 UTC, before any run. **Do the trained controllers also succeed in the original robosuite simulator?** X14 compared the two simulators with frozen policies only; a controller trained in the compiled one could make use of a difference. The controllers of Y14, seed 430 (chosen within 1.0 million steps), on Lift e5000, Can ph, Can mh and Square U-Net: 200 episodes each, every episode in both simulators from the same start with the same noise, seed 358. Rule of X14: the difference in success, pooled over the four policies, lies within two standard errors of zero. Expected: it does (95%), and at least 90% of the episodes end the same way | `configs/phase3/x50_robosuite.json`, `scripts/compare_simulators.py` | 358 | waits for the runs of Y14 | `results/x50_robosuite/` | |
| X51 | Exploratory, registered 28 Dec, 06:11 UTC, recorded rollouts only. **Is the measured efficiency biased by the value function?** Reason: in Y14 on Can mh (seed 430, running) ten steps were predicted to gain 3.3 standard deviations and gained nothing; the decision-wise efficiency averaged 0.060 over eleven iterations, the plain correlation over whole rollouts 0.020 (standard error 0.017). The estimate with factor 0.95 uses the value function from which the critic has learned, so an error of the value function can count twice. For every iteration of the three runs of X47 `pull` the critic is fitted again as in the run, and the efficiency is measured with factor 0.95, with factor 1 (right for every value function) and from whole rollouts, for the critic and for each of its three networks. The first four iterations on Hopper were run before this entry to check the code (0.95: 0.213, 0.092, 0.061, 0.093, as in the run; factor 1: 0.230, 0.085, -0.074, 0.042, standard errors 0.06 to 0.09). Expected, averaged over the iterations of a run: factor 0.95 and factor 1 agree within two standard errors on Can e5000 and Square td100, and factor 0.95 reads higher on Hopper; the standard error of factor 1 is 1.5 to 3 times larger. The same for the run on Can mh, as a diagnosis of Y14: factor 0.95 reads at least twice as high. No result of this study changes Y14 or Y15 | `scripts/estimators.py` | none | running | `results/x51_estimators/` | |
| X52 | Exploratory, registered 28 Dec, 06:25 UTC, recorded rollouts of development policies only. **Does a critic trained by temporal differences predict more than ours?** Reason: DSRL's published curves end higher than our algorithm on five of the six shared checkpoints, and its critic is bootstrapped; the efficiency law holds for any critic, so a better one can replace ours without changing anything else. On the three runs of X47 `pull`: for every iteration both critics know the rollouts before it and are measured on its own rollouts, with the three estimates of X51. The bootstrapped critic has three networks of 256 units, 20,000 gradient steps per iteration, discount 0.99, and the next action is drawn from the current controller. A check of the code with 5,000 steps on three iterations of Hopper came before this entry (short estimate: ours 0.035, 0.032, 0.101; bootstrapped -0.006, 0.014, 0.098). Measure: average over the iterations of a run of the estimates `short` and `full`. A bootstrapped critic is worth a run of the full algorithm if its `full` average is higher on at least two of the three robots and its `short` average is at least 1.3 times ours on one of them. Expected: this holds with 45% | `scripts/offline_td.py` | none | running | `results/x52_td/` | |
| X53 | Exploratory, registered 28 Dec, 07:08 UTC, before any run (a tiny run with seed 399 checked the code). **Version 5: iterative steering with a bootstrapped critic** (`reframe/luck/td.py`, `scripts/steer.py`). X52 is not finished, but in its first 4 to 6 iterations the bootstrapped critic is ahead on all three robots (short estimate, ours and bootstrapped: Hopper 0.035, 0.032, 0.101, 0.097, 0.213, 0.066 and 0.121, 0.108, 0.165, 0.162, 0.110, 0.081; Square td100 -0.038, -0.011, -0.004, 0.039 and 0.091, 0.079, 0.004, 0.109; Can e5000 -0.008, -0.013, 0.057, 0.118 and 0.055, 0.175, 0.120, 0.110). Differences from the algorithm of D-069: (1) one critic Q(s, a), an ensemble of three networks of 256 units, trained by temporal differences on all rollouts with 20,000 gradient steps per iteration; (2) the controller is the frozen policy reweighted by exp(L), L the faded sum of the critics; the learned mean G(s) only decides where the 32 candidates are drawn, and is a regression on the noise that the controller chooses; (3) the efficiency is measured on the newest rollouts before the critic has learned from them, instead of by cross-validation; (4) discount and trace factor are given per four simulator steps, so that robots that act in chunks of other lengths are treated alike. Step rule, pull towards the frozen policy, undoing and all their constants stay. Hopper, Square td100, Can e5000, seed 351 (the same first rollouts as X47). Judged with the rule of X47 (`scripts/choose.py`: average score over the first million steps divided by the frozen score, averaged over the three robots, and stable on each); `pull` has 1.947. Expected: criterion above 2.05 (65%), Hopper above 2,900 and Square above 85% in the last four iterations (50% each) | `configs/phase3/x53_td.json`, `scripts/steer.py` | 351 | running | `results/x53_td/` | |
| X54 | Exploratory, registered 28 Dec, 07:38 UTC, before any run. **A benchmark for critics on recorded and new rollouts** (`scripts/critic_bench.py`). The efficiencies in X51 and X52 rest on 70 to 300 rollouts each and are too noisy to compare designs. Here five controllers of X47 (`pull`, seed 351) are rolled out anew with seed 359: Hopper after steps 2 and 6 (512 rollouts each), Square td100 after steps 3 and 9 and Can e5000 after step 1 (1,024 each). Every design is trained from nothing on the recorded rollouts of the run up to that iteration, and its efficiency is measured on the same new rollouts. Designs: the critic of version 4; the bootstrapped critic of X53; and one change at a time: 10,000 and 40,000 gradient steps, 128 units, targets over 3 decisions, targets over 1, 3 and 10 decisions (one for each network), 4,000 first steps on the recorded returns, slow copy with rate 0.01. Rule: the design with the highest `full` efficiency, averaged over the five controllers; when others are within 0.01, the cheapest of them. A design that wins replaces that of X53 only if a complete run confirms it. Expected: every bootstrapped design above version 4 on average (80%); 1, 3 and 10 decisions best (35%) | `scripts/critic_bench.py` | 359 | running | `results/x54_critics/` | |
| X34 | Exploratory, registered 27 Dec, 14:00 UTC. X28 on Can e5000 with training episodes that go on after success, as in the original (`to_limit`), and matrix products in half precision, which make it faster. Networks of 256 units; the authors' 2,048 would need about 170 hours for a million steps here, 512 units 28 hours. Expected: above 50% after 0.15 million steps (65%) and at least 80% after 0.5 million (60%), as in the published curve (about 92% there). If it stays below that, the network size is tested next | `configs/phase3/x34_dsrl_na.json`, `reframe/luck/dsrl_sac.py`, `reframe/luck/dsrl_na.py` | 349 | At 0.05 M steps 29.0%, 0.10 M 22.0%, 0.15 M 54.5% (published curve: 0.06 M 31%, 0.12 M about 50%, 0.18 M 71%); the first prediction, above 50% after 0.15 million steps, held. Paused at 17:42 UTC, resumes later. Ran since 14:00 UTC on 27 Dec | `results/x34_dsrl_na/` |
| X21 | Exploratory, registered 27 Dec, 01:35 UTC. How many episodes does a round need? The six rounds of X18 on Can e5000 and Hopper with 512 and with 128 instead of 2,048 episodes per round, two seeds each, tested on the 2,048 starts of X18. Expected from Equation 4 and Figure 7 (efficiency falls about in proportion to the episodes, gain with its square root): with 512 episodes 35 to 75% of the gain of X18 (0.95 standard deviations on Can, 1.91 on Hopper), with 128 below 35% | `configs/phase3/x21_rounds_e512.json`, `x21_rounds_e128.json`, `scripts/test_rounds.py` | 331 to 334 | done 27 Dec, 05:09 UTC (resumed at 02:45 and 04:48) | `results/x21_rounds_e*_test/`, outcome below |
| X22 | Exploratory, registered 27 Dec, 04:14 UTC (D-064). Does our implementation of the SAC variant of DSRL improve a policy that the authors also used? Can e5000, half of the simulator steps of X18 (1.27 million), noise limited to 1.5 (the authors' value for Can) or 1.0 (their value for the SAC variant). The setting that ends higher is used in the comparison on the held-back policies. Expected: at least one ends 20 points or more above the frozen policy (60%). **Paused by me at 08:56 UTC on 27 Dec after about 0.5 of 1.27 million steps: success on 200 episodes 40.0% (frozen), 20.0% after 211,508 steps and 36.0% after 422,994 steps with noise limited to 1.0; 40.0, 4.5 and 9.5% with 1.5. So far the SAC variant does not improve the policy.** The authors use another variant (DSRL-NA) for Can, Square, Lift and the walking robots and the SAC variant only for Transport, so a fair comparison needs that one | `configs/phase3/x22_dsrl_can.json`, `scripts/dsrl_matrix.py`, `reframe/luck/dsrl_sac.py` | 335 | waits for a free core **Not a valid baseline (noted 14:00 UTC):** its training episodes ended at success, unlike the original; see X28. It is not continued | `results/x22_dsrl_can/` |

## Outcome of Y1 and Y2 (26 December 2026, 02:28 UTC)

Computed by the frozen `scripts/stage_y.py` from the worktree; all values are in `results/stage_y.json`.

- **H1 passes.** The start explains less than half of the variance of success on 12 of 12 held-back manipulation policies (median 0.22, highest 0.46, Can ph).
- **H2 passes.** 82 controllers at one nat: correlation 0.764, slope 0.758 (interval over policies [0.54, 0.99]), rms error 0.068 where the test episodes alone give 0.061.
  At three nats 0.831 and 0.751. Success policies alone: 0.785 and 0.701.
  **Caveat, found afterwards:** Lift e5000 carries much of the correlation. Without it, one nat gives correlation 0.57 and slope 0.77; an exact law with this many test episodes would reach 0.71 on average (0.86 with Lift e5000).
- **H4 passes.** The family with the highest efficiency gains 0.116 standard deviations at three nats [0.043, 0.199]; the worst is -0.108 (Transport MLP, 3.5% to 2% success).
  **Caveat:** choosing by efficiency is not better than always taking the learned shift in all directions (0.117) and hardly better than always scoring actions (0.102). On these policies efficiency says *where* steering pays, not *which* judge to take.
- **H5 (no pass rule) does not hold.** Half noise has a clear effect on 6 policies and the sign of the noise-energy correlation agrees on 3. It misses the largest harm: Lift e5000 falls from 79% to 40%.
  Half noise gains most on both walkers, a little on Can ph, Square td20 and Transport MLP, and nothing clear elsewhere.

## Outcome of Y3 and Y5 (26 December 2026, 07:12 UTC)

- **H3 fails.** Rank correlation of efficiency and PPO's gain over eight policies: 0.06, required 0.643. The other predictors do no better (frozen success 0.14, start share -0.55). PPO improves only Lift e5000 (four runs from 76 or 77% to between 95 and 97%). It changes Can U-Net, Square U-Net, Square td20 and Square ph by less than two points on average and lowers Can ph, Square mh and above all Can mh.
  Can ph and Can mh have the second and third highest efficiency and lose most.
- **H7 passes, both parts.** 18 runs that did not exist when their cost was predicted: correlation of the logarithms 0.962 (required 0.85), median ratio of measured to predicted cost 1.13 without Lift (required 0.5 to 2). Growth exponent 0.997 on average on the seven policies that PPO does not improve (required below 1.3), 1.50 on Lift e5000 (required above 1.3).
  The largest miss is Square mh, balanced, seed 410: 1,737 nats where 728 were predicted.
- Together: what PPO gets depends on what it pays as well as on what a nat buys. On policies that decide in every simulator step it pays 195 to 1,737 nats per episode, almost all of it for steps without a common direction.

## Outcome of Y4 (26 December 2026, 09:50 UTC)

- **H6 passes.** 32 PPO controllers scaled to one nat: correlation of predicted and measured gain 0.91 (required 0.7), slope 0.85 (required 0.6 to 1.4), rms error 0.049 standard deviations where the test episodes alone give 0.045. With signed predictions (declared before the runs): 0.90 and 0.83.
- Caveat, checked after the result: the four controllers of Lift e5000 carry the correlation. For the other 28 the law predicts between 0 and 0.07 standard deviations, about the size of the noise in the test episodes; among them the correlation is 0.29 and the rms error 0.048 (chance 0.045).
  What the law gets right on these is that nothing much happens, also for the Can mh controller that ends at 2.5% success at its full strength of 732 nats: at one nat it stays at 52.5% (frozen 52.8%).

## Outcome of Y6 (26 December 2026, 10:28 UTC)

- **H8 passes.** Over 16 pairs of runs, PPO with a limit of 30 / (K T) per update ends +9.4 points [2.7, 18.1] above PPO with the usual limit. 4 of the 16 pairs go the other way (Can ph, all directions, seed 411: 59.8% against 67.5%).
- It prevents damage and does not improve the policies: -0.9 points [-4.2, 2.0] against the frozen policy, where the usual limit gives -10.3 points [-17.4, -4.7]. My expectation of a gain on Can did not come true; on Square it is within 0.05 as expected.
- **The expected cost was missed.** Median 108 nats where I expected 15 to 60 and the formula 30; with the usual limit it is 704. All 16 runs paid more than 30 nats. The formula K delta T is therefore only right for the usual limit, where successive updates are unrelated. X20 tests why.

### Outcome of Y7 (26 December, 22:21 UTC)

- **H9 passes.** Over all 54 steps the predicted and measured gains correlate at 0.77 (needed 0.7), slope 0.69 (needed 0.6 to 1.4), rms error 0.074 where the finite number of episodes alone gives 0.031.
  So the size is right on average up to a factor of about 0.7, but single steps are predicted less well than chance would allow. For the 45 steps after the first the correlation is lower, 0.55 (slope 0.61).
- **H10 passes.** On the first group six rounds gain 0.55 [0.35, 0.81] standard deviations, 0.34 [0.14, 0.57] more than the first round alone.
- The second group gains 0.09 [0.00, 0.17]: below the first group, as expected, and inside the expected range of 0 to 0.3.
- A user who stops at the first round whose efficiency interval includes zero would have gained 0.22 [0.04, 0.48] over all nine policies. The rule stops too early on Can ph, Can mh and HalfCheetah: with 2,048 episodes the interval is wide compared with the efficiencies.
- Scores after rounds 0 to 6:
  - lift_dppo_e5000: 0.774, 0.953, 0.971, 0.975, 0.981, 0.975, 0.979; 17 nats from the frozen policy at the end
  - can_ph_h1: 0.782, 0.817, 0.879, 0.889, 0.916, 0.921, 0.925; 23 nats from the frozen policy at the end
  - can_mh_h1: 0.570, 0.637, 0.682, 0.710, 0.745, 0.760, 0.782; 33 nats from the frozen policy at the end
  - walker2d: 2,100, 2,418, 2,813, 2,959, 3,138, 3,285, 3,342; 75 nats from the frozen policy at the end
  - halfcheetah: 3,714, 3,782, 3,844, 3,905, 3,943, 3,974, 4,036; 56 nats from the frozen policy at the end
  - lift_dppo_e8000: 0.932, 0.979, 0.979, 0.989, 0.995, 0.990, 0.996; 14 nats from the frozen policy at the end
  - can_unet: 0.570, 0.587, 0.621, 0.642, 0.638, 0.672, 0.654; 25 nats from the frozen policy at the end
  - square_dppo_td20_e8000: 0.355, 0.361, 0.375, 0.383, 0.395, 0.395, 0.401; 28 nats from the frozen policy at the end
  - square_unet: 0.308, 0.317, 0.312, 0.310, 0.306, 0.312, 0.310; 21 nats from the frozen policy at the end

### Outcome of Y8, first group (26 December, 22:38 UTC)

- **As expected, rounds are better, on 6 of 6 policies.** One step with the first judge at 18 nats gains 0.34 standard deviations on average, six rounds 0.55, the first round alone 0.21.
- Score after six rounds against one large step, on the same starts: lift_dppo_e5000 0.979 against 0.958 (8 nats paid); can_ph_h1 0.925 against 0.862 (18 nats paid); can_mh_h1 0.782 against 0.669 (15 nats paid); walker2d 3,342 against 2,843 (21 nats paid); halfcheetah 4,036 against 3,863 (18 nats paid); lift_dppo_e8000 0.996 against 0.990 (8 nats paid).

### Outcome of Y9 (27 December, 01:31 UTC)

- **H11 passes** (`results/y9_long_ppo.json`): averaged over the three policies, six rounds end 12.8 points above the better of the two PPO settings, standard error 1.1.
- lift_dppo_e5000: rounds 0.979, PPO usual 0.993 (179 nats), PPO large batches 0.993 (81 nats), best evaluation at any time 0.995.
- can_ph_h1: rounds 0.925, PPO usual 0.820 (1,452 nats), PPO large batches 0.795 (228 nats), best evaluation at any time 0.840.
- can_mh_h1: rounds 0.782, PPO usual 0.000 (25,167 nats), PPO large batches 0.490 (505 nats), best evaluation at any time 0.627.
- **PPO is better on Lift e5000**, the most predictable policy, by 1.3 points. The mean is carried by the two Can policies, above all by Can mh.
- With the usual setting PPO destroys Can mh completely: no success in any evaluation after the first 416,768 steps, and a cost of 25,167 nats where K delta T predicts 5,553. K delta T holds for a walk whose updates stay
  within the limit; here it is far too low (factor 4.5).
- The expected costs were 149 / 2,288 / 5,553 nats (usual) and 30 (large batches). Measured with large batches: 81 / 228 / 505. As in H8, the small limit per update is not kept in the sum, because successive updates share their direction.

### Second computation of H2 (27 December, 02:29 UTC)

- `scripts/recheck_law.py` computed the test of the law again on all 14 held-back policies, from the raw recordings, the saved controllers and the single test episodes, with separate code (`results/recheck/y2_law.json`).
- One nat: correlation 0.78 and slope 0.77 (registered analysis: 0.76 and 0.76). Three nats: 0.86 and 0.77 (0.83 and 0.75). H2 passes both ways. The registered analysis counts.
- The efficiencies of all shift and constant judges are equal to nine digits. Those of the action judges differ by up to 0.021, because the second computation uses all recorded episodes, where the registered one uses at most 160,000
  decisions per policy, and draws other noise for the average.

### Outcome of Y8, second group (27 December, 03:35 UTC)

- On the three policies whose efficiency was not above zero, one large step gains 0.04 standard deviations on average and six rounds 0.09; rounds are better on 3 of 3.
- can_unet 0.654 against 0.617 (frozen 0.570, 17 nats paid); square_dppo_td20_e8000 0.401 against 0.370 (frozen 0.355, 18 nats paid); square_unet 0.310 against 0.301 (frozen 0.308, 18 nats paid).

### Outcome of X21 (27 December, 05:09 UTC): fewer rollouts per iteration

- 512 instead of 2,048 rollouts per iteration (exploratory, development policies): Can e5000 goes from 41.2% to 74.8 and 71.7%, 68% of the gain of X18; Hopper from 1,156 to 1,509 and 1,549, 75% of it. Expected were 35 to 75%.
- 128 rollouts per iteration: Can e5000 reaches 66.8 and 56.1%, 43% of the gain of X18; **I had expected less than 35%**. Hopper gains nothing (1,170 and 1,142), as expected.
- In total, 768 rollouts improve Can e5000 by 20 points on average, but this depends on the policy, and the two seeds differ by 11 points.
