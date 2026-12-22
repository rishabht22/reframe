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
| B2b | Only if B2 fails (D-050): does the first phase's PPO learner improve **full** steering on Can e5000 in 100,000 steps? | `configs/redesign/b2b_can_ppo.json` | 8bc96ef | 100, 101 | running | `results/b2b_can_ppo/table.json` | |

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
