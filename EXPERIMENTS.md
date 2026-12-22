# Experiment register

Redesigned project, from 2026-12-22. The first phase's register is `docs/legacy/EXPERIMENTS.md`.

A row is added when an experiment is registered, before it runs. Status: `registered`, `running`, `completed`, `failed`,
`excluded`. Failed and excluded runs keep their rows and a reason.

| ID | Question | Config | Registered at | Seeds | Status | Result file | Reading |
|---|---|---|---|---|---|---|---|
| A1 | Do the released policies reproduce the first phase's base success? | `scripts/eval_base.py`, 200 episodes, reset seeds 10000 to 10199 | audit, run before this register was opened | none (no training) | completed | `results/base_success/result.json` | Yes: 95, 151, 98 of 200 against 96, 149, 97 |
| B1-can | Do the influential noise directions differ between phases? Can e5000 | `configs/redesign/b1_can.json` | the commit that adds this row | 100 (rollouts) | registered | `results/b1_can/result.json` | |
| B1-square | The same, Square td100 | `configs/redesign/b1_square.json` | the commit that adds this row | 100 (rollouts) | registered | `results/b1_square/result.json` | |
| B1-can-e8000 | The same, second Can checkpoint | `configs/redesign/b1_can_e8000.json` | the commit that adds this row | 100 (rollouts) | registered | `results/b1_can_e8000/result.json` | |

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
