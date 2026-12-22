# Experiments

Runs of the first project are listed in `docs/legacy/EXPERIMENTS.md`. This file lists every run of the redesign, including failures.
Success rates come from the benchmark's own success check. "Sample" draws from the adapted policy, "mean" uses the actor's mean.

## Source rollouts of the frozen policies (split `source`, 400 episodes each)

| Policy | Success | Fast | Precise |
|---|---|---|---|
| Can, `can_dppo_e5000` | 167/400 (41.8%) | 27.0% (200 steps) | see `reframe/steer/objectives.py` (6 cm) |
| Square, `square_dsrl_td100_e3000` | 191/400 (47.8%), further sets 196/400 and 210/400 | 29.5% (250 steps) | not used |

## Pilots (split `dev`, never used for claims)

| Id | Setup | Result | Consequence |
|---|---|---|---|
| Pilot 1 | Can, full steering, 1 seed, one-step targets, four learner settings | All worse than the frozen policy (0.00 to 0.40 at 20k steps, frozen 0.45 to 0.47). Stopped at 20k to 40k steps | R-006 |
| Pilot 2 | Same, n-step targets, temperature start 0.01 | KL 12 to 18 nats per decision, near-zero success. Stopped after a few episodes | R-007 |
| Pilot 3 | Can seed 0, full steering, temperature start 0.2, 60k steps. Success over 60 episodes at 60k steps from 0.47 at the start | KL 1, n = 15: 0.75. KL 1, n = 100: 0.87. KL 3, n = 30: 0.78 (0.50 at 30k). Action critic with distillation, KL 1, n = 30: 0.68 at 30k, stopped at about 50k. The actor's mean gives 0.00 to 0.33 | KL 3 is too large. Evaluate samples, not the mean |
| Pilot 4 | KL 1, n = 15 or 100. Can seed 1 to 60k steps, Square seed 0 stopped at about 37k | Can 0.36 to 0.76 (n = 15) and 0.67 (n = 100). Square 0.48 to 0.46 and 0.44 at 30k | n = 15 kept. Square needs another setting |
| Pilot 5 | Can and Square seed 0, KL 0.1 and 0.3, n = 15, 60k steps, 100 evaluation episodes | Can 0.54 (KL 0.1) and 0.69 (KL 0.3). Square stopped before its evaluation, training success 0.5 to 0.6 | KL 0.1 is too small |
| Pilot B, first try | Single phases on Can and Square, KL 0.5, n = 100, 40k steps | Stopped after the first four runs at about 25k steps. Training success near the start level for place-only, 0.55 to 0.6 for grasp-only on Can | Replaced by the cheaper offline pilots below |
| Pilot C | Value-guided choice among K decoded noise samples, value model from 400 source episodes, 100 episodes | Can: frozen 0.46, K = 4 0.58, K = 16 0.48, K = 16 in grasp only 0.40. Square: frozen 0.59, K = 8 0.33 | Dropped, it exploits errors of the value model |
| Pilot D | Offline adaptation: the same learner trained only on 400 source episodes, no new steps, 150 evaluation episodes, 1 seed, KL 1 | Can: full 0.74 (KL 0.3: 0.73), grasp 0.66 (KL 0.3: 0.65), transport 0.52, reach 0.49, place 0.49, reach + grasp 0.67, full with the action critic 0.78. Square (400 episodes): full 0.51 (KL 0.3: 0.57), place 0.49, grasp 0.47, frozen 0.53. Square (1200 episodes): full 0.58, with the action critic 0.56 (KL 0.3: 0.59) | The order matches the decision share |
| Pilot 6 | Square, full steering, 1200 source episodes, then online steps, both critics, KL 0.3 and 1 | After the offline stage 0.47 to 0.56 (100 episodes). Training success 0.5 to 0.6 during 27k to 45k online steps, no clear trend. Stopped to test the steering score | Full steering gives little on Square at this data size |
| Pilot E | Steering score (first-order gain at KL 1, dev source rollouts) against single-phase steering, offline stage only, 1 seed, 200 episodes, action critic | Square, 1200 source episodes: score reach +0.24, transport +0.09, place +0.04, grasp +0.03. Measured success reach 0.68, transport 0.61, place 0.56, grasp 0.54. Can, 400 source episodes: score grasp +0.51, place +0.14, transport +0.01, reach +0.01 (pilot D measured grasp best) | The score replaces the decision share as the selection rule (R-012) |
