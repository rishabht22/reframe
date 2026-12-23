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
| Pilot G | Steering score study, dev source rollouts only, no simulation | First version (one critic, returns): Square scores changed with the random seed (reach 0.05 to 0.20, grasp 0.08 to 0.18), so the +0.24 of pilot E was partly luck. With separate episodes for V, four critics and advantage estimates: Square reach 0.13, 0.15, 0.14 and grasp 0.15, 0.08, 0.07 in three splits, Can grasp 0.39, 0.29, 0.37 with all others at most 0.10 | New estimator, three splits averaged (R-013) |

## Tuning runs with the final learner (split `dev`, 1 seed, 200 episodes, offline stage only)

All rows of one task share source rollouts, reset seeds and noise. Not steered: Can 0.41 (fast 0.275, precise 0.205), Square 0.45. Can uses 400
source episodes, Square 1200.

| Method | Can success | Can fast | Can precise | Square success |
|---|---|---|---|---|
| All phases, KL 1 | not run on these seeds (0.81 on others, frozen 0.46 there) | 0.47 | 0.46 | see KL 0.3 |
| All phases, KL 0.3 / 0.1 | | | | 0.49 / 0.49 |
| All phases, KL 1 in every phase | 0.71 | | 0.35 | 0.52 (KL 0.3: 0.55) |
| Reach only | | 0.21 | 0.19 | KL 0.3: 0.59, KL 2: 0.65 |
| Grasp only | KL 0.3: 0.61, KL 2: 0.72 | 0.32 | 0.28 | |
| Transport only | | 0.32 | 0.26 | |
| Place only | | 0.30 | 0.21 | |
| Reach and grasp, KL 1 in every phase | | | | 0.59 |
| DSRL-style, target entropy 0 / 12 / 18 | 0.01 / 0.30 / 0.84 | | | 0.17 / not run / 0.46 |
| PSS-style, 8 directions | 0.59 | | | 0.49 |
| Action residual, scale 0.03 / 0.1 | 0.40 / 0.24 | | | 0.52 / 0.42 |

Online pilots (pilot I, Can success, seed 0, 40k steps after the offline stage): training success of steering everywhere stayed between 0.7 and 0.9.
Action residuals with scale 0.03 and 0.1 stayed near the frozen rate (0.3 to 0.55 per 30 episodes), 0.03 slightly better.

What follows for the main runs: KL 1 for all interfaces, DSRL-style with target entropy 18 (the maximum is 19.4), and an action residual only in
the online stage, because source rollouts contain no corrected actions to learn from. Where all phases share one average KL limit, the actor
spends most of it in transport and place (for example 3.6 and 3.9 nats against 0.2 in reach and grasp on Can, precise).

## Main experiments (split `main`, five replicates, 200 evaluation episodes each)

All numbers are in `results/summary.txt`, written by `scripts/analyze.py` from the packed runs. Mean success in percent, [95% interval] for differences.

- Single-phase stage, 160 runs, registered. P1: the selected phase gains 11.1 [8.1, 14.1] points more than the other phases. P2: selected phase minus
  all phases -2.2 [-7.2, 2.8] on Can and +13.4 [10.0, 16.8] on Square. Can fast -16.1, Can precise -18.3, Square fast +1.2.
- Baselines, 30 runs, registered. Can: DSRL-style 80.1, PSS-style 78.5, random directions 69.9, selected phase 74.8. Square: 52.8, 43.4, 54.6 and 66.1, frozen 54.8.
- Budget study, exploratory. With four times the updates: Can selected 76.1, all phases 84.7, DSRL-style 89.0. Square 67.0, 65.4, 64.4. The advantage of the selected phase on
  Square belongs to the small budget (R-016). 
- Separate actors, exploratory. Four single-phase actors used together against one actor with the same total of 10,000 updates: Can 81.0 against 77.0, Square 54.5 against 52.7.
  With 40,000 updates in total no difference either.
- Sixteen times the updates, exploratory, first attempt invalid. Both finished runs (Square replicate 1, reach and all phases) reported 0% success because the actor
  parameters were NaN. Cause: Adam's second moment of a weight without gradient falls into the subnormal range after about 65,000 updates, and with `-ffast-math` the root of a
  subnormal number is NaN. A repeat of the run showed the first NaN after 141,000 updates, 61,000 of them with the actor, when the smallest second moment reached 1.2e-38. Fixed in `fastnet.cpp`, with a test. Training now stops with an error when parameters are not finite. The parameters of the other 299 runs were
  checked, all are finite. The two runs are not used and are repeated with the fixed learner.
- Ablations, 50 runs, registered. Number of phases (1, 2, 3, 4, limit per phase): Square 66.1, 62.0, 56.8, 54.1. Can 74.8, 77.4, 75.6, 72.9. Eight directions per phase 76.0 on Can and
  46.3 on Square, the same given to the wrong phases 80.1 and 45.0, random per phase 71.0 and 58.0.
- Fewer source episodes, 40 runs, registered. 300 episodes: Can selected 61.2, all phases 72.9. Square 54.4 and 51.4 (frozen 54.8). 100 episodes: Can 51.6 and 57.1, Square 52.2 and
  51.0. The score names the phase of the full data in 2 of 5 replicates with 100 episodes, in 4 (Can) and 3 (Square) with 300, in all with 600.
- Online stage, 40 runs, registered. Final success, Can (40k steps): selected 81.3, all phases 84.8, DSRL-style 89.9, residual 47.5. Square (60k steps): 70.3, 70.2, 69.8, 55.6. Mean of the
  learning curve, selected minus all phases: Can -5, Square +7 [2, 12]. The area under the curve was first weighted by steps, which counts failed (longer) episodes more. Changed to the
  mean of the plotted curve before the text was written, the conclusions are the same.
- Second policy (`can_dppo_e8000`, precise), 30 runs, registered. Frozen 27.9 (benchmark success 79.9), reach 31.4, grasp 34.9, transport 45.8, place 60.9, all phases 66.5. The score names place in
  all five replicates, and its mean orders the four phases correctly. Selected minus the mean of the other phases +23.5 [21.6, 25.5], minus all phases -5.6 [-11.4, 0.2].
- All registered runs are complete (350 runs, no failures).
- Less noise without an actor, exploratory, five replicates. The noise of the frozen policy is multiplied by 0, 0.25, 0.5, 0.75 (1 is the frozen policy). Can success: 7.7, 53.5, 71.8, 62.7 (frozen 44.7),
  0.5 in the grasp only 69.9, trained actor of the grasp 74.8. Can precise: 0.5 gives 35.8 (frozen 18.1, selected actor 31.0, all phases 49.3). Can fast: 33.3 (27.0, 46.1, 62.2). Square success: 23.9, 39.7, 51.6, 56.4
  (frozen 54.8), 0.5 in the reach only 56.0, trained actor of the reach 66.1. Second Can policy, precise: 32.6, in the place phase only 27.5 (frozen 27.9, trained actor 60.9). So on the first Can policy a large
  part of the gain needs no learning, for the other two policies it does. The fast and precise rates of the first policies come from the same episodes, judged under the other objective.
- Half the noise in one phase only, exploratory. Can: reach 46.8, grasp 69.9, transport 46.1, place 41.9 (frozen 44.7). Square: 56.0, 55.2, 54.4, 52.0 (frozen 54.8).
- Untrained DSRL-style noise (1.5 tanh), exploratory: Can 46.6, Square 55.9. The bounded noise alone does not help.
- Trained actors taken apart, exploratory. Only the shift: selected phase Can 68.6, Square 66.2, all phases 72.8 and 50.6. Only the noise scale: 56.7, 53.9, 53.3 and 55.3.
- Sixteen times the updates, exploratory, 20 runs with the fixed learner. Can: selected 74.3, all phases 82.6. Square: 67.0 and 71.6. Selected minus all: -8 [-12, -4] and -5 [-9, -1].
- Other methods with four times the updates, exploratory. Number of phases (1, 2, 3, 4): Square 67.0, 68.7, 67.4, 64.9, Can 76.1, 74.2, 78.8, 80.5. PSS-style: Can 79.7, Square 59.4. Eight random
  directions: Can 70.6, Square 56.5.
- Fewer source episodes with four times the updates, exploratory. 300 episodes: Can selected 57.8, all phases 69.1, Square 56.1 and 56.8. 100 episodes: Can 48.7 and 55.3, Square 53.9 and 47.5.
  With the phase that all 1200 episodes select, trained on 300 episodes: Can 65.7 (four times the updates 62.8), Square 56.7 (56.9). On 100 episodes: Can 56.8 (53.7), Square 53.3 (53.1).
- Second policy, precise, four times the updates, exploratory: place phase 58.2, all phases 71.8.
