# Experiments

Runs of the first project are listed in `docs/legacy/EXPERIMENTS.md`. This file lists every run of the redesign, including failures.
Success rates come from the benchmark's own success check. "Sample" draws from the adapted policy, "mean" uses the actor's mean.

## Source rollouts of the frozen policies (split `source`, 400 episodes each)

| Policy | Success | Fast | Precise |
|---|---|---|---|
| Can, `can_dppo_e5000` | 167/400 (41.8%) | 27.0% (200 steps) | see `reframe/steer/objectives.py` (6 cm) |
| Square, `square_dsrl_td100_e3000` | 191/400 (47.8%) | 29.5% (250 steps) | not used |

## Pilots (split `dev`, never used for claims)

| Id | Setup | Result | Consequence |
|---|---|---|---|
| Pilot 1 | Can, full steering, 1 seed, one-step targets, four learner settings | All worse than the frozen policy (0.00 to 0.40 at 20k steps, frozen 0.45 to 0.47). Stopped at 20k to 40k steps | R-006 |
| Pilot 2 | Same, n-step targets, temperature start 0.01 | KL 12 to 18 nats per decision, near-zero success. Stopped after a few episodes | R-007 |
| Pilot 3 | Can seed 0, full steering, temperature start 0.2, 60k steps. Success over 60 episodes at 60k steps from 0.47 at the start | KL 1, n = 15: 0.75. KL 1, n = 100: 0.87. KL 3, n = 30: 0.78 (0.50 at 30k). Action critic with distillation, KL 1, n = 30: 0.68 at 30k, stopped at about 50k. The actor's mean gives 0.00 to 0.33 | KL 3 is too large. Evaluate samples, not the mean |
| Pilot 4 | KL 1, n = 15 or 100. Can seed 1 to 60k steps, Square seed 0 stopped at about 37k | Can 0.36 to 0.76 (n = 15) and 0.67 (n = 100). Square 0.48 to 0.46 and 0.44 at 30k | n = 15 kept. Square needs another setting |
| Pilot 5 | Can and Square seed 0, KL 0.1 and 0.3, 60k steps | running | |
