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
| Pilot 3 | Same, temperature start 0.2, KL target 1 or 3, n = 15, 30, 100 | running | |
