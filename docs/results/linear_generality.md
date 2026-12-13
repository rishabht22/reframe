# Generality of the linear finding (D-037 item 3, D-038): matched-KL RL on a second Can policy and on Square

Written and committed BEFORE any of these runs. Nothing of this check has been run except a 2,000-step cost measurement on
Square (no result of it is used below except the cost).

## Design

| | Can, second policy | Square |
|---|---|---|
| checkpoint | `can_dppo_e8000` (base success 74.5%) | `square_dsrl_td100_e3000` (base success 48.5%) |
| seeds (new) | 20, 21, 22 | 30, 31, 32 |
| methods | full mean (k = 28), PSS-style (k = 8), reward-linear (k = 8), random (k = 8) | same |

Everything else as in the Can e5000 check (`docs/results/kl_matched_check.md`): plain success (`success_original`, a source
objective), 100,000 training steps, `kl_mode: target` at 0.01 (at most 20 actor epochs, final step scaled back when it
overshoots by more than 10%), seeding version 2, 8 workers, evaluation of 50 episodes every 10,000 steps and 100 at the end,
`configs/rl/default.yaml` otherwise. The PSS-style and reward-linear bases (k = 8) come from the probe agent, built from the
fit states of each policy's probe run (D-038 item 2), and are passed to the driver as paths; their hashes are in every run
manifest. Random bases: a Haar 8-frame per seed (numpy seed 3000 + seed), fixed before the runs. No nonlinear map is used (D-037).
Driver: `scripts/run_linear_generality.py`, one invocation per policy; it creates all runs with `--max-updates 0` first and stops
before any training unless the initial evaluations of PSS-style, reward-linear and random are identical, episode by episode, to the one
of full mean of the same seed (at zero shift every method hands the decoder the same noise). Square also needs the calibrated
weight of `square_train_align` and the deadline of `square_val_deadline` in the registry; plain success does not use them.
Order: all methods of seed 20 (or 30), then 21, then 22, one run at a time.

## Questions

1. On each policy, do informed 8-direction bases learn about as fast as full steering in 28 directions at equal KL?
2. Do the two informed bases (PSS-style, reward-linear) learn at similar speed?
3. Are random 8-frames slower?
4. Do the KL and actor-step statistics seen on Can e5000 carry over?

## Predictions (stated before any run; the first three are those of D-038)

1. On both policies the informed 8-direction bases have test energy and AUC similar to full mean: |AUC(PSS-style) - AUC(full mean)|
   and |AUC(reward-linear) - AUC(full mean)| within 0.05 on the seed mean, per seed mostly within 0.07.
2. PSS-style and reward-linear are within 0.05 of each other in AUC (per seed; one seed outside the band would not contradict the
   prediction as a whole, as happened on Can e5000, +0.056). The sign is not predicted.
3. Random bases are slower than the informed bases in at least two of three seeds, on each policy (on Can e5000: three of three,
   by 0.075 to 0.108 below PSS-style).
4. KL: every update spends 0.0100 to 0.0110, the 20-epoch cap is not hit; full mean needs about 15 to 25 actor steps, the k = 8
   methods about 45 to 80 (Can e5000: 17.6 to 18.6 and 52.8 to 67.5); the clip fraction is about 0.04 to 0.05 for full mean and
   0.06 to 0.09 for k = 8; explained variance 0.7 to 0.85. A Square policy trained with another generator family may shift these;
   differences larger than a factor 1.5 would be reported.
5. Headroom. Can e8000 starts near 0.75, so AUC values (bounds [0, 1]) are compressed towards 0.75 to 0.85 and differences
   between methods are bounded by the 0.25 of room; I expect start-to-final gains of +0.03 to +0.15 for informed bases on Can e8000
   and +0.05 to +0.25 on Square (start 0.485), with low confidence on Square, which is the first time the learner sees it. If
   no method gains on Square in 100,000 steps, that is a finding about the budget and not about the bases.
6. Initial evaluations: identical across methods within a seed; no statement about their level beyond the base success rate
   (74.5% and 48.5% on 50 episodes, binomial sd 0.06 and 0.07).

Reporting: all 12 runs of each policy, whatever they show; per seed: normalised AUC, start and final success, update KL, actor steps,
cap hits, scaled-back steps, ||mu||^2/2, gains and losses on the shared evaluation seeds, paired AUC differences. Three seeds per policy
support no significance claim; per-point evaluation noise is about 0.07.

## Cost (measured on Square before any run)

Run `costmeasure_square` (square_dsrl_td100_e3000, seed 30, serial, 1 torch thread, nice 10, 2,046 training steps in 2 updates, two
evaluations of 8 episodes), measured on a host with load average about 35, so wall times are upper bounds:

- Whole process: 70.2 s user + 1.4 s system = 71.6 CPU-s (wall 83.5 s), including start-up and checkpoint loading; peak memory 1.4 GB.
- Training rollout: 20.9 s wall for 2,046 steps, 10.2 s per 1,000 steps (environment 20.1 s, policy 0.8 s, PPO update 0.3 s).
- Evaluation: 54.9 s wall for 16 episodes (5,348 low-level steps), 10.3 s per 1,000 steps, 3.4 s per episode; Square episodes are
  long (mean 335 steps, 4 of 8 succeed within the 400-step limit), against about 250 on Can e5000.
- CPU per 1,000 steps: the process used 0.85 of its wall time, so about 8.7 CPU-s per 1,000 steps, the same as the 8.7 measured
  for parallel Can runs (7.5 to 7.8 serial); Square is about 1.3 times more expensive per episode than Can because episodes
  are longer, not per step.

Estimate for one Square run of 100,000 steps (13 updates, final step about 106,000): training 106k steps x 8.7 = 920 CPU-s;
evaluation 600 episodes (initial 50, 9 periodic of 50, final 100) x 335 steps = 201k steps x 8.7 = 1,750 CPU-s; total about
2,700 CPU-s (45 CPU-min), two thirds of it evaluation. Twelve runs: about 32,000 CPU-s = 9 CPU-hours, plus the 12 initial evaluations
of the identity phase (about 150 CPU-s each, 0.5 CPU-hour in addition). On the 6-core quota that is at least 1.6 h; the Can e5000 runs took 8.5
min wall at 8 workers against a 5.5 min ideal, a factor 1.5 on this host, so I expect about 2.5 h wall for the 12 Square runs. The 12 Can
e8000 runs should cost somewhat less (shorter episodes at 74.5% success), about 2 h. 100,000 steps fits for both policies; the budget
is unchanged. Starting the bases-dependent runs needs the probe agent's bases only.

## Implementation audit before selection and RL

The registered random frame uses NumPy seed `3000 + seed`. The initial selector used `1000 + seed`. The selector and driver now
reuse the same frame construction, and the driver verifies supplied random files against the registered seed. The real selections
had not run when this was corrected. The identity gate requires all 50 initial episodes for each method and seed.

The sealed read saves the arrays used in the linear energy calculation for independent audit. It reports the benchmark-success
channel, using the probe discount, alongside the validation objectives and the registry training objective with progress shaping.
This lets the energy-to-AUC analysis use the reward given to PPO. The validation comparator still uses only the validation
objectives. There is no change to the predictions above. Each PPO process uses one Torch thread under the shared-host CPU rule.
