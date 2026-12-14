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

## Can e8000 matched-KL results (after the runs)

Recorded 2026-12-14, 00:43 PST, after the driver printed `all done`. Produced by
`docs/design/checks/linear_generality_audit.py --policy can_e8000` from the twelve raw run directories. The script checks
the frozen protocol, the basis hashes, the evaluation schedule, and that the initial episodes match across methods within
each seed. Square has not been run, so its rows of the predictions above are still open. Three seeds support no significance
claim. One evaluation point has binomial noise of about 0.07.

| Method | Seed | AUC | Start | Final [95% Wilson] | Steps (train / eval) | Updates | KL mean [min, max] | Actor steps | Cap hits | Scaled | Prior KL | Explained variance | Clip fraction | Gains / losses |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full_mean | 20 | 0.8203 | 0.80 | 0.78 [0.69, 0.85] | 105842 / 124920 | 13 | 0.010374 [0.010001, 0.010800] | 17.8 | 0 | 0 | 0.2377 | 0.831 | 0.044 | +2 / −3 |
| full_mean | 21 | 0.7725 | 0.76 | 0.73 [0.64, 0.81] | 105846 / 125458 | 13 | 0.010302 [0.010053, 0.010604] | 18.8 | 0 | 0 | 0.2031 | 0.823 | 0.039 | +5 / −6 |
| full_mean | 22 | 0.7116 | 0.72 | 0.77 [0.68, 0.84] | 105874 / 126991 | 13 | 0.010348 [0.010018, 0.010753] | 17.1 | 0 | 0 | 0.2691 | 0.796 | 0.042 | +9 / −5 |
| pss | 20 | 0.7785 | 0.80 | 0.81 [0.72, 0.87] | 105827 / 125500 | 13 | 0.010081 [0.009789, 0.010440] | 51.8 | 1 | 0 | 0.2036 | 0.823 | 0.067 | +4 / −5 |
| pss | 21 | 0.7566 | 0.76 | 0.74 [0.65, 0.82] | 105879 / 125231 | 13 | 0.010082 [0.010008, 0.010231] | 64.7 | 0 | 0 | 0.2131 | 0.788 | 0.076 | +8 / −8 |
| pss | 22 | 0.7649 | 0.72 | 0.75 [0.66, 0.82] | 105919 / 126437 | 13 | 0.010119 [0.010006, 0.010361] | 53.3 | 0 | 0 | 0.1602 | 0.798 | 0.068 | +10 / −9 |
| reward_linear | 20 | 0.7474 | 0.80 | 0.75 [0.66, 0.82] | 105897 / 127290 | 13 | 0.010204 [0.010002, 0.010698] | 50.6 | 0 | 0 | 0.2037 | 0.793 | 0.060 | +2 / −6 |
| reward_linear | 21 | 0.7432 | 0.76 | 0.73 [0.64, 0.81] | 105882 / 126593 | 13 | 0.010188 [0.010007, 0.010751] | 45.9 | 0 | 0 | 0.2542 | 0.797 | 0.063 | +8 / −6 |
| reward_linear | 22 | 0.7812 | 0.72 | 0.79 [0.70, 0.86] | 105866 / 124397 | 13 | 0.010189 [0.010033, 0.010954] | 52.3 | 0 | 0 | 0.2034 | 0.809 | 0.071 | +9 / −6 |
| random | 20 | 0.7401 | 0.80 | 0.77 [0.68, 0.84] | 105894 / 131859 | 13 | 0.010082 [0.010010, 0.010247] | 60.0 | 0 | 0 | 0.1614 | 0.807 | 0.070 | +2 / −8 |
| random | 21 | 0.7662 | 0.76 | 0.81 [0.72, 0.87] | 105917 / 125072 | 13 | 0.010096 [0.010003, 0.010226] | 63.8 | 0 | 0 | 0.1578 | 0.798 | 0.073 | +5 / −3 |
| random | 22 | 0.7853 | 0.72 | 0.80 [0.71, 0.87] | 105837 / 125350 | 13 | 0.010139 [0.010001, 0.010411] | 57.2 | 0 | 0 | 0.1922 | 0.799 | 0.073 | +10 / −4 |

Mean AUC: full mean 0.7681, PSS-style 0.7667, reward-linear 0.7573, random 0.7639.

Paired AUC differences, seeds 20 / 21 / 22:

- full mean minus PSS-style: +0.0418 / +0.0158 / −0.0533 (mean +0.0015)
- full mean minus reward-linear: +0.0729 / +0.0293 / −0.0696 (mean +0.0109)
- full mean minus random: +0.0801 / +0.0063 / −0.0737 (mean +0.0043)
- PSS-style minus reward-linear: +0.0311 / +0.0134 / −0.0163 (mean +0.0094)
- PSS-style minus random: +0.0383 / −0.0095 / −0.0204 (mean +0.0028)
- reward-linear minus random: +0.0072 / −0.0229 / −0.0041 (mean −0.0066)

### Comparison with the predictions

1. Informed 8-direction AUC versus full mean: the seed-mean gaps are −0.0015 (PSS-style) and −0.0109 (reward-linear), both inside ±0.05. Reward-linear seed 20 is outside the per-seed ±0.07 band (−0.0729). The other five informed-versus-full comparisons are inside ±0.07. The energy half of this prediction was already met on the sealed test (PSS-style 0.88 of the all-28 success energy, reward-linear 0.76).
2. PSS-style and reward-linear are within 0.05 of each other on every seed. The sign is not constant.
3. Missed. Random is below both informed bases only on seed 20 (by 0.007 below reward-linear). On seeds 21 and 22 random has the highest AUC of the four methods. The success energies of those random frames are 0.0101, 0.0123, and 0.0086, against 0.0291 for PSS-style, so the energy gap did not appear in the learning curves.
4. Actor steps match the registered bands: full mean 17.1 to 18.8, and the k = 8 methods 45.9 to 64.7. Explained variance is 0.788 to 0.831. Two narrow misses: PSS-style seed 20 has one update at KL 0.009789 and one 20-epoch cap hit; full-mean seed 21 has clip fraction 0.039, below the 0.04 to 0.05 band. Nothing is outside those bands by more than a factor 1.5. No update was scaled back.
5. Missed on headroom. Start-to-final success for PSS-style is +0.01, −0.02, +0.03, and for reward-linear −0.05, −0.03, +0.07. Only the two seed-22 informed runs sit in the +0.03 to +0.15 band. AUC falls below 0.75 for reward-linear seeds 20 and 21 (0.7474, 0.7432), random seed 20 (0.7401), and full mean seed 22 (0.7116). The curves stay near the start rates of 0.72, 0.76, and 0.80.
6. Held. Initial evaluations are identical across the four methods within each seed. Start success is 40/50, 38/50, and 36/50, against the 74.5% base rate on 200 episodes.

The D-037 stop rule still needs the Square energy and the Square learning curves. This checkpoint supports “informed 8-direction steering matches full steering in mean AUC at equal KL” and does not support “random 8-frames are slower.”
