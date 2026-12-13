# KL-matched source check (D-035): full mean against PSS-style at equal KL per update

Written and committed BEFORE any of these runs started. Runs not yet started when this was written.

## Design

can_dppo_e5000, plain success (`success_original`, a source objective), 100,000 steps, seeds 10, 11, 12, 8 workers, seeding
version 2, `kl_mode: target` (the actor takes minibatch steps until the batch-mean latent KL to the old policy reaches
0.01, at most 20 epochs; a final step that overshoots by more than 10% is scaled back by interpolating the actor
parameters; the critic keeps its own 4 epochs), everything else as `configs/rl/default.yaml`. Methods: full mean (k = 28,
U = I) and the PSS-style basis (k = 8) saved for the pilot (`bases/can_e5000_v1/U_pss.npy`, unchanged). New run
directories; seeds 10-12 are new (the pilot used 0-2), so no pairing with the earlier runs is claimed. Paired comparisons
are made between the two methods on the same seed (same environment and evaluation seeds, same initial evaluation).

## Questions

1. Do both methods really spend 0.01 per update? (KL reached per update, number of actor steps, how often the 20-epoch cap is hit, how often the last step is scaled back.)
2. Is learning stable at that KL (no divergence, no collapse, update KL on target, critic explained variance)?
3. At equal KL, how does full mean compare with k = 8? (Normalised AUC to 100,000 steps, start and final success, paired gains and losses on the 50 shared evaluation seeds, per seed.)

## Expectation (stated before seeing any run)

1. Full mean reaches 0.01 in about 16 to 24 actor steps (the pilot runs spent 0.014 with early stopping at a threshold of 0.015, and
   about 32 steps when not stopped). k = 8 needed all 32 steps for 0.008 at lr 3e-4, so I expect it to need roughly
   1.3 to 2 times as many steps (7 to 10 epochs), well below the cap of 20; the cap should not be hit. Scaled-back last steps are
   expected in a minority of updates for both methods. If the cap is hit in k = 8 updates, the learning rate rather than
   the target limits it and this will be reported.
2. Learning is stable: update KL within 0.0090 to 0.0110 in every update by construction; success rises over 13 updates;
   critic explained variance near 0.7 as before. A larger number of actor steps per batch (the 2048-sample batch is reused for
   up to 20 epochs) raises the ratio clip fraction (I expect 0.15 to 0.35 for k = 8, against about 0.10 before) and may
   make the surrogate gradient noisier; I do not expect divergence.
3. At equal KL, full mean and PSS-style learn at similar speed in early learning, because the first-order gain per unit KL is
   sqrt(energy) and the energy of the PSS basis (0.044 per-state normalised, 0.060 pooled) is of the same order as that of all
   28 directions (0.079, 0.066): expected AUC difference (PSS minus full mean) within +-0.05, sign not predicted, with three
   seeds no significance claim. If full mean learns faster at equal KL this indicates that the eight PSS directions miss
   useful directions; if PSS learns faster it indicates that concentrating the KL budget helps. Either would be a
   finding; a tie is the expectation.

Not used for: selecting hyperparameters of the main suite (the target KL, learning rate and epochs stay as registered).

## Extension (D-037): three more methods, 15 runs

Written and committed BEFORE any run of the extended set started (no run of this check has started so far).

Methods per seed (10, 11, 12), same settings as above for all five:

| method | k | U | T |
|---|---|---|---|
| full mean | 28 | identity | identity |
| PSS-style | 8 | `bases/can_e5000_v1/U_pss.npy` (identical to the selection's `U.npy`, checked: max abs difference 0.0) | identity |
| reward-linear | 8 | `runs/gonogo_real/selection/U_other.npy` (the all-pairs basis; not the old pilot basis) | identity |
| random | 8 | a new fixed Haar 8-frame per seed (`U_rand_s{10,11,12}.npy`, generated from numpy seed 2000 + seed) | identity |
| trained map | 8 | the selection's `U.npy` (the PSS-style basis) | the frozen `map.pt` (`tuned_seq_p8/adapted_sequential`), not retrained or changed |

The map is loaded by `reframe.steering.policy.load_selection_map` (rebuilt as in `docs/design/checks/freeze_audit.py`, hashes of
`map.pt`, `settings.json` and `U.npy` checked against `selection.json` and `freeze.json`). The tests in
`tests/steering/test_selection_map.py` check that it reproduces the audit (inverse error 8e-15 in float64, radius preserved,
moved rms 0.386), that the decoder receives x = T(z) with z = eps + U mu, and that log-probabilities are computed on y = U^T z
(R^8) and not on x. Only `freeze.json` of the probe data was read, for the hashes.

Initial evaluation. At zero shift the four linear methods hand the decoder the same noise as full mean and must reproduce its
initial evaluation episode by episode (the driver stops before any training if one differs). The trained map hands it T(eps):
the same distribution, different draws, so its episode outcomes may differ and are not required to match. They are compared by a
two-proportion test of the pooled success count over the three seeds (150 episodes against 150 for full mean), and one extra
initial evaluation per seed with z = T^{-1}(eps) (`scripts/map_inverse_initial.py`) must reproduce the linear methods exactly.

Order: seed 10 with all five methods, then 11, then 12, one run at a time, 8 workers at nice 10 (`scripts/run_kl_matched.py`).

### Predictions for the added methods (from D-037, fixed before the runs)

- Pooled energies on test states: PSS-style 0.037, trained map 0.032, reward-linear 0.029; random bases 0.008 to 0.015 (can_train_a
  validation). Learning speed at matched KL should scale with the square root of the energy, i.e. relative to PSS-style about
  0.93 for the trained map, 0.89 for reward-linear and 0.46 to 0.64 for random.
- Expected ordering of normalised AUC to 100,000 steps: random is the slowest in every seed; PSS-style, trained map and
  reward-linear are close to each other. Trained map minus PSS-style within +-0.05 (no better, the energy result), reward-linear
  minus PSS-style within +-0.05 with a slightly negative expected sign; full mean minus PSS-style as stated above (a tie).
  The margin by which random falls below the informed bases is predicted to be about the one seen in the pilot (0.09 below
  full mean, 0.09 below PSS-style), a little larger at equal KL because the random runs no longer spend less KL.
- All five methods spend the same KL per update by construction (0.0090 to 0.0110). The KL of a step depends on the movement
  of mu and not on the energy of the basis, so the number of actor steps should be similar for all k = 8 methods (about 1.3 to
  2 times that of full mean, as above); a clear difference between the k = 8 methods would be reported.
- Initial success (zero shift): identical to full mean for the four linear methods in every seed. The trained map's initial
  success is a draw from the same distribution (about 0.4 for these seeds, binomial sd 0.07 for 50 episodes): I expect the pooled
  two-proportion test not to reject equality.

Reporting: all 15 runs, whatever they show. Per seed: normalised AUC, start and final success, update KL, actor steps, cap hits,
scaled-back steps, ||mu||^2/2, paired AUC differences on the same seed. Three seeds support no significance claim.

## Results (all 15 runs, seeds 10, 11, 12; 100,000-step budget, each run ended after update 13 at 106k to 107k steps)

Produced by `scripts/summarize_kl_matched.py`. AUC is the normalised area under the success curve over 0 to 100,000 steps with
bounds [0, 1], from the evaluation points (50 episodes each, 100 at the end). "Start" is the initial evaluation (50
episodes, success rate). Actor steps are minibatch steps per update (8 per epoch). "Scaled" counts updates whose last step was
scaled back. Gains and losses compare initial and final evaluation on the 50 shared evaluation seeds.

| method | seed | AUC | start | final (n=100) | updates | update KL mean [min,max] | actor steps | cap hits | scaled | ||mu||^2/2 end | expl. var | clip frac | gains / losses (50 shared) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full_mean | 10 | 0.481 | 0.44 | 0.62 [0.52,0.71] | 13 | 0.0103 [0.0100,0.0110] | 18.3 | 0 | 1 | 0.236 | 0.81 | 0.040 | +12 / -5 |
| full_mean | 11 | 0.560 | 0.50 | 0.60 [0.50,0.69] | 13 | 0.0103 [0.0100,0.0107] | 17.6 | 0 | 1 | 0.323 | 0.78 | 0.048 | +12 / -7 |
| full_mean | 12 | 0.597 | 0.48 | 0.68 [0.58,0.76] | 13 | 0.0103 [0.0100,0.0110] | 18.6 | 0 | 1 | 0.222 | 0.79 | 0.043 | +11 / -1 |
| pss | 10 | 0.530 | 0.44 | 0.66 [0.56,0.75] | 13 | 0.0101 [0.0100,0.0108] | 62.8 | 0 | 0 | 0.212 | 0.81 | 0.078 | +16 / -2 |
| pss | 11 | 0.554 | 0.50 | 0.65 [0.55,0.74] | 13 | 0.0101 [0.0100,0.0104] | 54.8 | 0 | 0 | 0.175 | 0.77 | 0.076 | +14 / -7 |
| pss | 12 | 0.590 | 0.48 | 0.72 [0.63,0.80] | 13 | 0.0101 [0.0100,0.0105] | 64.8 | 0 | 0 | 0.185 | 0.77 | 0.076 | +13 / -2 |
| reward_linear | 10 | 0.586 | 0.44 | 0.67 [0.57,0.75] | 13 | 0.0101 [0.0100,0.0105] | 56.8 | 0 | 0 | 0.329 | 0.81 | 0.067 | +19 / -7 |
| reward_linear | 11 | 0.540 | 0.50 | 0.58 [0.48,0.67] | 13 | 0.0101 [0.0100,0.0107] | 54.1 | 0 | 0 | 0.150 | 0.77 | 0.068 | +11 / -6 |
| reward_linear | 12 | 0.628 | 0.48 | 0.73 [0.64,0.81] | 13 | 0.0101 [0.0100,0.0106] | 60.0 | 0 | 0 | 0.304 | 0.77 | 0.078 | +12 / -0 |
| random | 10 | 0.422 | 0.44 | 0.46 [0.37,0.56] | 13 | 0.0101 [0.0100,0.0102] | 65.6 | 0 | 0 | 0.142 | 0.80 | 0.080 | +4 / -4 |
| random | 11 | 0.479 | 0.50 | 0.52 [0.42,0.62] | 13 | 0.0101 [0.0100,0.0102] | 58.2 | 0 | 0 | 0.172 | 0.80 | 0.073 | +7 / -5 |
| random | 12 | 0.504 | 0.48 | 0.56 [0.46,0.65] | 13 | 0.0101 [0.0100,0.0103] | 54.7 | 0 | 0 | 0.194 | 0.76 | 0.076 | +7 / -2 |
| trained_map | 10 | 0.531 | 0.48 | 0.63 [0.53,0.72] | 13 | 0.0101 [0.0100,0.0103] | 52.8 | 0 | 0 | 0.193 | 0.80 | 0.070 | +10 / -3 |
| trained_map | 11 | 0.515 | 0.40 | 0.59 [0.49,0.68] | 13 | 0.0101 [0.0100,0.0104] | 55.8 | 0 | 0 | 0.177 | 0.77 | 0.066 | +14 / -4 |
| trained_map | 12 | 0.503 | 0.44 | 0.61 [0.51,0.70] | 13 | 0.0101 [0.0100,0.0103] | 67.5 | 0 | 0 | 0.216 | 0.75 | 0.083 | +11 / -5 |


Mean over seeds: full_mean AUC 0.546, pss AUC 0.558, reward_linear AUC 0.585, random AUC 0.468, trained_map AUC 0.516

Paired AUC differences (same seed), per seed s10 / s11 / s12 and mean:
- full_mean minus pss: -0.049 / +0.007 / +0.007  mean -0.012
- trained_map minus pss: +0.001 / -0.038 / -0.087  mean -0.041
- reward_linear minus pss: +0.056 / -0.013 / +0.039  mean +0.027
- random minus pss: -0.108 / -0.075 / -0.086  mean -0.089
- random minus reward_linear: -0.163 / -0.061 / -0.124  mean -0.116
- random minus full_mean: -0.059 / -0.081 / -0.093  mean -0.078

Initial success, trained map (z = x draw) vs full mean, pooled over 3 seeds: 66/150 vs 71/150, two-proportion z = -0.58, two-sided p = 0.56

Identity checks before training (all passed): the three linear methods reproduced the full-mean initial evaluation episode by
episode in all three seeds, and so did the trained map evaluated with z = T^{-1}(x) (float64 copy of the map; an earlier
version that went through the float32 copy of the map changed a few episode lengths at the 1e-7 level and was fixed before
any training, the directories were removed and rebuilt). The trained map with z = x draws is a different sample of the same
distribution: outcomes agree on 42, 33 and 38 of 50 episodes.

### Comparison with the predictions

1. KL (question 1): confirmed. Every update of every run spent 0.0100 to 0.0110 (means 0.0101 for k = 8, 0.0103 for full mean). The 20-epoch
   cap was never hit. Full mean needed 17.6 to 18.6 actor steps (predicted 16 to 24: confirmed), with one scaled-back last step per
   run. The k = 8 methods needed 52.8 to 67.5 steps, 6.6 to 8.4 epochs (predicted "1.3 to 2 times as many, 7 to 10 epochs":
   the epoch range holds, the multiplier does not, the observed ratio to full mean is 3.0 to 3.7; the prediction contained
   both numbers and they were inconsistent). No k = 8 update was scaled back (predicted: a minority). The three k = 8 bases
   need similar numbers of steps, as predicted; the trained map is not different from the PSS-style basis here.
2. Stability (question 2): no divergence or collapse in any run. Explained variance 0.75 to 0.81 (predicted near 0.7). Clip fraction was
   0.066 to 0.083 for k = 8 and 0.040 to 0.048 for full mean, lower than predicted (0.15 to 0.35 for k = 8); that part of the
   prediction was wrong.
3. Full mean against PSS-style (question 3): paired AUC difference -0.049, +0.007, +0.007 (mean -0.012); within +-0.05 as predicted (a
   tie), the first seed only just.
4. Trained map minus PSS-style: +0.001, -0.038, -0.087 (mean -0.041). Predicted within 0.05; the mean is, the third seed is not,
   and the sign is negative in two of three seeds. The map did not help in any seed.
5. Reward-linear minus PSS-style: +0.056, -0.013, +0.039 (mean +0.027). Predicted within +-0.05 with a slightly negative sign (from the
   lower energy 0.029 against 0.037); the sign was positive on average and the first seed is outside the band. Reward-linear has the highest mean AUC
   of the five (0.585), against the energy ordering.
6. Random: below PSS-style by 0.108, 0.075, 0.086 (mean -0.089, about the pilot's 0.09) and below full mean in every seed, as predicted.
   "Slowest in every seed" holds in seeds 10 and 11 but not in 12, where the trained map is lower by 0.001 (0.503 against 0.504).
7. Initial success of the trained map (z = x draw) pooled: 66/150 against 71/150 for full mean, two-proportion z = -0.58, p = 0.56: no
   evidence of a difference, as expected.
8. Learning speed by square root of energy (D-037): the order trained map 0.93, reward-linear 0.89 of PSS-style is not what was
   seen (reward-linear above PSS-style, trained map below). Read with care: three seeds, evaluation of 50 episodes per point
   (binomial sd of one point 0.07), AUC differences of 0.05 are within what evaluation noise can produce. No significance claim.

What can be said: at equal KL, all four of full mean, PSS-style, reward-linear and the frozen trained map learn at a similar pace
(mean AUC 0.52 to 0.59; per-seed spread among them up to 0.1), and random 8-frames are slower (mean 0.47). The frozen map is not
better than its own basis in this setting (mean -0.04, one seed -0.09); this agrees with the go/no-go energy result and does not
contradict it. These runs used the success objective on the source policy only.
