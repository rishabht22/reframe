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
