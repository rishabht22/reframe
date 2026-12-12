# Linear-baseline RL pilot (D-032): bases and predictions, fixed before any training

Written and committed BEFORE the first pilot run. Policy `can_dppo_e5000`, plain success (a source objective), 100,000
steps, seeds 0, 1, 2, k = 8, PPO settings as in the full-mean runs.

## Bases (built by `scripts/build_bases.py` from the FIT states of `data/probes/ext_can_e5000_v1` only)

Files: `/ICONAS/users/rishabh/reframe/runs/adapt/bases/can_e5000_v1/` (`manifest.json`, `energies.json`).
Fit-state data hash `6e933d6f4254...`, validation-state data hash `373aae0c8d1b...`, registry `7c2b6b3217f8...`, 128 fit states, 64 validation states.
The test split was never opened (the script reads data only through `load_source` for the splits "fit" and "validation").

| basis | file SHA-256 (first 12) | note |
|---|---|---|
| U_R | `8ea93a73f1ff` | reward-linear: decide() estimator (A/B cross-fit, symmetrised, top 8 of M), training objectives can_train_{a,b,c,clear,path}, eps=0.00345 |
| U_pss | `4d6cf1196c5d` | PSS-style: decoder-response Gram at the fit-state observations (16 replicas x 128 states, forward differences, delta 0.05) |
| U_rand_s0 | `f0fb81d3e842` | Haar-random, RL seed 0 |
| U_rand_s1 | `1da2b7e3a60b` | Haar-random, RL seed 1 |
| U_rand_s2 | `5168091266ee` | Haar-random, RL seed 2 |

Orthonormality error of every basis below 1e-15. Advantages are returns minus the per-state mean over the 256 estimation
draws (as in `docs/design/checks/extension_signal.py`); the normaliser v is the variance over the 32 independent draws.

## Source cost (given separately from the RL steps)

* reward-linear: the fit-split branching, 5,276,393 low-level steps and 1,324,452 decoder calls
  (shared with every reward-informed method; the validation split used for these predictions cost another
  2,517,234 steps).
* PSS-style: 59,392 additional decoder calls (no simulator steps), on the same fit states.
* random: none.

## Predicted energy on VALIDATION states, objective can_train_a

All-pairs energy e / (v + eps), mean over the 64 validation states, 95% interval clustered by episode (4000 resamples).

| basis | energy | 
|---|---|
| all 28 directions (full mean) | 0.0790 [0.0242, 0.1733] |
| reward-linear U_R | 0.0263 [0.0136, 0.0402] |
| PSS-style U_pss | 0.0436 [0.0217, 0.0713] |
| random, seed 0 | 0.0398 [0.0051, 0.1024] |
| random, seed 1 | -0.0025 [-0.0192, 0.0089] |
| random, seed 2 | 0.0222 [0.0033, 0.0570] |

Single coordinate directions (mean energy), strongest first: d27: 0.0149, d20: 0.0137, d13: 0.0106, d15: 0.0079, d9: 0.0074, d24: 0.0067, d12: 0.0041, d17: 0.0036 ... (all 28 in `energies.json`).

Paired differences (episode-clustered): U_R - U_pss = -0.0173 [-0.0376, -0.0047];
U_R - mean of the three random bases = 0.0064 [-0.0235, 0.0265];
U_pss - mean random = 0.0237 [0.0075, 0.0402].

## Predictions (fixed now)

Rule: where the 95% intervals of two bases overlap, a TIE is predicted. Link between energy and learning speed (RQ3): the
first-order gain of a KL-limited mean shift is sqrt(2 delta) |U^T g| (p.5, Proposition 2), so the predicted speed of
early learning scales with sqrt(energy); AUC differences are therefore expected to be small, and no ordering with
overlapping intervals is predicted to be resolved by three seeds.

1. The point estimates order the bases PSS-style (0.044) > reward-linear (0.026) > the mean of the random bases
   (about 0.020). All three marginal intervals overlap (reward-linear [0.014, 0.040],
   PSS [0.022, 0.071], random seed 0 [0.005, 0.102]), so the predicted outcome is a TIE among
   reward-linear, PSS-style and random bases in aggregate. The paired difference favours PSS over reward-linear (interval
   below zero for U_R - U_pss), which is the one contrast whose paired interval excludes zero; it is noted as a
   weak prediction PSS >= reward-linear. Reward-linear is NOT predicted to beat PSS or random.
2. Within the random family the seeds differ: seed 0 has energy comparable to PSS, seed 2 lower, seed 1 about zero
   (interval [-0.019, 0.009] contains 0). Prediction: random seed 1 learns slowest at its seed, random seed 0 fastest.
3. Full mean (all 28 directions, energy 0.079, interval wide) is predicted to learn at least as fast as any k = 8 basis
   in early learning (sqrt-energy ratio about 1.3 over PSS), with ties where intervals overlap (they do).
4. The reward-linear basis captures 33% of the full-mean energy on held-out states; random 8-of-28
   subspaces capture 29% in expectation (0.023).

Notes: the energies are for can_train_a, the registered objective closest to plain success; plain success itself is not a
registry objective. The reward-linear basis was fitted on five training objectives, and its in-sample energy is not the
quantity predicted here. Intervals use 64 validation states from few episodes; a tie is the expected outcome.
