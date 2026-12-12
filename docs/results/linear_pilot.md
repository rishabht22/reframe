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

---

# Results (appended after the predictions above were committed; nothing above was changed)

Runs `lin_can_{reward_linear,pss,random}_s{0,1,2}_100k` and the finished full-mean runs `ppo_can_full_s{0,1,2}_100k`, all
`can_dppo_e5000`, plain success, 8 workers, same seed and evaluation seeds per seed index, seeding version 1.
Check at zero mean shift: the initial evaluation (50 episodes) of all nine new runs equals the full-mean run with the same
seed episode by episode (success, return, length, decisions all identical; prior distance exactly 0). Training ends at
106,123 to 106,231 steps (13 updates each).

| method | seed | AUC 0-100k | start | final (n=100) | final on the 50 shared seeds (start -> final) | fail->success / success->fail | mean update KL | final ||mu||^2/2 |
|---|---|---|---|---|---|---|---|---|
| full mean (k=28) | 0 | 0.511 | 0.42 | 0.59 | 0.42 -> 0.64 | 12 / 1 | 0.0140 | 0.284 |
| full mean | 1 | 0.497 | 0.38 | 0.60 | 0.38 -> 0.66 | 14 / 0 | 0.0141 | 0.228 |
| full mean | 2 | 0.567 | 0.46 | 0.70 | 0.46 -> 0.76 | 17 / 2 | 0.0142 | 0.259 |
| reward-linear | 0 | 0.477 | 0.42 | 0.57 | 0.42 -> 0.54 | 10 / 4 | 0.0078 | 0.165 |
| reward-linear | 1 | 0.436 | 0.38 | 0.54 | 0.38 -> 0.60 | 11 / 0 | 0.0080 | 0.152 |
| reward-linear | 2 | 0.572 | 0.46 | 0.57 | 0.46 -> 0.62 | 13 / 5 | 0.0079 | 0.169 |
| PSS-style | 0 | 0.508 | 0.42 | 0.62 | 0.42 -> 0.70 | 14 / 0 | 0.0078 | 0.147 |
| PSS-style | 1 | 0.511 | 0.38 | 0.65 | 0.38 -> 0.60 | 13 / 2 | 0.0077 | 0.233 |
| PSS-style | 2 | 0.549 | 0.46 | 0.60 | 0.46 -> 0.58 | 13 / 7 | 0.0077 | 0.154 |
| random | 0 | 0.407 | 0.42 | 0.51 | 0.42 -> 0.54 | 9 / 3 | 0.0078 | 0.193 |
| random | 1 | 0.418 | 0.38 | 0.48 | 0.38 -> 0.46 | 7 / 3 | 0.0078 | 0.182 |
| random | 2 | 0.477 | 0.46 | 0.46 | 0.46 -> 0.58 | 9 / 3 | 0.0082 | 0.126 |

Mean AUC over the three seeds: full mean 0.525, reward-linear 0.495, PSS-style 0.523, random 0.434. Paired AUC differences
per seed (seeds 0, 1, 2; raw, no interval, no significance claim):

| contrast | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| PSS - reward-linear | +0.032 | +0.075 | -0.022 |
| random - reward-linear | -0.070 | -0.018 | -0.095 |
| random - PSS | -0.102 | -0.093 | -0.072 |
| reward-linear - full mean | -0.035 | -0.061 | +0.004 |
| PSS - full mean | -0.003 | +0.014 | -0.018 |
| random - full mean | -0.105 | -0.079 | -0.090 |

Evaluation-noise reminder: each evaluation point has n = 50 (Wilson half-width about 0.13), so single points in the curves
are noisy; AUC averages ten such points. Seeds are the units; with three seeds nothing here is a significance claim.

## Optimisation: the KL budget is not equal across k

The k = 8 methods never reach the update-KL stop (0 early stops in 13 updates in all nine runs, mean KL 0.008, maximum
0.011) while the full-mean runs sit at 0.014 and early-stop in 2 to 5 of 13 updates. With the same learning rate and the
same 32 actor steps per update, the 8-dimensional mean moves less in KL than the 28-dimensional one. So at equal update
count the methods have spent different latent-KL budgets (final ||mu||^2/2: full mean 0.23-0.28, k = 8 0.13-0.23); the
settings are identical across methods as required, but the step size, not the KL target, limits the k = 8 runs. The
comparison is a comparison at equal updates, not at equal KL. Per unit of KL spent the ordering of random against the
informed bases is the same as per update (random reaches ||mu||^2/2 of 0.13-0.19, comparable to PSS and reward-linear
0.15-0.23, with the lowest success).

## Comparison with the predictions

Primary prediction (eq. 8 normalisation, all marginal intervals overlap): a tie among reward-linear, PSS-style and random, with
PSS >= reward-linear weakly and random seed 1 slowest, random seed 0 fastest.
* PSS >= reward-linear: the paired differences are +0.032, +0.075, -0.022 (2 of 3 seeds in the predicted direction;
  mean +0.028). Consistent with the weak prediction and with a tie.
* Tie among the three: NOT borne out for random. Random is below PSS in all three seeds (-0.10, -0.09, -0.07) and below
  reward-linear in all three (-0.07, -0.02, -0.095). A tie between the two informed bases fits (signs differ across seeds).
* Seed order within random: predicted seed 0 fastest and seed 1 slowest; observed AUC 0.407, 0.418, 0.477, i.e. seed 2 best,
  seed 0 worst. This prediction FAILED (the validation energies of single random bases, with intervals that overlap zero or
  each other, did not rank the single bases).
* Full mean at least as fast as any k = 8 basis (ties allowed): consistent. Full mean is above reward-linear in 2 of 3 seeds,
  within +-0.02 of PSS, and about 0.09 above random in all three.

Secondary prediction (D-033, pooled energy: random 0.008 to 0.015 below PSS-style 0.060 and reward-linear 0.046): random learns
more slowly than both informed bases. Observed in 3 of 3 seeds for both contrasts (AUC and final success: random final 0.46 to
0.51 against 0.54 to 0.65). The pooled normalisation fits better than the per-state normalisation of eq. 8 for the
contrast of informed against random bases, because eq. 8 predicts a tie there and the data show a consistent gap; neither
normalisation separates reward-linear from PSS-style, and the data do not either (differences of both signs). This is three
seeds of one objective on one policy; no significance is claimed, and the energies, being on can_train_a rather than plain
success, are only an approximation of the quantity learned.

## Source cost (separately from the 100,000 RL steps each run used)

Reward-linear: 5,276,393 low-level steps and 1,324,452 decoder calls of fit-split branching (plus 2,517,234 steps of the
validation split used for the predictions); PSS-style: 59,392 decoder calls; random: none. These source costs exceed the
100,000-step RL budget by a factor of about 50 for the reward-linear basis, which a one-off target would have to count.
