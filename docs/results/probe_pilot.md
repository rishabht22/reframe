# Source-phase pilot: can_dppo_e5000 (pipeline check, D-008)

Run: `/ICONAS/users/rishabh/reframe/data/probes/pilot_can_e5000_v1/` (config `configs/probes/pilot_can_e5000.yaml`, driver commit 4f60a72, labels recomputed from commit f402064 or later; analysis JSON in `analysis/pilot_analysis.json`).
Layout: 80/80/80 fit/validation/test episodes plus 128 baseline episodes, assigned before any state was chosen. 64 states per split, 16 estimation draws + 8 independent normaliser draws per state (cont 0); a second continuation for every estimation draw of the first 32 states of each split. **The 64 test-split states were selected but never branched, and no test-split file was loaded or summarised.** Test-split base episodes were collected (they come with the episode assignment) but not read by any analysis.

## Cost
Base episodes 93,870 low-level steps; branches 610,404 (fit 307,384, validation 303,020); total 704,274. 4,096 branches (149 steps each on average), 153,133 decoder calls (CPU, batched per state; decoding is 1.6% of worker wall time). Wall: base 270 s, branching 2,503 s with 12 workers. The account is capped at 6 CPU cores (D-021): summed worker wall time was 29,451 s but CPU time about 8.5e3 s (sampler of /proc, last sample 8,516 CPU-s shortly before the end), i.e. about 12 ms CPU per low-level step (about 83 steps per CPU-second), about 1.8 CPU-s per branch on average. Size confirmatory probes from CPU time. Estimate for 256 states x 64 draws (+25% normaliser draws, one continuation): about 256 x 80 x 149 = 3.0M steps, about 36,000 CPU-s, about 2 h on 5 cores.

## Variance of G within a state (states with two continuations, 32 per split)
Var_x(E[G|x]) = Cov(G1, G2) over the 16 draws; continuation variance = E(G1-G2)^2/2. Fraction of Var(G) due to the first-chunk noise x, 95% CI clustered by episode:

| split | objective | Var(G) | first-chunk fraction |
|---|---|---|---|
| fit | can_train_a | 0.068 | 0.115 [-0.017, 0.253] |
| fit | can_val_a | 0.103 | 0.119 [-0.038, 0.276] |
| fit | can_val_deadline | 0.087 | 0.188 [0.002, 0.346] |
| validation | can_train_a | 0.056 | 0.048 [-0.080, 0.192] |
| validation | can_val_a | 0.077 | 0.059 [-0.060, 0.184] |
| validation | can_val_deadline | 0.077 | 0.093 [-0.046, 0.233] |

(other objectives in the JSON, same pattern). 80-95% of Var(G) is continuation randomness. The first-chunk signal fraction is also an upper bound on any first-order effective energy: energy / Var(G) <= Var_x / Var(G) for every map and basis.

## Effective energy (energy / Var(G), ratio of means, 95% CI clustered by episode; 1 state per episode)
Linear, k = 8 U_R estimated on fit states; "in-sample" values are inflated by selection.

| basis | fit (in-sample if selected) | validation (held out) |
|---|---|---|
| U_R, k=8 | 0.502 [0.216, 1.073] in-sample | -0.037 [-0.192, 0.106] |
| k = D (U = I) | -0.048 [-0.362, 0.197] | -0.192 [-0.608, 0.096] |
| random-k | -0.031 [-0.165, 0.083] | -0.028 [-0.159, 0.114] |
| PSS-style (executed prefix) | -0.028 [-0.215, 0.125] in-sample | -0.122 [-0.365, 0.032] |
| AGOP | 0.047 [-0.058, 0.195] in-sample | -0.060 [-0.219, 0.062] |

Result: **on held-out validation states every basis, including k = D and U_R, is indistinguishable from zero** (D-009 stable-denominator check not met at this size). The fit-state U_R value of 0.50 is selection artefact (0.32 in the eq. 8 normalisation vs 0.017 held out). Main linear comparator on validation by the eq. 8 metric: U_R (0.017 vs AGOP -0.030), both within noise. The AGOP advantage model does not beat the zero model on held-out episodes (MSE 0.770 vs 0.777). U_R: 14 of 28 eigenvalues negative (indefinite), minimum -0.104; bootstrap over 64 episodes: the k-th eigenvalue interval [0.027, 0.046] excludes zero but the minimum eigenvalue is negative in 100% of resamples. Subspace overlap of U_R with random/PSS/AGOP: 0.28/0.29/0.30 (chance 8/28 = 0.29), i.e. no agreement. PSS: 1,856 decoder calls (64 states x 29); executed prefix and full horizon are identical here (he = H = 4), so no sensitivity check exists; response energy of the top 8 directions 99.2% (one direction carries 5.0 of 5.7).

## Sample size for a 15% relative gain (earlier estimate, superseded in its conclusion by D-023)
Earlier estimate, kept for the record: the comparator energy is about 0.017 (CI includes 0), so a 15% relative gain is an absolute difference of about 0.003 and needed 3.4e4 to 3.4e5 states at N = 16 draws (corr 0.9 to 0), 6.4e3 to 6.4e4 at N = 64, if one only adds STATES. If the true linear energy were at the upper CI bound (about 0.1), N = 64, corr 0.5 / 0.9 would need about 930 / 190 states. Variance model var(N) = 0.016 + 0.61/N + 31.6/N^2 from subsamples N <= 16 (extrapolation beyond 16 uncertain; per-state rho is heavy-tailed because v comes from 8 draws).
**Correction:** my statement that a decisive test is "not attainable" was wrong in its conclusion. Estimation noise falls roughly as 1/draws but only as 1/sqrt(states), so adding draws per state is the lever. DECISIONS.md D-023 fixes the design (128 fit / 64 validation / 128 test states, 256 estimation + 32 normaliser draws) and its power simulation (`docs/design/checks/power_draws_vs_states.py`) gives power 0.91-1.00 for a true 15% gain at linear energy 0.02-0.08, with the caveats listed there (known map, equal states, Gaussian noise). The pilot remains inconclusive, not negative.

## rho_NS (D-019), says what is and is not measured
- Plug-in rho_NS on a state with n = 16 is useless: on synthetic data of the same size the plug-in is 0.68 for a perfectly linear Gaussian reward (truth 1.0) and 0.54-0.68 for every noise level, i.e. it mostly measures the finite-sample correlation of 16 numbers with their normal scores. The pilot's raw plug-in 0.55-0.62 (also 0.60-0.66 with two continuations averaged) is therefore not evidence of non-Gaussian structure.
- The cross-continuation estimate (rank scores from continuation 1, response from continuation 2, on the Var(G) scale) gives a ceiling of 0.03-0.10 for all objectives (fit 0.064-0.103, validation 0.031-0.064, CIs up to 0.17), against measured linear k = D energy of -0.29 to +0.05 (CIs about +/-0.3). Synthetic check: this estimator is biased low (0.38 vs truth 0.50) at noise ratio 1 and high (0.46 vs 0.25) at noise ratio 3, so it is not a calibrated bound.
- What can be said: ceiling <= rho_NS(b) x Var_x/Var(G) <= Var_x/Var(G) = 0.05-0.12 point (upper CI 0.18-0.28). A global map shared across states reaches less. There is no measurable first-order headroom above the linear basis at this size, and the headroom that exists is at most about 0.1 in energy/Var(G).

## Pairwise correlation of advantages across draws (within-state centred, pooled)
Fit split: train_a/b/c/clear/path and val_a correlate 0.92-1.00 pairwise (a-c 0.99, a-clear 0.99, a-path 1.00, a-val_a 0.97); deadline 0.89-0.93 with all. Validation split: same except can_train_clear drops to 0.75-0.81 with the others. The objectives act almost as one objective (effort and time terms are small relative to the progress/success component in the advantages, see below). Out-of-span objective can_val_deadline: success criterion changes labels in 17-18% of draws and 63-64% of states, so it is active, but its advantage correlates 0.9+ with the others.

## Objective scales (fit-split base episodes, gamma = 0.99 per low-level step)
Mean discounted return components: progress 0.13, success bonus 0.066 (median success time 186 steps, gamma^186 = 0.15, success rate 0.40), effort term at weight 0.1: -1.40, time term at weight 0.01: -0.91, clearance (w = 2.0) -0.066, path (w = 0.094) -0.066 (constants chosen so each term matches the discounted success bonus). With the p.17 weights the effort term is 20 times the bonus, so train_b and val_a are close to pure effort/time objectives. Clearance h0 = 0.176 m (median carrying height); deadline = 186 steps from the episode start.

## Map-fitting pipeline check (NOT a result)
U_R (k = 8, frozen), 2,000 updates, group batch 16, Adam 3e-4, lambda 1e-3, selection on validation states. Identity start: step-0 gradient norm 0.645 (not zero), train rho 0.317 (in-sample), validation rho 0.029; validation rho never exceeded the step-0 value over 2,000 updates (drifts to about 0), so the selected checkpoint is the identity (hash 6745cc06...). Small random start (scale 0.1): validation -0.015 at step 0, not better afterwards. Residual (non-preserving) control: same step-0 value, no improvement. The random-matched control is degenerate when the selected map is the identity. The code runs end to end; nothing is to be read into the numbers.

## Measurable features vs the PDF list
Recorded per low-level step: object pose (position, quaternion), target pose (Can: centre of the target region; Square: peg; Lift: goal height), end-effector position, gripper finger positions, clearance (object height above the bin floor/table), benchmark success, progress, effort, time. Not recorded: contact forces, minimum distance to obstacles. Square alignment is the nut tilt near the peg (yaw is not defined for the symmetric peg). Alternative Can target ("alternate reachable target") is not implementable under termination at first benchmark success.

## Integration runs
`lift_integration_v1`: first attempt failed (snapshot restore into an environment that had not been reset; that partial directory was deleted by me before the rerun); the rerun worked but ran about 10x too slow because BLAS threads were not pinned (112 s per state). `lift_integration_v2`: correct but written before the per-step start pose (obj_pos0, eef_pos0) was added, so it cannot be read by the current label code. Both are integration artefacts and are not analysed.

## Proposed registry changes
1. Keep p.17 weights (D-020 marks in/out of span) but report by span; the training set is five objectives (a, b, c, clearance, path) plus validation (val_a in-span, deadline out-of-span).
2. The discounted bonus is 0.066 against effort/time penalties of 0.9-1.4. Either use gamma = 0.999 for source returns (bonus 0.83) or scale the bonus; otherwise the objectives are effort/time objectives. Needs a decision before freezing.
3. Advantages are 0.9-1.0 correlated; add objectives that actually change behaviour (a speed objective with a hard deadline, an effort-dominated one is the opposite of success), or accept that the source set is one objective.
4. Square: calibrate align weight and deadline on Square episodes (placeholders are refused by the registry until then).
5. Drop the alternate Can target (incompatible with termination) or change termination for that objective.
