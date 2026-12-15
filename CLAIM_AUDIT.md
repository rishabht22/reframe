# Claim audit

Started 2026-12-14. This file records claims checked against code or saved run outputs. A claim is not marked independently verified because a Markdown summary agrees with the manuscript. Sealed test arrays of `ext_can_e5000_v1`, `ext_can_e8000_v2`, and `ext_square_td100_e3000_v2` were not reopened. Machine-readable rows are in `claim_manifest.json`.

## Checked on 2026-12-14

### The D=16 selected map is not established to be the identity

`runs/phase2/p2f_sched16_v1/result.json` has no weights. Seed 70, the selected seed, has source energy 0.8625 and update-5 return 0.8984. The identity population energy fraction on the mixed reward is 1/2, and its update-5 return is `5 * sqrt(0.02) = 0.7071`. The update-40 returns match: 5.6567 against 5.6569. The abstract's statement that the selected map is the identity was incorrect.

`p2f_sched16_audit_v1` retrained the same five seeds and repeated every source energy and every return, with a maximum absolute difference of 0. The saved map for seed 70 has mean displacement 5.351 from the identity on 65,536 standard normal draws, a largest angle of 3.1416, and a last-layer weight of absolute value 0.435. The inverse round-trip error is 1.3e-13. The map is not the identity. The original result file was not edited.

### Draw budget

`scripts/probe_fitfail.py` sets the real budget at 128 states and `n_est` 256. Cell `c3_noisy_1024x256` uses `scale=8`, which multiplies the state count by 8. Cell `c4_noisy_128x1024` sets `n_est` to 1024, which is four times 256 draws, not eight. The manuscript said eight times as many draws. It now says four.

### Interaction budget

`reframe/experiments/adapt.py` stops after the first update whose executed training-step count is at or beyond 100,000, and `normalized_auc` integrates only up to 100,000, using a later point as an interpolation knot. From `done.json` files, the matched-KL executed totals are 106,141–106,253 on Can e5000, 105,827–105,919 on Can e8000, and 106,266–106,313 on Square. Final success is the evaluation after that last update.

### Oracle and learned closed-loop gaps

Per-seed update-40 returns in `runs/phase2/p2f_loop_far_v1/result.json` average to identity −91.362, oracle residual −32.168, and learned maps −39.827. The saved check values are 59.194 and 51.535. Those are the oracle residual and the maps that were told the pair. The manuscript now names them separately.

### Validation-selected basis

`runs/gonogo_real/result.json` selects PSS because its validation energy, 0.04288, is above the reward-linear energy, 0.03645. The primary gain field is −0.09692, which rounds to −9.7% with interval [−22.0%, 4.9%]. This is a rounding check of the frozen analysis output. The test arrays were not reopened, so the gain was not re-estimated from the raw draws. The phrase "strongest linear basis" is not used for this comparison.

The trained-map point 0.0236 equals the mean of the two per-objective map energies in that file, 0.024776 and 0.022342. The interval [0.0150, 0.0336] is the episode-clustered bootstrap printed by `docs/design/checks/freeze_audit.py` (4000 resamples, generator seed 99) from the one allowed test read. It is not a field of `result.json`. That script was not run again. The test arrays stay sealed, so the interval is traced to its code and not recomputed. Status: supported but not independently reproduced.

### Repeated noise, fit and validation only

The 192 fit and validation files contain 55,296 draws and 354 repeated vectors. 181 of those vectors occur in both splits. Two extra copies sit inside a state that already holds the vector. 281 repeated vectors are estimation draws only, 4 are normalizer draws only, and 69 cross the estimation/normalizer boundary. Test files were not opened. The frozen test sensitivity in `result.json` drops 474 draws. That count was not recomputed from the test arrays.

Version-1 noise for run seed 20261215, probe stream, `(state 0, draw 84)` and `(state 100025, draw 156)` is the same vector. The low 32 bits of those two seeds differ. Version 2 separates them. `tests/probes/test_seed_independence.py` locks that pair.

### Test-split metadata

D-026 records that on 2026-12-12, before the freeze, chunk index and simulated step totals were read for test states 0–7 and 9. The manuscript now says so. The sensitivity without those states, from the frozen `result.json` and not from a new test read, is −9.3% [−22.9%, 6.6%].

## Not yet checked

Every other numerical claim in the manuscript, including the Can and Square AUC tables, the synthetic-gate fractions, and the sign-reward paths. Those rows will be added as they are recomputed. They are not assumed correct.
