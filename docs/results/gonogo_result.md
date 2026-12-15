# Go/no-go result on can_dppo_e5000 (D-023, D-036)

Test states opened once on 2026-12-12 at 17:36, after the freeze (freeze commit 67c1f99). 128 test states, 128 episodes, 256 estimation and 32 normalizer draws each. Objectives: can_val_a and can_val_deadline. Intervals: 95%, bootstrap by episode. Files: runs/gonogo_real on the NAS. The main numbers were reproduced from the saved arrays with separate code (`docs/design/checks/freeze_audit.py`).

**Rule applied to the trained map: no-go. Reported verdict: inconclusive about nonlinear maps,** because the training procedure failed the synthetic gate (gonogo_gate_results.md).

| Quantity | Estimate |
|---|---|
| Linear energy, PSS-style basis (selected comparator) | 0.0261 [0.0179, 0.0357] |
| Linear energy, reward-linear basis | 0.0209 [0.0138, 0.0294] |
| Energy of the trained map | 0.0236 [0.0150, 0.0336] |
| Gain of the map over PSS-style (primary) | -9.7% [-22.0%, 4.9%] |
| Gain, pooled normalization | -12.9% [-24.1%, -4.0%] |
| Gain of the map over reward-linear (does not enter the verdict) | 12.5% [-7.2%, 36.2%] |
| Draw blocks with a positive gain | 1 of 3 |

- Go conditions: linear energy above zero: met. Gain of at least 15%: not met. Gain interval above zero: not met. Two of three blocks positive: not met. Pooled gain above zero: not met.
- On validation states the same map showed +13.8% [-29%, 42%]. The checkpoint was selected there, and the gain did not carry over.
- Without the nine test states of D-026: -9.3% [-22.9%, 6.6%], same verdict.
- With repeated noise vectors removed (D-029, 474 draws): -8.8% [-22.0%, 7.6%], same verdict.
- With the fitted baseline alone (D-034): -26.4% [-43.9%, -12.4%], same verdict.
- Second-order Hermite energy on the test states: per-state energy not distinguishable from zero (permutation p = 0.44 and 0.41). The part shared across states is small but above its null (p = 0.015 and 0.020, two correlated objectives, not corrected for multiple tests).

What this supports: linear, accessible signal exists in this naturally trained policy, and this trained map does not improve on the validation-selected linear basis by 15%. That basis is the PSS-style basis on this split. It is the better of the two bases compared on validation energy, not a claim that no other linear basis exists.

What it does not support: that no nonlinear Gaussian-preserving map could do so. In the synthetic study the same procedure missed a map with a 30% gain in 55 of 60 datasets.
