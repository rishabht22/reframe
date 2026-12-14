# Fit-failure audit table

Generated 2026-12-13 from `/ICONAS/users/rishabh/reframe/runs/fit_failure/raw` (396 files) and `raw_a4` (45 files) by `docs/design/checks/fit_failure_audit.py`. Regenerate that script rather than editing this table.

| Cell | Structure | n | Ideal gain | Fitted gain | Share of ideal | Verdicts | Mean update | Residual | Feature R² (identity) | Half-ideal count |
|---|---|---|---|---|---|---|---|---|---|---|
| a1_regress_adapted_parallel | flip | 5 | 0.336 | -0.000 | -0.00 | no-go 5 | — | 1.000 | — | 0/5 |
| a1_regress_adapted_parallel | smooth | 5 | 0.334 | -0.000 | -0.00 | no-go 5 | — | 0.999 | — | 0/5 |
| a1_regress_adapted_parallel | varying | 5 | 0.305 | -0.000 | -0.00 | no-go 5 | — | 0.999 | — | 0/5 |
| a1_regress_adapted_sequential | flip | 5 | 0.336 | 0.001 | 0.00 | no-go 5 | — | 1.003 | — | 0/5 |
| a1_regress_adapted_sequential | smooth | 5 | 0.334 | 0.046 | 0.14 | no-go 5 | — | 0.859 | — | 0/5 |
| a1_regress_adapted_sequential | varying | 5 | 0.305 | 0.052 | 0.17 | no-go 5 | — | 0.859 | — | 0/5 |
| a1_regress_small_random | flip | 5 | 0.336 | -0.001 | -0.00 | no-go 5 | — | 1.001 | — | 0/5 |
| a1_regress_small_random | smooth | 5 | 0.334 | -0.001 | -0.00 | no-go 5 | — | 0.931 | — | 0/5 |
| a1_regress_small_random | varying | 5 | 0.305 | -0.001 | -0.00 | no-go 5 | — | 0.931 | — | 0/5 |
| a2_start_at_good_noiseless | flip | 5 | 0.374 | 0.133 | 0.36 | go 1, inconclusive 1, no-go 3 | 270 | — | — | 0/5 |
| a2_start_at_good_noiseless | smooth | 5 | 0.364 | 0.163 | 0.45 | go 5 | 170 | — | — | 0/5 |
| a2_start_at_good_noiseless | varying | 5 | 0.314 | 0.168 | 0.54 | go 3, inconclusive 2 | 200 | — | — | 3/5 |
| a2_start_at_good_noisy | flip | 5 | 0.336 | 0.003 | 0.01 | no map selected 4, no-go 1 | 10 | — | — | 0/5 |
| a2_start_at_good_noisy | smooth | 5 | 0.334 | 0.075 | 0.22 | no-go 5 | 50 | — | — | 0/5 |
| a2_start_at_good_noisy | varying | 5 | 0.305 | 0.095 | 0.31 | inconclusive 3, no-go 2 | 50 | — | — | 0/5 |
| a3_regress_standard_ALIGNED_pairing | flip | 5 | 0.311 | 0.301 | 0.97 | go 5 | — | 0.019 | — | 5/5 |
| a3_regress_standard_ALIGNED_pairing | smooth | 5 | 0.320 | 0.320 | 1.00 | go 5 | — | 0.000 | — | 5/5 |
| a3_regress_standard_ALIGNED_pairing | varying | 5 | 0.342 | 0.343 | 1.00 | go 5 | — | 0.000 | — | 5/5 |
| a4_feature_corr_adapted_parallel | flip | 5 | 0.336 | -0.798 | -2.37 | no-go 5 | — | — | 0.597 (0.000) | 0/5 |
| a4_feature_corr_adapted_parallel | smooth | 5 | 0.334 | -0.707 | -2.12 | no-go 5 | — | — | 0.576 (0.117) | 0/5 |
| a4_feature_corr_adapted_parallel | varying | 5 | 0.305 | -0.712 | -2.33 | no-go 5 | — | — | 0.576 (0.117) | 0/5 |
| a4_feature_corr_adapted_sequential | flip | 5 | 0.336 | -0.356 | -1.06 | inconclusive 1, no-go 4 | — | — | 0.590 (0.000) | 0/5 |
| a4_feature_corr_adapted_sequential | smooth | 5 | 0.334 | -0.307 | -0.92 | inconclusive 1, no-go 4 | — | — | 0.710 (0.117) | 0/5 |
| a4_feature_corr_adapted_sequential | varying | 5 | 0.305 | -0.241 | -0.79 | go 1, inconclusive 1, no-go 3 | — | — | 0.710 (0.117) | 0/5 |
| a4_feature_corr_small_random | flip | 5 | 0.336 | -0.485 | -1.44 | no-go 5 | — | — | 0.456 (0.000) | 0/5 |
| a4_feature_corr_small_random | smooth | 5 | 0.334 | -0.659 | -1.97 | no-go 5 | — | — | 0.653 (0.117) | 0/5 |
| a4_feature_corr_small_random | varying | 5 | 0.305 | -0.647 | -2.12 | no-go 5 | — | — | 0.653 (0.117) | 0/5 |
| b1_noiseless_x8_start0 | flip | 4 | 0.384 | 0.309 | 0.80 | go 4 | 1625 | — | — | 4/4 |
| b1_noiseless_x8_start0 | smooth | 4 | 0.372 | 0.282 | 0.76 | go 4 | 1575 | — | — | 4/4 |
| b1_noiseless_x8_start0 | varying | 4 | 0.337 | 0.366 | 1.09 | go 4 | 1250 | — | — | 4/4 |
| b1_noiseless_x8_start1 | flip | 4 | 0.384 | 0.334 | 0.87 | go 4 | 1775 | — | — | 4/4 |
| b1_noiseless_x8_start1 | smooth | 4 | 0.372 | 0.285 | 0.77 | go 4 | 1512 | — | — | 4/4 |
| b1_noiseless_x8_start1 | varying | 4 | 0.337 | 0.386 | 1.14 | go 4 | 1238 | — | — | 4/4 |
| b1_noiseless_x8_start2 | flip | 4 | 0.384 | 0.314 | 0.82 | go 4 | 1712 | — | — | 4/4 |
| b1_noiseless_x8_start2 | smooth | 4 | 0.372 | 0.296 | 0.80 | go 4 | 1462 | — | — | 4/4 |
| b1_noiseless_x8_start2 | varying | 4 | 0.337 | 0.394 | 1.17 | go 4 | 1350 | — | — | 4/4 |
| b2_noiseless_x8_long | flip | 4 | 0.384 | 0.311 | 0.81 | go 4 | 1988 | — | — | 4/4 |
| b2_noiseless_x8_long | smooth | 4 | 0.372 | 0.282 | 0.76 | go 4 | 1575 | — | — | 4/4 |
| b2_noiseless_x8_long | varying | 4 | 0.337 | 0.366 | 1.09 | go 4 | 1250 | — | — | 4/4 |
| c1_noiseless_128x256 | flip | 5 | 0.374 | 0.117 | 0.31 | inconclusive 1, no-go 4 | 240 | — | — | 0/5 |
| c1_noiseless_128x256 | smooth | 5 | 0.364 | 0.143 | 0.39 | go 2, inconclusive 2, no-go 1 | 180 | — | — | 0/5 |
| c1_noiseless_128x256 | varying | 5 | 0.314 | 0.174 | 0.55 | go 3, inconclusive 1, no-go 1 | 370 | — | — | 2/5 |
| c2_noisy_128x256 | flip | 5 | 0.336 | 0.007 | 0.02 | no map selected 3, no-go 2 | 20 | — | — | 0/5 |
| c2_noisy_128x256 | smooth | 5 | 0.334 | 0.010 | 0.03 | no map selected 2, no-go 3 | 30 | — | — | 0/5 |
| c2_noisy_128x256 | varying | 5 | 0.305 | 0.004 | 0.01 | no map selected 2, no-go 3 | 30 | — | — | 0/5 |
| c3_noisy_1024x256 | flip | 5 | 0.309 | 0.062 | 0.20 | no-go 5 | 550 | — | — | 0/5 |
| c3_noisy_1024x256 | smooth | 5 | 0.314 | 0.102 | 0.33 | inconclusive 2, no-go 3 | 360 | — | — | 0/5 |
| c3_noisy_1024x256 | varying | 5 | 0.322 | 0.096 | 0.30 | inconclusive 2, no-go 3 | 600 | — | — | 0/5 |
| c4_noisy_128x1024 | flip | 5 | 0.316 | 0.058 | 0.18 | no-go 5 | 100 | — | — | 0/5 |
| c4_noisy_128x1024 | smooth | 5 | 0.317 | 0.090 | 0.28 | no-go 5 | 110 | — | — | 0/5 |
| c4_noisy_128x1024 | varying | 5 | 0.311 | 0.070 | 0.22 | no-go 5 | 140 | — | — | 0/5 |
| d1_UR8_noisy_128x256 | flip | 5 | 0.336 | 0.014 | 0.04 | no-go 5 | 190 | — | — | 0/5 |
| d1_UR8_noisy_128x256 | smooth | 5 | 0.334 | 0.031 | 0.09 | no map selected 1, no-go 4 | 90 | — | — | 0/5 |
| d1_UR8_noisy_128x256 | varying | 5 | 0.305 | 0.025 | 0.08 | no-go 5 | 90 | — | — | 0/5 |
| d2_UR16_noisy_128x256 | flip | 5 | 0.336 | -0.020 | -0.06 | no map selected 2, no-go 3 | 160 | — | — | 0/5 |
| d2_UR16_noisy_128x256 | smooth | 5 | 0.334 | -0.000 | -0.00 | no map selected 1, no-go 4 | 130 | — | — | 0/5 |
| d2_UR16_noisy_128x256 | varying | 5 | 0.305 | 0.010 | 0.03 | no-go 5 | 60 | — | — | 0/5 |
| d3_UR8_noiseless_x8 | flip | 4 | 0.384 | 0.232 | 0.60 | go 4 | 1912 | — | — | 4/4 |
| d3_UR8_noiseless_x8 | smooth | 4 | 0.372 | 0.235 | 0.63 | go 4 | 1875 | — | — | 4/4 |
| d3_UR8_noiseless_x8 | varying | 4 | 0.337 | 0.284 | 0.84 | go 4 | 1900 | — | — | 4/4 |
| d4_UR16_noiseless_x8 | flip | 4 | 0.384 | 0.207 | 0.54 | go 4 | 1950 | — | — | 3/4 |
| d4_UR16_noiseless_x8 | smooth | 4 | 0.372 | 0.203 | 0.55 | go 4 | 1788 | — | — | 4/4 |
| d4_UR16_noiseless_x8 | varying | 4 | 0.337 | 0.259 | 0.77 | go 4 | 1762 | — | — | 4/4 |
| e1_pair0.05_UR | flip | 5 | 0.244 | 0.023 | 0.09 | no map selected 1, no-go 4 | 100 | — | — | 0/5 |
| e1_pair0.05_UR | smooth | 5 | 0.243 | 0.021 | 0.09 | no map selected 1, no-go 4 | 140 | — | — | 0/5 |
| e1_pair0.05_UR | varying | 5 | 0.265 | 0.026 | 0.10 | no-go 5 | 60 | — | — | 0/5 |
| e1_pair0.05_true | flip | 3 | 0.228 | 0.002 | 0.01 | no map selected 2, no-go 1 | 17 | — | — | 0/3 |
| e1_pair0.05_true | smooth | 3 | 0.230 | 0.000 | 0.00 | no map selected 3 | 0 | — | — | 0/3 |
| e1_pair0.05_true | varying | 3 | 0.269 | -0.011 | -0.04 | no map selected 1, no-go 2 | 33 | — | — | 0/3 |
| e1_pair0.2_UR | flip | 5 | -0.020 | 0.005 | -0.27 | no map selected 1, no-go 4 | 130 | — | — | 0/5 |
| e1_pair0.2_UR | smooth | 5 | 0.021 | 0.014 | 0.68 | no map selected 1, no-go 4 | 100 | — | — | 3/5 |
| e1_pair0.2_UR | varying | 5 | 0.089 | 0.013 | 0.15 | no map selected 1, no-go 4 | 60 | — | — | 0/5 |
| e1_pair0.2_true | flip | 3 | -0.033 | 0.000 | -0.00 | no map selected 3 | 0 | — | — | 0/3 |
| e1_pair0.2_true | smooth | 3 | 0.012 | 0.000 | 0.00 | no map selected 3 | 0 | — | — | 0/3 |
| e1_pair0.2_true | varying | 3 | 0.094 | -0.004 | -0.04 | no-go 3 | 50 | — | — | 0/3 |
| e1_pair1.0_UR | flip | 5 | -0.546 | -0.001 | 0.00 | no map selected 3, no-go 2 | 60 | — | — | 0/5 |
| e1_pair1.0_UR | smooth | 5 | -0.402 | 0.004 | -0.01 | no map selected 2, no-go 3 | 40 | — | — | 0/5 |
| e1_pair1.0_UR | varying | 5 | -0.349 | 0.003 | -0.01 | no-go 5 | 90 | — | — | 0/5 |
| e1_pair1.0_true | flip | 3 | -0.550 | 0.000 | -0.00 | no map selected 3 | 0 | — | — | 0/3 |
| e1_pair1.0_true | smooth | 3 | -0.406 | 0.000 | -0.00 | no map selected 3 | 0 | — | — | 0/3 |
| e1_pair1.0_true | varying | 3 | -0.347 | 0.003 | -0.01 | no map selected 1, no-go 2 | 33 | — | — | 0/3 |
| e2_gain0.6_UR | flip | 5 | 0.648 | 0.062 | 0.10 | inconclusive 1, no-go 4 | 180 | — | — | 0/5 |
| e2_gain0.6_UR | smooth | 5 | 0.645 | 0.067 | 0.10 | no-go 5 | 160 | — | — | 0/5 |
| e2_gain0.6_UR | varying | 5 | 0.610 | 0.091 | 0.15 | inconclusive 1, no-go 4 | 80 | — | — | 0/5 |
| e2_gain0.6_true | flip | 3 | 0.626 | 0.042 | 0.07 | no-go 3 | 50 | — | — | 0/3 |
| e2_gain0.6_true | smooth | 3 | 0.625 | 0.065 | 0.10 | no-go 3 | 50 | — | — | 0/3 |
| e2_gain0.6_true | varying | 3 | 0.617 | 0.043 | 0.07 | no-go 3 | 50 | — | — | 0/3 |
| e2_gain1.2_UR | flip | 5 | 1.270 | 0.129 | 0.10 | go 2, inconclusive 2, no-go 1 | 160 | — | — | 0/5 |
| e2_gain1.2_UR | smooth | 5 | 1.267 | 0.196 | 0.15 | go 4, inconclusive 1 | 250 | — | — | 0/5 |
| e2_gain1.2_UR | varying | 5 | 1.232 | 0.346 | 0.28 | go 5 | 300 | — | — | 0/5 |
| e2_gain1.2_true | flip | 3 | 1.236 | 0.131 | 0.11 | inconclusive 3 | 117 | — | — | 0/3 |
| e2_gain1.2_true | smooth | 3 | 1.238 | 0.280 | 0.23 | go 3 | 150 | — | — | 0/3 |
| e2_gain1.2_true | varying | 3 | 1.249 | 0.303 | 0.24 | go 3 | 283 | — | — | 0/3 |
| e2_gain2.4_UR | flip | 5 | 2.507 | 0.384 | 0.15 | go 5 | 280 | — | — | 0/5 |
| e2_gain2.4_UR | smooth | 5 | 2.493 | 0.742 | 0.30 | go 5 | 380 | — | — | 0/5 |
| e2_gain2.4_UR | varying | 5 | 2.475 | 1.399 | 0.57 | go 5 | 570 | — | — | 3/5 |
| e2_gain2.4_true | flip | 3 | 2.453 | 0.494 | 0.20 | go 3 | 317 | — | — | 0/3 |
| e2_gain2.4_true | smooth | 3 | 2.456 | 0.923 | 0.38 | go 3 | 383 | — | — | 0/3 |
| e2_gain2.4_true | varying | 3 | 2.504 | 1.825 | 0.73 | go 3 | 450 | — | — | 2/3 |

Half-ideal criterion by registered signal strength

- e1_pair0.05_UR, 0/15 reached half the corresponding ideal gain
- e1_pair0.2_UR, 3/15 reached half the corresponding ideal gain
- e1_pair1.0_UR, 0/15 reached half the corresponding ideal gain
- e1, UR, smallest tested strength meeting the 80% condition none
- e1_pair0.05_true, 0/9 reached half the corresponding ideal gain
- e1_pair0.2_true, 0/9 reached half the corresponding ideal gain
- e1_pair1.0_true, 0/9 reached half the corresponding ideal gain
- e1, true, smallest tested strength meeting the 80% condition none
- e2_gain0.6_UR, 0/15 reached half the corresponding ideal gain
- e2_gain1.2_UR, 0/15 reached half the corresponding ideal gain
- e2_gain2.4_UR, 3/15 reached half the corresponding ideal gain
- e2, UR, smallest tested strength meeting the 80% condition none
- e2_gain0.6_true, 0/9 reached half the corresponding ideal gain
- e2_gain1.2_true, 0/9 reached half the corresponding ideal gain
- e2_gain2.4_true, 2/9 reached half the corresponding ideal gain
- e2, true, smallest tested strength meeting the 80% condition none
