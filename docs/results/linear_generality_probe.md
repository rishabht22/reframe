# Can e8000 and Square linear probes

The protocol is registered in D-038 and `docs/results/linear_generality.md`. Both probes generate native-noise branches in fit,
validation, test order. The fit split determines the bases. The validation split chooses the comparator. The sealed test is
read once after the freeze, and the calculation is audited using the saved arrays.

## Can e8000 selection

Select used 128 fit and 64 validation states and random bases for seeds 20–22. The log lists only fit and validation
loads. The NumPy audit independently reproduced the validation energies and intervals and verified each basis's shape,
orthonormality and digest. PSS-style had validation energy 0.04822 and reward-linear 0.04636, so the frozen comparator
is PSS-style. The freeze was written at 00:13:53 PST on Dec 13 at commit `0693b88`.

## Can e8000 sealed test read

The probe finished with 128 fit, 64 validation, and 128 test states. The test split was opened once at 23:29 PST on Dec 13, after `verify_freeze` matched commit `0693b88` and the basis hashes. `test_opened.json` records that open. The result is `runs/generality/can_e8000/result.json`, and the arrays of that single read are `result.test_arrays.npz` (128 states, 256 draws, advantage dimension 4).

An independent recomputation with `all_energies` at the same bootstrap count matched the saved result to a maximum absolute difference of `2.8e-8` over 108 primary and pooled entries. All five bases are 28 × 8 and orthonormal to `1e-15`. Primary energy is the per-state normalisation. Pooled energy is reported beside it. Intervals are episode-clustered 95% bootstrap intervals.

| Basis | Validation objectives | Source objective | Success (RL reward) |
|---|---|---|---|
| PSS-style | 0.0380 [0.0267, 0.0498] | 0.0426 [0.0305, 0.0556] | 0.0291 [0.0183, 0.0419] |
| reward-linear | 0.0320 [0.0218, 0.0432] | 0.0357 [0.0246, 0.0486] | 0.0250 [0.0148, 0.0374] |
| random seed 20 | 0.0141 [0.0087, 0.0197] | 0.0152 [0.0094, 0.0215] | 0.0101 [0.0053, 0.0157] |
| random seed 21 | 0.0165 [0.0104, 0.0230] | 0.0172 [0.0112, 0.0239] | 0.0123 [0.0069, 0.0184] |
| random seed 22 | 0.0117 [0.0071, 0.0170] | 0.0122 [0.0074, 0.0174] | 0.0086 [0.0048, 0.0129] |
| all 28 directions | 0.0437 [0.0317, 0.0568] | 0.0482 [0.0354, 0.0625] | 0.0331 [0.0219, 0.0463] |

PSS-style holds 0.87, 0.88, and 0.88 of the all-28 primary energy on the three columns. Reward-linear holds 0.73, 0.74, and 0.76. The validation ranking (PSS-style above reward-linear) has the same sign on the test states. The three random frames sit lower; on the success reward their intervals do not cover the PSS-style point estimate. The PSS-style, reward-linear, and all-28 intervals overlap one another. This is the energy half of the Can e8000 prediction. The AUC half is the matched-KL runs, which are separate and were not used to choose these bases.

Pooled success energies are larger (PSS-style 0.0879, reward-linear 0.0808, all 28 directions 0.0963). The primary column remains the one the protocol uses. The sum of the 28 single-direction primary success energies agrees with the all-28 value to about `5e-5`.

## Square reward calibration

Square v2 (`ext_square_td100_e3000_v2`) retains the committed seed 20261217 and `interleave: false`. The v1 configuration
had no run artifacts. Start v2 with `scripts/run_probe.py run --stage base`. Use only the episode IDs in its fit split for
`scripts/probe_calibrate_rewards.py --run ext_square_td100_e3000_v2 --task square`. Set the align weight to the mean
discounted success bonus divided by the mean discounted alignment penalty. Set the deadline to the rounded median success
time of successful fit episodes. Save the fit IDs, both components of the ratio, and the deadline in this report before branching.

Registry SHA-256 before calibration is `7c2b6b3217f8b8b81941372f264fc899948816d8ad540d82eb9881413f47c835`.
The registry at frozen commit `67c1f99` has the same digest. At that commit, `freeze_audit.py` reproduced the Can e5000 point
estimates from `runs/gonogo_real/result.test_arrays.npz`. It reported gain −0.0969, pooled gain −0.1286 and inverse error
`8.0e-15`. Its independent bootstrap uses a different sampling seed and count. The original test state files were untouched.

## Square calibration result (fit episodes only)

Base stage of `ext_square_td100_e3000_v2` finished at 00:50 PST on 2026-12-14: 560 base episodes, selection 128/64/128, no branched states. `scripts/probe_calibrate_rewards.py --run ext_square_td100_e3000_v2 --task square` read the 160 fit-split episodes and no other split.

- Successes: 76/160 (rate 0.475). Median success time of those successes: 215 steps, so `square_val_deadline` is 215.
- Mean discounted success bonus: `0.05514666259140959`.
- Mean discounted align channel: `0.9169035458160044`.
- Align weight: `0.0601444534084896`, equal to that ratio. Clearance channel mean is 0, so no clearance weight is set.
- Registry SHA-256 after removing both placeholder flags: `cd93caa05df55873f96ec58ca647daa335e863982422a6bf568069f095a2bcbf`.
- The probe config hash is unchanged (`d4322127fda002980bca9e130fe4fb399b0085e54236c97791980976b66391c0`), so branching resumes the existing directory.
- After this edit, a clean worktree of `67c1f99` still has registry digest `7c2b6b3217f8b8b81941372f264fc899948816d8ad540d82eb9881413f47c835`. `freeze_audit.py` there reproduced inverse error `8.0e-15`, gain `-0.0969`, and pooled gain `-0.1286` from `runs/gonogo_real/result.test_arrays.npz`. The saved test states were not opened.

Fit episode IDs: 2, 9, 10, 11, 13, 16, 18, 21, 25, 29, 32, 33, 38, 39, 42, 45, 53, 54, 60, 64, 71, 75, 76, 77, 83, 90, 93, 101, 106, 107, 111, 113, 114, 117, 121, 122, 123, 129, 136, 138, 140, 144, 146, 153, 155, 156, 163, 168, 174, 179, 181, 185, 187, 188, 189, 190, 197, 198, 199, 201, 203, 210, 211, 212, 217, 218, 219, 224, 229, 230, 234, 246, 259, 260, 262, 272, 277, 288, 291, 293, 296, 297, 298, 309, 314, 316, 317, 326, 327, 331, 332, 339, 341, 342, 346, 351, 353, 363, 366, 367, 371, 373, 378, 379, 382, 384, 388, 392, 395, 400, 404, 406, 407, 408, 410, 412, 414, 416, 421, 423, 427, 435, 438, 439, 442, 447, 449, 450, 451, 453, 456, 467, 471, 472, 476, 477, 478, 480, 484, 486, 489, 492, 494, 495, 499, 503, 504, 507, 508, 510, 521, 522, 523, 525, 526, 527, 539, 545, 557, 559.

## Square selection and sealed test read

Branching of `ext_square_td100_e3000_v2` finished at 11:19 PST on 2026-12-14 with 128 fit, 64 validation, and 128 test states. Selection used fit and validation only. The log lists those two loads and no test load. `docs/design/checks/linear_probe_audit.py` reproduced the validation energies and checked shapes, orthonormality, digests, and the random frames for seeds 30–32. Reward-linear validation energy was 0.02170 and PSS-style 0.02029, so the comparator is reward-linear. The freeze was written at 11:48 PST at commit `1b5b947`. The test split was opened once at that same minute. `test_opened.json` records the open. The saved arrays are `runs/generality/square_e3000/result.test_arrays.npz`. The audit of those arrays passed.

| Basis | Validation objectives | Source objective | Success (RL reward) |
|---|---|---|---|
| reward-linear | 0.0368 [0.0277, 0.0470] | 0.0326 [0.0243, 0.0427] | 0.0201 [0.0139, 0.0279] |
| PSS-style | 0.0365 [0.0280, 0.0460] | 0.0325 [0.0247, 0.0417] | 0.0197 [0.0143, 0.0264] |
| random seed 30 | 0.0109 [0.0061, 0.0171] | 0.0096 [0.0053, 0.0150] | 0.0060 [0.0024, 0.0111] |
| random seed 31 | 0.0107 [0.0058, 0.0174] | 0.0092 [0.0048, 0.0150] | 0.0065 [0.0031, 0.0111] |
| random seed 32 | 0.0133 [0.0088, 0.0182] | 0.0121 [0.0078, 0.0170] | 0.0067 [0.0037, 0.0103] |
| all 28 directions | 0.0462 [0.0337, 0.0610] | 0.0400 [0.0285, 0.0537] | 0.0248 [0.0166, 0.0358] |

On the success reward, reward-linear holds 0.81 of the all-28 energy and PSS-style holds 0.79. The validation ranking has the same sign on the test states. The two informed intervals overlap. The random frames are lower. Do not read the test states again. Reanalysis uses the saved arrays. The matched-KL half of this probe is in `docs/results/linear_generality.md` (D-043): the curves stay at the start rate, and the random-slower prediction is missed.
