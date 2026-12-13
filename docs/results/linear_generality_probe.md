# Can e8000 and Square linear probes

The protocol is registered in D-038 and `docs/results/linear_generality.md`. Both probes generate native-noise branches in fit,
validation, test order. The fit split determines the bases. The validation split chooses the comparator. The sealed test is
read once after the freeze, and the calculation is audited using the saved arrays.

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
