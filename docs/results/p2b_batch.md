# Batch size at noise standard deviation 4

Run `p2b_batch_v1`, git `fc2d843`, GPU 3, wall 260 s, seeds 20–24. Artifact: `/ICONAS/users/rishabh/reframe/runs/phase2/p2b_batch_v1/result.json`. The one pre-registered check passed: batch 4096 finishes at mean return 4.844, above 4.2. The other batch sizes were a measurement, with no required order.

The reward is the sign reward plus noise of standard deviation 4. Training is 2000 steps. The best linear axis finishes at 3.9997, and at update 5 its return is 0.191.

| Batch | Energy | Update 5 | Update 40 | Update-40 seeds |
|---|---|---|---|---|
| 64 | 0.5739 | 0.532 | 2.629 | 3.000, 3.602, 1.720, 2.341, 2.479 |
| 256 | 0.8374 | 0.647 | 3.909 | 4.502, 3.733, 3.673, 3.646, 3.991 |
| 1024 | 0.9021 | 0.670 | 4.467 | 4.655, 4.185, 4.430, 4.226, 4.840 |
| 4096 | 0.9310 | 0.681 | 4.844 | 4.955, 4.700, 4.823, 4.703, 5.038 |

Update 5 is above the linear axis at every batch, including 64. Update 40 crosses that axis between 256 and 1024. No seed at batch 64 reaches 3.9997. One seed at batch 256 does. This is the same early-versus-late split as the 400-step fit: a weak nonlinear map helps immediately and loses a long horizon to the second-order linear axis.
