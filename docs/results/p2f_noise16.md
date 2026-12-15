# Fixed-pool noise at standard deviation 16 (p2f_noise16_v1)

Recorded 2026-12-14, 16:40 PST, from `runs/phase2/p2f_noise16_v1/result.json`. Registration commit `bba544b`. The run printed `1/1` on GPU 1. The config was not edited.

Seeds 50–54. Source rho 0.501, 0.612, 0.577, 0.516, 0.635. Update-40 returns 5.648, 6.058, 5.952, 5.803, 6.171. Mean 5.927. N16 passed: the mean is at most 6.5. The identity path is 5.657. Seed 50 matches it. The largest seed, 6.171, is 0.5 above the identity and 1.8 below the unit-noise residual.

The ladder on this pool is 7.748, 7.590, 7.378, 6.610, 5.927 at noise standard deviations 0, 1, 4, 8, and 16. The break is between 8 and 16. Standard deviation 8 remains the missed prediction: its mean 6.610 is above 6.5, and that bar was not moved.
