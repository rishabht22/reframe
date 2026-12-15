# Finite-pool residual fit (p2f_budget_v1)

Recorded 2026-12-14, 16:33 PST, from `runs/phase2/p2f_budget_v1/result.json`. Registration commit `51f1c52`. The run printed `1/2` on an NVIDIA L40S (GPU 0). The config was not edited.

The training pool is fixed: 128 states, 256 draws, 2000 steps. Held-out energy uses fresh draws. Adaptation is the noiseless mixed reward.

## Noiseless pool, seeds 15–19

Source rho 0.993, 0.980, 0.978, 0.987, 0.994. Update-40 returns 7.616, 7.760, 7.657, 7.876, 7.833. Mean 7.748. P0 passed (bar 6.5).

## Unit-noise pool, seeds 25–29

Source rho 0.984, 0.993, 0.980, 0.979, 0.986. Update-40 returns 7.501, 7.848, 7.564, 7.243, 7.795. Mean 7.590. P1 missed. The prediction was that this pool would fall to 6.5 or below. Every seed stays above 7.2, next to the fresh-batch result 7.810 and well above the identity at 5.672.

The collapse found by the old gate does not reproduce for this reward, this aligned pair, and this pool. The parent fresh-batch result is unchanged. The next registered question is the dimension, not a retune of this bar.
