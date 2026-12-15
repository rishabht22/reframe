# Residual mixed reward (p2f_residual_v1)

Recorded 2026-12-14, 16:29 PST, from `runs/phase2/p2f_residual_v1/result.json`. Registration commit `b423082`. The run printed `8/8` on an NVIDIA L40S through `scripts/run_gpu3.py` (GPU 0). The config was not edited.

D = 8. Reward r = a0 + sign(a2) a1. The residual rotates (a1, a3) by pi when a2 is negative, so r = z0 + z1. Exact paths, checked before the run: identity 5.65685, residual 8.

## Oracle, five seeds

| Interface | J5 | J40 |
|---|---|---|
| residual | 1.003 | 8.010 |
| identity, full space | 0.721 | 5.672 |
| identity, e0 | 0.722 | 5.664 |

Update-40 seeds for the residual are 8.007, 7.992, 7.998, 8.039, 8.013. Full identity stays on the exact path. The gap at update 40 is 2.338 against full identity and 2.345 against e0.

## Learned maps

Aligned layer, told the pair, no training noise. Source rho 0.976, 0.974, 0.970, 0.977, 0.986. Update-40 returns 7.780, 7.784, 7.809, 7.750, 7.784. Mean 7.781.

The same layer with training noise of standard deviation 1: rho 0.973, 0.975, 0.971, 0.966, 0.964. Update-40 returns 7.822, 7.811, 7.820, 7.788, 7.811. Mean 7.810.

Default four-layer schedule, not told the coordinates. Source rho and update-40 return by seed: 0.630/5.721, 0.980/7.842, 0.814/6.092, 0.744/5.897, 0.698/6.073. The pre-registered rule keeps the highest source energy, seed 6, return 7.842. The other four seeds finish between 5.721 and 6.092, next to the identity. Selection is doing the work. The unselected mean is not a registered claim.

## Checks

All eight passed. O5 gap 0.282. O40 gap 2.345. O40b gap 2.338. A_rho 0.976. A_J 7.781. S_J 7.842. N_rho 0.970. N_J 7.810.

This is not a robot result. The training batches are fresh standard-normal draws of size 4096, not the 128-state probe budget.
