# Displacement of the retrained D=16 schedule (p2f_sched16_audit_v1)

Recorded 2026-12-14 from `runs/phase2/p2f_sched16_audit_v1/result.json`. Registration commit `981b255`. The process printed `1/1` on GPU 1. The config was not edited.

The retraining uses the same seeds, pool, and objective as `p2f_sched16_v1`. Every seed repeats that run's source energy and the whole 40-step return path. The largest absolute difference, across all five seeds and all 41 returns, is 0. R70 passed: seed 70 finishes at 5.6567, inside 0.05 of the original terminal return. The weights are saved as `schedule_seed70.pt` through `schedule_seed74.pt`.

Displacement is `||T(z) - z||` on 65,536 standard normal draws. The identity would have displacement 0 and a last-layer weight of 0.

| Seed | Source rho | J40 | Mean displacement | Max angle | Max abs last-layer weight |
|---|---|---|---|---|---|
| 70 | 0.8625 | 5.6567 | 5.351 | 3.1416 | 0.435 |
| 71 | 0.5364 | 4.7119 | 4.724 | 3.1416 | 0.454 |
| 72 | 0.5247 | 3.9536 | 5.011 | 3.1416 | 0.431 |
| 73 | 0.7043 | 4.0287 | 4.879 | 3.1402 | 0.505 |
| 74 | 0.5944 | 3.4669 | 5.229 | 3.1376 | 0.468 |

Seed 70 is the selected seed. Its terminal return matches the identity and its map does not. The mean displacement is 5.35 in 16 dimensions, and the largest angle reaches π. The inverse round-trip error is at most 3e-13, so the map is still the invertible pair-rotation it was trained as. The original result file was not edited.
