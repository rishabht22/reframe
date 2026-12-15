# Untold schedule at D = 16 (p2f_sched16_v1)

Recorded 2026-12-14, 16:53 PST, from `runs/phase2/p2f_sched16_v1/result.json`. Registration commit `c180017`. The run printed `1/1` on GPU 1. The config was not edited.

Fixed pool, 128 by 256, unit noise. The identity path is 5.657.

| Seed | Source rho | J40 |
|---|---|---|
| 70 | 0.863 | 5.657 |
| 71 | 0.536 | 4.712 |
| 72 | 0.525 | 3.954 |
| 73 | 0.704 | 4.029 |
| 74 | 0.594 | 3.467 |

S16 passed. Selection keeps seed 70, return 5.657, which is the identity path, and the rule only required that this return be at most 6.5. The highest source energy is the seed that does not lose. It does not find the rotation. The other four seeds finish below the identity. Between D=8, where selection kept a return of 6.896, and D=16, the untold schedule stops clearing 6.5.

Correction, 2026-12-14, from the saved return path in `result.json`. The terminal return matches the identity. The path does not. Seed 70's update-5 return is 0.898 against 0.707 for the identity, and its source energy is 0.862 against a population value of 1/2. The weights were not saved in this result.

Addendum, 2026-12-14, from `p2f_sched16_audit_v1`. A retraining with the same seeds repeats every return and every source energy in this file. Seed 70's mean displacement from the identity is 5.35, and its largest angle reaches π. The map is not the identity. This result file was not edited.
