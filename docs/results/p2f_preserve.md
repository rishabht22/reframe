# Linear column on the D=28 schedule (p2f_preserve_v1)

Recorded 2026-12-14, 16:53 PST, from `runs/phase2/p2f_preserve_v1/result.json`. Registered at commit `bd7b137`. The process wrote its git hash as `c180017` because later commits landed before it exited. The config was not edited. The run printed `0/2` on GPU 0.

The training loss averages the mixed reward with a second column, the coordinate a0. Selection still uses only the mixed-reward energy. The identity path is 5.657. Without the extra column, the five schedules finished at 5.126, 3.571, 2.941, 4.889, and 3.647.

| Seed | Source rho | J40 |
|---|---|---|
| 65 | 0.414 | 3.862 |
| 66 | 0.390 | 3.989 |
| 67 | 0.652 | 4.431 |
| 68 | 0.732 | 4.044 |
| 69 | 0.577 | 4.905 |

Mean 4.246. P_mean missed the bar of 5.5. Selection keeps seed 68, return 4.044. P_sel missed the bar of 6.5. The extra column does not stop the damage, and the highest mixed-reward energy is not the best return. Seed 69, which is not selected, finishes closest to the identity.
