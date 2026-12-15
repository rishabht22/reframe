# D=8 schedule on the fixed unit-noise pool (p2f_sched8_v1)

Recorded 2026-12-14, 16:46 PST, from `runs/phase2/p2f_sched8_v1/result.json`. Registration commit `bd7b137`. The run printed `1/1` on GPU 1. The config was not edited.

The four-layer schedule is not told the coordinates. The pool is 128 by 256 with unit noise. Selection keeps the highest mixed-reward source energy.

| Seed | Source rho | J40 |
|---|---|---|
| 55 | 0.883 | 5.729 |
| 56 | 0.657 | 3.632 |
| 57 | 0.786 | 4.715 |
| 58 | 0.881 | 4.345 |
| 59 | 0.947 | 6.896 |

S8 passed. Seed 59 is the selection, return 6.896, above 6.5. The other four seeds finish at or below the identity path of 5.657. Seed 55 has the second-highest energy, 0.883, and a return of 5.729, so energy ranks the winner and does not rank the rest. The aligned layer on this same pool finishes at 7.590. Selection recovers part of that gap in one seed out of five.
