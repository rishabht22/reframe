# Sign, product, and noise (p2f_family_v1)

Recorded 2026-12-14 from `runs/phase2/p2f_family_v1/result.json`. Predictions: `docs/phase2/P2F_FAMILY_PREDICTIONS.md`. The run printed `3/3` on GPU 0. Seeds 130–134. The config was not edited.

| Cell | Accepted | Mean J5 | Identity J5 | Mean J40 | Identity J40 |
|---|---|---|---|---|---|
| Sign, aligned, D=8 | 5/5 | 0.711 | 0.097 | 5.651 | 4.669 |
| Sign, rotated, D=8 | 5/5 | 0.641 | 0.100 | 5.316 | 4.667 |
| Product, aligned, D=8 | 5/5 | 0.564 | 0.137 | 10.999 | 15.026 |
| Mixed, rotated, noise sd 4, D=8 | 5/5 | 0.959 | 0.707 | 7.365 | 5.681 |
| Mixed, rotated, noise sd 4, D=16 | 5/5 | 0.872 | 0.711 | 6.976 | 5.685 |

S8, S8r, and N4 passed. The aligned sign returns sit on the exact step-map value 5.657. One rotated sign seed, 130, finishes at 4.585, below its identity run at 4.673. The product map leads at update 5 and trails at update 40, which is the horizon reversal already seen for that reward. The D=16 noise cell was not scored. It finishes above its identity mean.
