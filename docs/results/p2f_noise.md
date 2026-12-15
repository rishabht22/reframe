# Fixed-pool noise ladder (p2f_noise_v1)

Recorded 2026-12-14, 16:39 PST, from `runs/phase2/p2f_noise_v1/result.json`. Registration commit `3afc405`. The run printed `1/2` on an NVIDIA L40S (GPU 1), while the D=28 run held GPU 0. The config was not edited.

Aligned residual, fixed pool of 128 by 256, 2000 steps. Identity at this reward finishes at 5.672.

## Noise sd 4, seeds 40–44

Source rho 0.963, 0.966, 0.970, 0.972, 0.964. Update-40 returns 7.486, 7.192, 7.363, 7.502, 7.350. Mean 7.378. N4 passed.

## Noise sd 8, seeds 45–49

Source rho 0.813, 0.797, 0.831, 0.749, 0.774. Update-40 returns 6.739, 6.281, 7.066, 6.411, 6.555. Mean 6.610. N8 missed. The prediction was a mean at or below 6.5. The mean is 0.11 above that bar. Two seeds, 6.281 and 6.411, are below it. The gap over the identity has shrunk from about 2.1 at unit noise to about 0.94 here. It has not disappeared.
