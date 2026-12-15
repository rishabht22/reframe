# P2-F noise ladder on the fixed pool

Registered before the run. Config: `configs/phase2/p2f_noise_v1.json`. It runs beside `p2f_d28_v1` on a second empty GPU.

`p2f_budget_v1` left unit noise at mean update-40 return 7.590. The reward has variance 2, so that noise is smaller than the reward. This run keeps the aligned layer, the 128 by 256 pool, and the 2000 steps. It changes only the frozen noise standard deviation.

| ID | Noise sd | Seeds | Rule |
|---|---|---|---|
| N4 | 4 | 40–44 | Mean update-40 return at least 6.5. |
| N8 | 8 | 45–49 | Mean update-40 return at most 6.5. |

Standard deviation 4 is about three times the reward scale and is predicted to leave the rotation recoverable, by extrapolation from the unit-noise pool and from the sign-reward batch of 4096. Standard deviation 8 is about six times the reward scale. Frozen into 32,768 draws and reused, it is predicted to pull the return down to the identity. A miss is kept. The D=28 run is a separate question and is not retuned from these numbers.
