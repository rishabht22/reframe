# P2-F noise standard deviation 16

Registered before the run. Config: `configs/phase2/p2f_noise16_v1.json`.

The fixed-pool ladder so far, mean update-40 return of the aligned residual:

| Noise sd | Mean return |
|---|---|
| 0 | 7.748 |
| 1 | 7.590 |
| 4 | 7.378 |
| 8 | 6.610 |

Standard deviation 8 missed the prediction that the mean would be at most 6.5. It is not revised. This run doubles the noise once more, on the same pool, layer, and step count. Seeds 50–54.

N16: mean update-40 return at most 6.5. The identity path is 5.657. A miss is kept.
