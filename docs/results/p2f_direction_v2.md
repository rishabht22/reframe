# Longer directional search (p2f_direction_v2b)

Recorded 2026-12-14 from `runs/phase2/p2f_direction_v2b/result.json`. Predictions: `docs/phase2/P2F_DIRECTION_V2_PREDICTIONS.md`. The run printed `1/2` on GPU 0. `p2f_direction_v2` is empty: that process crashed on a reshape before writing a row. The config was not edited. Seeds 120–124 are not the seeds of v1b.

Rotated mixed reward only. The bar remains 7.0.

| D | Mean return | Seeds | Mean validation score |
|---|---|---|---|
| 16 | 7.496 | 7.761, 7.661, 7.362, 7.663, 7.035 | 0.896 |
| 28 | 6.965 | 7.012, 6.706, 7.034, 7.135, 6.938 | 0.806 |

R16 passed. R28 missed by 0.035. Every D=28 seed is above the identity runs from the same adaptation rule, which sit near 5.65. The validation score rose from about 0.61 in v1b to 0.81. It did not reach the population value 1, and the return did not reach 7.

The longer search is not a replacement for the 5/7 result. It shows that more local steps close part of the gap and leave a remainder at D=28.
