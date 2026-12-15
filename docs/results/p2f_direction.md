# Directional sign scan (p2f_direction_v1b)

Recorded 2026-12-14 from `runs/phase2/p2f_direction_v1b/result.json`. The predictions are `docs/phase2/P2F_DIRECTION_PREDICTIONS.md`, commit `60c9b49`. The run printed `5/7` on GPU 0. An earlier directory, `p2f_direction_v1`, contains no result: that process crashed on a device mismatch before writing a row. The config was not edited.

Unit noise, 128 states by 256 draws, seeds 110–114. The identity column is the same adaptation seed with no reflection. The population two-direction return is 8. The bar was 7.0.

| Layout | Reward | D | Mean return | Identity mean | Accepted |
|---|---|---|---|---|---|
| aligned | mixed | 8 | 7.992 | 5.672 | 5/5 |
| aligned | mixed | 16 | 7.961 | 5.648 | 5/5 |
| aligned | mixed | 28 | 7.965 | 5.649 | 5/5 |
| permuted | mixed | 8 | 7.997 | 5.717 | 5/5 |
| permuted | mixed | 16 | 7.958 | 5.661 | 5/5 |
| permuted | mixed | 28 | 7.958 | 5.646 | 5/5 |
| rotated | mixed | 8 | 7.649 | 5.730 | 5/5 |
| rotated | mixed | 16 | 6.862 | 5.718 | 5/5 |
| rotated | mixed | 28 | 6.788 | 5.649 | 5/5 |
| aligned | linear | 8 | 5.647 | 5.647 | 0/5 |
| aligned | linear | 16 | 5.640 | 5.640 | 0/5 |
| aligned | linear | 28 | 5.632 | 5.632 | 0/5 |

R8, A28, P28, L28, and L28f passed. R16 and R28 missed. Every rotated seed still finished above its own identity run. The lowest rotated return is 6.507, at D=28.

Held-out direction scores, whose population value is 1, average 0.899 at D=8, 0.751 at D=16, and 0.607 at D=28 on the rotated reward. The search accepts a useful direction and does not finish climbing to the population direction as the dimension grows. The linear reward accepts nothing.

This does not replace `p2f_discover_v1`. That scan found no rotated direction at all. This one finds a partial direction. It is one reward family at unit noise, not a robot result.
