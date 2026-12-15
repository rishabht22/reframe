# P2-F at D = 28

Registered before the run. Config: `configs/phase2/p2f_d28_v1.json`.

`p2f_budget_v1` missed P1. Unit noise on a fixed 128 by 256 pool left the aligned D=8 residual at mean update-40 return 7.590, above the bar of 6.5. That file is not edited. This run changes the ambient dimension to 28 and keeps the pool, the noise, the reward, and the step count.

The reward still depends only on coordinates 0, 1, and 2. Twenty-four coordinates are inert. The aligned layer is told to rotate (1, 3) conditioned on 2. Those extra coordinates do not enter the rotation or the reward, so the D=8 solution is still representable. Prediction D_aligned: mean update-40 return at least 6.5.

The four-layer schedule is not told the coordinates. In D=8, four of five schedules finished between 5.721 and 6.092 and one reached 7.842. A larger ambient dimension gives the seeded pairing more ways to miss the planted pair. Prediction D_schedule: the seed with the highest source energy finishes at update-40 return at most 6.5.

Seeds 30–34 are aligned. Seeds 35–39 are schedules. A miss is kept.
