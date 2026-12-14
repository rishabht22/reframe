# Aligned pair versus the default schedule, D = 6

Run `p2d_layout_v1`, git `8b5bc73`, GPU 3, wall 265 s, seeds 30–34. Artifact: `/ICONAS/users/rishabh/reframe/runs/phase2/p2d_layout_v1/result.json`. The three pre-registered checks passed. The schedule had no pass/fail bar.

The reward is `sign(x2) x0`. Coordinates 1, 3, 4, and 5 do not enter it. The best linear axis, started at mean 0.001, finishes at return 4.0005 (R0).

The aligned layer is told to rotate (0, 1) conditioned on 2. Every seed beats the axis.

| Seed | Energy | Update 5 | Update 40 |
|---|---|---|---|
| 30 | 0.9494 | 0.697 | 4.893 |
| 31 | 0.9533 | 0.691 | 5.053 |
| 32 | 0.9558 | 0.691 | 4.999 |
| 33 | 0.9527 | 0.683 | 5.227 |
| 34 | 0.9508 | 0.687 | 5.153 |
| Mean | 0.9524 | 0.690 | 5.065 |

The default four-layer schedule is not told those coordinates. Its pairing is redrawn from the training seed.

| Seed | Energy | Update 5 | Update 40 |
|---|---|---|---|
| 30 | 0.9579 | 0.690 | 4.366 |
| 31 | 0.9547 | 0.692 | 5.217 |
| 32 | 0.9593 | 0.696 | 4.918 |
| 33 | 0.3627 | 0.396 | 0.834 |
| 34 | 0.5203 | 0.477 | 1.795 |
| Mean | 0.7510 | 0.590 | 3.426 |

Seeds 30–32 match the aligned fit and finish above 4.0005. Seeds 33 and 34 do not. Seed 33’s leading direction is mostly the fourth coordinate, which the reward ignores. The mean return, 3.426, is below the linear axis because of those two seeds. Extra inert coordinates do not hurt when the layer is aligned. A random pairing is sometimes enough at this batch and sometimes not.
