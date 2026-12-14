# Selecting a schedule by source energy

Run `p2d_select_v1`, git `c8bfc51`, GPU 3, wall 219 s, seeds 35–39. Artifact: `/ICONAS/users/rishabh/reframe/runs/phase2/p2d_select_v1/result.json`. Both checks passed.

Five default four-layer schedules were trained on the D=6 sign reward. The kept map is the one with the largest held-out source energy. Its update-40 return is the endpoint.

| Seed | Energy | Update 5 | Update 40 |
|---|---|---|---|
| 35 | 0.3624 | 0.392 | 0.746 |
| 36 | 0.9533 | 0.694 | 4.852 |
| 37 | 0.3551 | 0.395 | 0.774 |
| 38 | 0.9652 | 0.693 | 5.141 |
| 39 | 0.9633 | 0.696 | 4.756 |

The rule selects seed 38. Return 5.141 is above the pre-registered bar of 4.2 and above the linear axis at 4.0005. Seeds 35 and 37 are the same kind of failure as seeds 33 and 34 in the previous run: energy near 0.36 and return below 1. Source energy separates those failures from the three successes. The unselected mean would again sit below the axis. Selection uses only the source reward.
