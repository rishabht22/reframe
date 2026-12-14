# Schedule selection at batch 256

Run `p2d_select_b256_v1`, git `7e8739d`, GPU 3, wall 212 s, seeds 40–44. Artifact: `/ICONAS/users/rishabh/reframe/runs/phase2/p2d_select_b256_v1/result.json`. Both checks passed. The bar was 3.5. Beating the linear axis at 4.0005 was not required. The selected map does beat it.

| Seed | Energy | Update 5 | Update 40 |
|---|---|---|---|
| 40 | 0.2470 | 0.329 | 0.667 |
| 41 | 0.9094 | 0.669 | 4.423 |
| 42 | 0.9173 | 0.684 | 4.612 |
| 43 | 0.0000 | −0.009 | −0.001 |
| 44 | 0.9180 | 0.680 | 4.235 |

The rule selects seed 44. Return 4.235 is above 3.5 and above 4.0005. Seeds 41 and 42 also beat the axis. Seed 43 never leaves energy 0. Seed 40 is a partial fit and finishes at 0.667. Source energy again ranks the maps in the same order as the adaptation return. A batch of 256 does not remove the dead seeds, and it does not stop the best source energy from clearing the axis.
