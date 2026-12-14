# Sibling transfer

Run `p2b_sibling_v1`, git `3a4fe6c`, GPU 3, wall 101 s, seeds 10–14. Artifact: `/ICONAS/users/rishabh/reframe/runs/phase2/p2b_sibling_v1/result.json`. All three checks passed.

The map is trained for 2000 steps on `sign(a2) a0` only. The sibling `sign(a2) a1` is not in the training loss. The step map sends the source reward to `z0` and the sibling to `z1`.

| Seed | Source energy | Source return at 40 | Sibling energy | Sibling return at 40 |
|---|---|---|---|---|
| 10 | 0.9470 | 5.040 | 0.9530 | 5.035 |
| 11 | 0.9496 | 5.219 | 0.9485 | 5.217 |
| 12 | 0.9534 | 5.207 | 0.9477 | 5.198 |
| 13 | 0.9541 | 5.147 | 0.9519 | 5.152 |
| 14 | 0.9483 | 5.238 | 0.9489 | 5.240 |
| Mean | 0.9505 | 5.170 | 0.9500 | 5.169 |

The sibling matches the source seed by seed. Both means are above the best linear axis at 3.9997. The linear reward, which the step map does not help, stays the negative control from `p2b_transfer_v1`: mean return 0.368 against 5.657 for the identity. Transfer here is transfer of a shared sign flip, not transfer to an arbitrary reward.
