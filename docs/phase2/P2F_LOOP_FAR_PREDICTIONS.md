# Closed-loop mixed thrust, target 20

Registered before the run. Config: `configs/phase2/p2f_loop_far_v1.json`.

`p2f_loop_v1` used target 1. The residual did not lead at update 5. The gap was −0.001, and maps with source energy 0.985 were 0.031 behind the identity. Both had reached about −2.64. That file is not edited.

The target is now 20. Leak 0.5, so the equilibrium state is twice the mean thrust. Forty aligned KL steps of length sqrt(0.02) put the identity thrust near 5.66 and the equilibrium near 11. The residual thrust grows by about 0.2 per step, so the same budget reaches a thrust near 8 and an equilibrium near 16. Neither has arrived at 20. The residual is closer.

Seeds 90–94 are the oracle maps. Seeds 95–99 train the aligned pair on the unit-noise 128 by 256 pool, then adapt on this closed-loop cost.

| ID | Rule |
|---|---|
| F0 | Update-0 returns differ by at most 0.05. |
| F5 | Residual leads the identity by at least 1 at update 5. |
| F40 | Residual leads the identity by at least 1 at update 40. |
| L5, L40 | The learned maps do the same. |

The script scores F0, F5, F40, L5, and L40. A miss is kept.
