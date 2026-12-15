# Closed-loop mixed thrust, target 1 (p2f_loop_v1)

Recorded 2026-12-14, 16:57 PST, from `runs/phase2/p2f_loop_v1/result.json`. The process recorded git `8752f02`. The run printed `1/3` on GPU 1. The config was not edited.

Horizon 16, leak 0.5, target 1. Thrust is a0 + sign(a2) a1. A design estimate before the run put the residual gradient norm near 5.28 and the identity near 3.70, and one KL step separated the returns by about 0.14.

| Interface | J0 | J5 | J40 |
|---|---|---|---|
| identity | −3.620 | −2.635 | −2.643 |
| residual | −3.615 | −2.636 | −2.669 |
| learned | −3.616 | −2.666 | −2.667 |

C0 passed. The update-0 gap is 0.0045. C5 missed: residual minus identity at update 5 is −0.001. L5 missed: the learned maps, source rho 0.985, 0.983, 0.984, 0.985, and 0.985, are 0.031 behind the identity at update 5. From update 5 through update 40 every interface sits near −2.64 to −2.67. The one-step advantage is gone once either controller has had five updates. The target is close enough that the identity's single slope reaches the same cost.
