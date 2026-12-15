# Closed-loop mixed thrust

Registered before the adaptation curves. Config: `configs/phase2/p2f_loop_v1.json`.

The state is the same leaky integrator as the earlier tracker, horizon 16, leak 0.5, target 1. The thrust is the mixed reward a0 + sign(a2) a1. At a zero mean the action law does not depend on the map, so the thrust law matches. A design estimate before this run, 65,536 episodes, gave a residual gradient norm of about 5.28 and an identity gradient norm of about 3.70, with the mass on e0 for the identity and on e0 and e1 for the residual. One KL step along those directions separated the returns by about 0.14.

Oracle seeds 80–84. Learned seeds 85–89 train the aligned pair on a fixed 128 by 256 pool with unit noise, the setting that finished at bandit return 7.590, then adapt on the closed-loop cost. The training reward is not the closed-loop return.

| ID | Rule |
|---|---|
| C0 | Absolute difference of update-0 returns at most 0.05. |
| C5 | Residual mean return leads the identity by at least 0.05 at update 5. |
| L5 | Learned mean return leads the identity by at least 0.03 at update 5. |

Update 40 is recorded and is not a bar. A miss is kept.
