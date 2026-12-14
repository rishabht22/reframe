# Sibling-reward transfer, fixed before the run

Study `p2b_sibling_v1`. Checks are in `configs/phase2/p2b_sibling_v1.json`.

The source reward is `sign(a2) a0`. The held-out reward is `sign(a2) a1`. The step map sends the first to `z0` and the second to `z1`, so one pair rotation linearizes both. Identity has gradient 0 on both at the origin. The best one-dimensional linear axis finishes at 3.9997 on the source reward. The same second-order calculation on the sibling, along `(e1+e2)/sqrt(2)`, also finishes just under 4.

The map is trained for 2000 steps on the source only, seeds 10–14, then frozen. B1 repeats the source result (update-40 mean above 4.2). B2 and B3 ask whether the sibling's held-out energy exceeds 0.7 and its update-40 return exceeds 4.2. That is positive transfer of the geometry, as distinct from the linear reward, where the same kind of map removed the gradient.

A miss means a fit that solves the source coordinate does not carry the shared sign flip to the other coordinate. The linear-reward result is not rerun.
