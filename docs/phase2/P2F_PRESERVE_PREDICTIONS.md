# Preserve the linear coordinate while training the D=28 schedule

Registered before the run. Config: `configs/phase2/p2f_preserve_v1.json`.

The untold four-layer schedule at D=28, on the unit-noise 128 by 256 pool, finished below the identity on every seed. The identity path is 5.657. The five returns were 5.126, 3.571, 2.941, 4.889, and 3.647. That run is not edited.

This run adds one term. The training advantages have a second column, the coordinate a0, with no added noise. The loss is the mean of the two cross-fitted energies. Held-out selection still uses only the mixed reward. Seeds 65–69. Everything else matches `p2f_d28_v1`.

| ID | Rule |
|---|---|
| P_mean | Mean update-40 return at least 5.5, so the average seed is no longer below the identity. |
| P_sel | The highest mixed-reward source energy finishes at update-40 return at least 6.5. |

P_mean can pass while P_sel fails. That would mean the extra term stops the damage and does not find the rotation. A miss is kept.
