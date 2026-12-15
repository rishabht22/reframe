# Directional sign scan

Registered before the run. Config: `configs/phase2/p2f_direction_v1.json`.

The axis-aligned scan in `p2f_discover_v1` recovered the mixed reward after a permutation and left a dense rotation on the identity. This run searches unit directions. It does not receive the rotation. A reflection along a learned axis `u`, conditioned on the sign of `v · z`, is accepted only when it raises held-out source energy by at least 0.25. The population identity is in `docs/theory/directional_sign.md`: for `r = q0·z + sign(q2·z)(q1·z)`, the direction `v = q2` has score `q1`.

Seeds 110–114. Unit noise, 128 states by 256 draws.

- R8, R16, R28: rotated mixed reward, mean update-40 return at least 7.0.
- A28 and P28: the same bar when the frame is already aligned or only permuted, at D=28.
- L28, L28f: linear reward `a0` at D=28. No direction is accepted, and the largest gap from that cell's identity run is at most 0.2.

Do not edit the config after the run.
