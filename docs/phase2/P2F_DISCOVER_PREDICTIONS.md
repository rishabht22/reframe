# Source-only reflection discovery

Registered before the run. Config: `configs/phase2/p2f_discover_v1.json`.

The procedure sees source pairs `(z, b)` only. It does not receive the interacting coordinates, and it does not evaluate the reward at a transformed point. A reflection of coordinate `i` when `c < 0` is accepted only when the two halves of the source sample agree, the held-out statistic clears five state-level standard errors, and the held-out plug-in energy rises by at least 0.25. A flipped coordinate cannot also be a condition. If nothing qualifies, the map is the identity.

Seeds 100–104. Unit reward noise, 128 states by 256 draws.

- M8, M16, M28: aligned mixed reward, mean update-40 return at least 7.0. The identity path is 5.657.
- P28: the same bar after a fresh permutation of the coordinates, at D=28.
- L8, L28: linear reward `a0`. The largest absolute gap from that cell's own identity run is at most 0.2, and no seed accepts a reflection.

Rotated layouts are recorded and not scored. A dense rotation is outside this axis-aligned family. Permuted D=8 and D=16 are recorded beside P28. Do not edit the config after the run.
