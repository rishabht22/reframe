# Closed-loop tracker (p2seq_track_v1)

Recorded 2026-12-14, 14:24 PST, from `runs/phase2/p2seq_track_v1/result.json`. Registration commit `7dccd6e`. The run printed `10/11`. Config sha256 prefix `991c651bfa1102a0`. The config was not edited.

Horizon 16, leak 0.5, target 1. Each step resamples `z = m + ε`. Feature thrust `sign(a2) a0`. Linear thrust `a0`. Return is the mean of `-(s-1)^2`. Oracle seeds 60–64. Learned maps: seeds 50–54, 2000 steps on the one-step sign reward, steered on that source score only.

## Means

| Plant | Interface | J0 | J5 | J40 | KL from start at update 40 |
|---|---|---|---|---|---|
| feature | step, full space | −2.300 | −1.359 | −1.338 | 0.17 to 0.19 |
| feature | identity, full space | −2.292 | −2.123 | −1.356 | 2.51 to 2.90 |
| feature | identity, ridge axis | −2.292 | −1.997 | −1.890 | 0.64 |
| feature | learned source axis | −2.306 | −1.372 | −1.328 | 0.16 |
| linear | identity, full space | −2.304 | −1.362 | −1.345 | 0.17 to 0.19 |
| linear | step, full space | −2.310 | −2.106 | −1.364 | 2.65 to 2.93 |
| linear | learned source axis | −2.311 | −2.336 | −2.299 | 0, after alternating steps of KL 0.01 |

Every interface spent 0.40 in summed per-update KL. Net displacement is the column above. The learned source directions are ±e1, with held-out sign-reward energies 0.944 to 0.955.

## Checks

| ID | Result | Value | Bar |
|---|---|---|---|
| T0 | pass | 0.0085 | ≤ 0.05 |
| T0b | pass | 0.0058 | ≤ 0.05 |
| F5 | pass | 0.638 | ≥ 0.30 |
| F5b | pass | 0.764 | ≥ 0.30 |
| F40 | pass | 0.552 | ≥ 0.20 |
| L5 | pass | 0.744 | ≥ 0.30 |
| L40 | miss | 0.019 | ≥ 0.20 |
| R0 | pass | 0.949 | ≥ 0.90 |
| S5 | pass | 0.625 | ≥ 0.15 |
| S40 | pass | 0.562 | ≥ 0.10 |
| N5 | pass | 0.974 | ≥ 0.15 |

## Reading

Update 0 matches across maps on both plants. Update 5 matches the geometry on both plants: the step map leads on the feature plant, and full identity leads on the linear plant.

At update 40 the step map still leads the ridge by 0.552 on the feature plant. The ridge chatters between KL 0.49 and 0.64 and finishes at −1.890, next to the fixed-mean anchor −1.915 computed before the run. Full-space identity on that same plant finishes at −1.356, beside the step map. The update-40 gap does not survive an unrestricted linear controller. That comparison was measured and was not given a bar.

L40 is the symmetric miss. On the linear plant the step map trails by 0.744 at update 5 and by 0.019 at update 40. Full-space KL-target steps leave the saddle. The early ranking is real. The update-40 ranking is not, once every coordinate can move.

The learned map, trained without the tracker, matches the step map on the feature plant (−1.328) and does not move the linear plant. Shifts of its source axis alternate between KL 0 and 0.01 and return to the origin every other update. The linear-plant return stays at the start.
