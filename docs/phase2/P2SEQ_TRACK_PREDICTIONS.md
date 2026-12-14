# P2-SEQ tracker predictions

Registered before any KL-target loop on this task. Config: `configs/phase2/p2seq_track_v1.json`.

## Task

Horizon 16, leak 0.5, target 1. State starts at 0. Each decision draws a fresh `z = m + ε` and sets `a = T(z)`. The thrust updates `s ← 0.5 s + v`, and the return is the mean of `-(s - 1)^2`.

- Feature plant: `v = sign(a2) a0`. The step map makes this `z0`.
- Linear plant: `v = a0`. Identity already controls this coordinate.

This is closed loop: the leak carries the state into the next thrust, and every step resamples noise. It is not one open-loop draw. The feature plant's thrust is still the one-step sign reward. That is the point of the control. The linear plant uses the same feedback and the same cost on a coordinate the step map does not linearize.

The learned map is trained for 2000 steps on the one-step sign reward only, seeds 50–54, the same recipe as `p2b_learn_v2`. Its steering axis is that source score. The tracker return is not used to train it or to pick the axis. Oracle seeds are 60–64. KL target is 0.01. Batch 4096, evaluation batch 8192.

## Anchors computed at fixed means, before any KL loop

`step_feature_gradient0()` is 3.750. A Monte Carlo gradient at the origin, 65536 episodes, matches it within 0.2 on the aligned plant and is within 0.15 of zero on the reversed plant (`tests/examples/test_tracking.py`).

At `m = 0`, both maps and both plants return about −2.306 on 200,000 episodes.

On the feature plant, the step map at `m0 = 0.5` returns −1.325. The identity at the ridge point whose mean thrust is 0.5 (`m0 = m2 = 0.837`, KL from the start 0.701) returns −1.915. The extra variance of `sign(z2) z0` remains after the means match. One KL step along `e0` already separates the aligned map from the other by more than 0.2. Five aligned ridge steps, with no oscillation, return −2.000.

The KL-target step has fixed length whenever the gradient is nonzero, so both controllers are expected to chatter around their best means. The fixed-mean gap of about 0.59 is the reason the update-40 bar is 0.20 rather than that gap.

## Pass/fail

| ID | Rule |
|---|---|
| T0, T0b | At update 0 the step map and the identity differ by at most 0.05 on each plant. |
| F5, F5b | Feature plant, update 5: step map beats the ridge and full identity by at least 0.30. |
| F40 | Feature plant, update 40: step map beats the ridge by at least 0.20. |
| L5, L40 | Linear plant: full identity beats the step map by 0.30 at update 5 and 0.20 at update 40. |
| R0 | Source energy of the learned maps, mean at least 0.9. |
| S5, S40 | Feature plant: learned map beats the ridge by 0.15 at update 5 and 0.10 at update 40. |
| N5 | Linear plant, update 5: full identity beats the learned map by at least 0.15. |

A miss is kept. The config is not edited. No robot data are read.
