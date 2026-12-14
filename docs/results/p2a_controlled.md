# P2-A: same action law, different mean-shift adaptation

Run `p2a_controlled_v1`, commit `8ac662c`, config `configs/phase2/p2a_controlled_v1.json`. Artifact: `/ICONAS/users/rishabh/reframe/runs/phase2/p2a_controlled_v1/result.json`. Figure: `learning_curves.pdf` in that directory. Predictions were committed before the run. 14 of 15 checks passed. C14 failed and is not revised.

No robot data. Square branching was left running.

## Setup

D = 3, z = m + eps, a = T(z). At m = 0 every map below has the standard normal action law. On 200,000 draws the largest absolute mean was 0.0038 and the largest covariance error was 0.0076 (`moments_at_mu0` in the artifact).

The controller is natural-gradient mean-shift. A nonzero gradient spends latent KL 0.01 per update. A zero population gradient spends nothing. Stochastic gradients are cross-fitted score estimates, batch 16,384, seeds 0–4. Identity and step returns are closed form, so the curves are not evaluation noise.

The step map rotates the first two coordinates by π when the third is negative. It is an oracle for the sign reward, not a learned map.

## Exact natural gradient

From m = 0 the sign reward `sign(a2) a0` and the product reward `a2 a0` have gradient 0 for the identity, in the full space, on the first coordinate axis, and in the (e0, e2) plane. Those curves stay at return 0. The step map does not.

| Reward | Interface | Return after 40 updates | KL from the start |
|---|---|---|---|
| sign | step, full or e0 | 5.656854249 | 16 |
| sign | identity, full, axis, or saddle | 0 | 0 |
| product | step, full or e0 | 4.513516668 | 16 |
| product | identity, full | 0 | 0 |
| linear `a0` | identity, full | 5.656854249 | 16 |
| linear `a0` | step, full | 0 | 0 |

40 aligned steps of KL 0.01 move the mean by `40 * sqrt(0.02) = 5.65685`. On the sign reward the step map's return equals that displacement. On the product reward the on-axis slope is `sqrt(2/π)`, and `5.65685 * sqrt(2/π) = 4.51352`. These are checks C1–C8.

The identity started at m = (0.05, 0, 0.05) on the sign reward finishes at 4.95067, below the step map by 0.706 (C13). The origin is an equilibrium of the exact gradient and it is unstable.

The linear reward is the null. The same step map that solves the sign reward is an equilibrium at return 0. Identity reaches 5.65685.

## Stochastic updates, sign reward

Update 5, mean over seeds 0–4: step map 0.70706, identity 0.10266, gap 0.604 (C10, required > 0.4). Update 40: step map 5.65651, within 0.05% of the analytic value (C9). Identity mean 4.662, seed values 4.375, 4.705, 4.844, 4.684, 4.703. The gap shrinks from 0.604 to about 0.995 and does not close. Orthogonal maps finish at 4.724 (range 4.511 to 4.833). A frozen random pair rotation finishes at 4.450 (range 3.779 to 4.957). Neither beats the step map. The smooth slope-10 hand map finishes at 5.378 (C15).

The one-dimensional comparison is stricter. Identity restricted to e0 stays at return 0 in every stochastic seed, because `m2` cannot move and the sign return is `m0 * (2 Phi(m2) - 1)`. The step map restricted to e0 matches the full step map in every seed, return 5.65685. A coordinate-axis controller and the oracle spend the same per-update KL and do not meet.

Full-space identity does leave zero. By update 40 it has recovered most of the step map's return. First-order energy predicts the exact curve and the early stochastic gap. It does not say the full-space gap stays large.

## Stochastic updates, product reward: missed prediction

C14 required the stochastic step map to finish within 5% of 4.51352. The five seeds finished at 10.353, 10.264, 8.620, 11.094, and 7.765, mean 9.619. The prediction is wrong. The analytic path stays at `m2 = 0`, where `E|m2 + e|` is minimized, so the transverse derivative is zero and any kick grows. Score noise supplies the kick. KL from the start on those seeds is about 12.4 rather than 16, so the path is not the straight e0 ray.

Full-space identity, whose gradient starts at 0, finishes at mean 15.184 (KL from the start 15.187). For this reward `J = m0 m2` and `J` cannot exceed the KL from the start. The seeds sit on that bound. At update 40 the identity is ahead of the step map. At update 5 the step map still leads, 0.564 against 0.159. Local energy ordered the early curve and not the later one.

The one-dimensional step controller cannot make that transverse move. It stays on the analytic value 4.514 in every stochastic seed. Identity restricted to e0 stays at 0.

## Linear reward under noise

Analytic identity reaches 5.65685 and the analytic step map stays at 0 (C7, C8). Stochastic identity matches that value (C11). Stochastic step, update 5, mean 0.103 against identity 0.707, gap 0.604 (C12). The numbers match the sign-reward pair because `sign(a2) a0` after the step map is `z0`, the same objective as the linear reward under the identity. By update 40 the stochastic step map has escaped to mean 4.662. The one-dimensional step controller on e0 does not: its return stays 0, since the linear-reward return of the step map is `m0 * (2 Phi(m2) - 1)` and `m2` is fixed.

## What this supports

H1 holds for these maps: the action law at the origin matches, to the Monte Carlo error above. H2 holds for exact natural gradient, and for a one-dimensional controller, on the sign reward. H2 holds only partially for full-space stochastic updates: a gap remains at update 40 on the sign reward, and it reverses on the product reward. H3 holds against every linear subspace at first order, and against the tested one-dimensional identity controller over 40 stochastic updates. The best one-dimensional linear axis is not in this run; it is registered as `p2a_ridge_v1` and was not used to read this artifact. H4–H6 are untouched. H7 holds for the exact gradient and for the first few stochastic updates, and it fails as a predictor of the update-40 product curve.

An oracle step map is not a learned representation.
