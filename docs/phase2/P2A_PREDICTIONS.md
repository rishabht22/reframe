# P2-A predictions, fixed before the run

Study `p2a_controlled_v1`. Config: `configs/phase2/p2a_controlled_v1.json`. The pass/fail rules are the `checks` field of that file. This note says what those rules mean. A miss is reported. The config is not edited after the run to obtain a pass.

Square branching (`ext_square_td100_e3000_v2`, pid 1426010) is a separate D-038 job. This study does not read it and does not use robot data.

## Setting

D = 3. z = m + eps, eps ~ N(0, I). a = T(z). At m = 0 every T below has a ~ N(0, I).

The controller is mean-shift in a subspace, m = U mu, natural gradient (Fisher = I), and a latent KL of 0.01 along the gradient when the gradient is nonzero. A zero population gradient spends no KL. Stochastic steps use an unbiased cross-fitted score estimate, batch 16384, seeds 0–4. Curves for the identity and the step map are evaluated in closed form. The step map is an oracle for the sign reward, not a learned map.

Rewards: `sign` = sign(a2) a0, `product` = a2 a0, `linear` = a0.

## What is predicted

1. **Behavioral equivalence.** At mu = 0 the identity, a random orthogonal map, the step map, and the smooth slope-10 map all have action mean near 0 and covariance near I. This is Proposition 1.2 of `docs/theory/DERIVATIONS.md` plus the orthogonal case. The unit test checks it. It is H1 for this example.

2. **Exact natural gradient, sign reward.** The step map has J(m) = m0, so 40 aligned steps of KL 0.01 reach J = 40 * sqrt(0.02). The identity, including the full space, the first coordinate axis, and the (e0, e2) saddle, starts at gradient 0 and stays at J = 0. A one-dimensional step controller on e0 matches the full step controller, because the gradient is exactly e0. This is the local-to-finite-horizon claim: zero first-order advantage is an equilibrium of exact natural gradient, not merely a small first step.

3. **The equilibrium is unstable.** The same identity controller started at m = (0.05, 0, 0.05) leaves zero and finishes strictly below the step map (checks C13). Exact arithmetic from the origin does not represent a noisy start.

4. **Product reward.** The step map's gradient at m2 = 0 is (sqrt(2/pi), 0, 0) and stays on that axis, so J finishes at 40 * sqrt(4 * 0.01 / pi) = 40 * sqrt(2/pi) * sqrt(0.02). The identity stays at 0. This is the same geometry as the 2/pi energy bound: the slope per unit mean shift is sqrt(2/pi), and rho = 2/pi because E[r^2] = 1.

5. **Null.** On the linear reward the identity has slope 1 and the step map has slope 0 at the origin. The map that solves the sign reward is an equilibrium with J = 0 on the linear reward. Nonlinear structure is not uniformly helpful.

6. **Stochastic early gap.** After 5 updates the sign-reward step map leads the identity by more than 0.4 in mean return (C10). On the linear reward the inequality reverses (C12). Update 40 for the identity, orthogonal, and random pair-rotation maps is recorded and is not a pass/fail endpoint. If those maps catch up by update 40, the conclusion is that first-order energy predicted the early curve and did not determine the 40-update curve under noise-normalized KL steps.

7. **Smooth approximation.** A slope-10 tanh step, with a large-batch score gradient, finishes within 15% of the analytic step return on the sign reward (C15). It is still an oracle-shaped hand map, not a trained one.

## What this run does not claim

It does not show that a map can be learned from noisy source rewards (H4), that a frozen map transfers to a new objective (H5), or that any of this appears in a robot policy (H6). The step map is labeled an oracle. Random orthogonal maps cannot beat the identity at first order, because g_Q = Q^T g_I. Whether a random nonlinear layer is useful is measured, not assumed.

## Failure rule

If C1–C8 fail, the closed form or the stepper is wrong and the curves are not evidence. Fix the code and rerun under a new id. If C9–C15 fail and C1–C8 pass, report the miss and keep the curves. Do not retune the batch, the horizon, or the seeds against the outcome.
