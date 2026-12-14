# P2-A ridge addendum, fixed before the run

Study `p2a_ridge_v1`. The pass/fail rules are the `checks` field of `configs/phase2/p2a_ridge_v1.json`.

`p2a_controlled_v1` is already finished (commit `8ac662c`, artifact `runs/phase2/p2a_controlled_v1`). This addendum does not change it. It adds the linear controller that was not in that run: one-dimensional mean-shift along `(e0 + e2) / sqrt(2)`, the axis that maximises the second-order term of the sign reward `m0 * (2 Phi(m2) - 1)`.

Exact natural gradient from the origin stays at return 0 on the sign and product rewards, because the full gradient is 0 there and every subspace inherits that. That is R1 and R2.

Under stochastic KL-target steps the equilibrium is unstable. Along this single axis the farthest a 40-step path can travel is `40 * sqrt(0.02)`, which puts equal mass `4` on `m0` and `m2`. The sign return there is `4 * (2 Phi(4) - 1)`, just under 4, against 5.657 for the step map's one-dimensional controller in the finished run. R4 checks the measured mean stays under 4.2. R3 checks that update 5 is still under 0.45, against 0.707 for that step controller. The final curve is otherwise reported seed by seed.

The linear reward is not a pass/fail endpoint. Moving this axis does change `m0`, so the return need not stay 0.
