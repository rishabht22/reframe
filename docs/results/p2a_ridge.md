# P2-A ridge addendum

Run `p2a_ridge_v1`, git `d2f26d5`, after `p2a_controlled_v1` and without changing it. Artifact: `/ICONAS/users/rishabh/reframe/runs/phase2/p2a_ridge_v1/result.json`. All four checks passed.

The controller is one-dimensional mean-shift along `(e0 + e2) / sqrt(2)`. That is the linear axis that maximises the second-order term of the sign reward. Exact natural gradient from the origin stays at return 0 on the sign reward and on the product reward (R1, R2).

Stochastic KL-target steps leave the origin. Both directions of the axis give the same return, and after the first step the gradient points outward, so all five seeds trace one path. KL from the start is 16, which means every step was aligned.

| Reward | Update 5 | Update 40 | Step-map reference from the v1 run |
|---|---|---|---|
| sign | 0.1915 | 3.9997 | 0.707 at update 5; 5.6569 at update 40, including the e0 controller |
| product | 0.2500 | 16.000 | 0.564 at update 5; analytic e0 controller 4.514 at update 40 |
| linear | 0.5000 | 4.0000 | identity full-space 5.6569; this axis spends half its displacement on e2 |

On the sign reward the best one-dimensional linear controller finishes 1.66 below the step map, and it is behind at update 5 (0.191 against 0.707). On the product reward it finishes at 16, on the bound `J = KL`, and the step map does not. A nonlinear interface is better for the sign reward against this comparator and worse for the product reward by update 40. The product ordering at update 5 still favors the step map (0.564 against 0.250).
