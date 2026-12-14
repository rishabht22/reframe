# P2-B longer fit

Run `p2b_learn_v2`, git `72855bc`, GPU 3, wall 69 s. Artifact: `/ICONAS/users/rishabh/reframe/runs/phase2/p2b_learn_v2/result.json`. All three checks passed. The 400-step miss in v1 is unchanged.

Sign reward, no advantage noise, 2000 Adam steps, seeds 0–4.

| Seed | Energy | Update 5 | Update 40 |
|---|---|---|---|
| 0 | 0.9497 | 0.681 | 5.192 |
| 1 | 0.9535 | 0.696 | 4.850 |
| 2 | 0.9462 | 0.683 | 5.069 |
| 3 | 0.9530 | 0.689 | 5.152 |
| 4 | 0.9524 | 0.690 | 5.079 |
| Mean | 0.9509 | 0.688 | 5.068 |

The best linear axis finishes at 3.9997. Every seed is above that, and above the pre-registered bar of 4.2. The step-map reference is 0.707 at update 5 and 5.6569 at update 40. The learned maps close most of that gap and do not reach the oracle. The learned direction is a phase shift of the step, within a few degrees of e1 rather than e0. Energy flattened near 0.95 after about 1700 steps; it did not reach 1.

So on this reward, with this objective, unfinished training explained the update-40 loss to the linear axis. Two thousand steps reverse it. This is same-objective learning on a three-dimensional Gaussian bandit. It is not a robot result and not transfer.
