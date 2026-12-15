# P2-F residual mixed reward

Registered before any stochastic adaptation or training run of this config. Config: `configs/phase2/p2f_residual_v1.json`.

## Task

D = 8. Reward r = a0 + sign(a2) a1. The residual map rotates the pair (a1, a3) by pi when a2 is negative and does not touch a0. Under that map r = z0 + z1, so the gradient is e0 + e1 everywhere. Under the identity, r = z0 + sign(z2) z1, and the gradient at the origin is e0. One KL-target step of size 0.01 therefore adds sqrt(0.02) to the identity and sqrt(0.04) = 0.2 to the residual, while those gradients stay constant. After 40 exact steps the identity is at 5.656854 and the residual is at 8. `tests/examples/test_residual.py` checks those paths and that the residual preserves N(0, I).

At a zero mean the action law does not depend on the map, so the reward law matches.

## What is trained

The aligned layer is told the pair (1, 3) and the conditioner 2. It starts at the identity. The schedule is the default four-layer map. Its pairing is seeded and is not told the coordinates. Seeds 5–9 are trained separately. The recorded schedule result is the seed with the highest held-out source energy, chosen before its adaptation return is used as the selected claim. Sigma is the standard deviation of Gaussian noise added to the training reward. Adaptation is a fresh KL-target run on the noiseless mixed reward.

Identity energy at the origin is 1 and E[r^2] is 2, so rho = 0.5. The residual has energy 2 and the same second moment, so rho = 1. A learned map has to clear the identity, not merely match it.

## Pass/fail

| ID | Rule |
|---|---|
| O5 | Stochastic residual leads full identity by at least 0.2 at update 5. |
| O40 | Stochastic residual leads the e0 axis by at least 1.0 at update 40. |
| O40b | Stochastic residual leads full identity by at least 0.5 at update 40. |
| A_rho, A_J | Aligned layer, no training noise: mean source rho at least 0.8 and mean update-40 return at least 6.5. |
| S_J | Selected schedule seed: update-40 return at least 6.2. |
| N_rho, N_J | Aligned layer, training noise sd 1: mean rho at least 0.7 and mean update-40 return at least 6.2. |

Oracle seeds are 20–24. A miss is kept. The config is not edited.
