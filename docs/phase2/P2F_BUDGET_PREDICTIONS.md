# P2-F finite-pool predictions

Registered before this run. Config: `configs/phase2/p2f_budget_v1.json`. The parent run `p2f_residual_v1` trained on a fresh batch of 4096 every step and is not edited.

## Change

One change from the aligned layer in the parent: the training advantages are a fixed pool of 128 states and 256 draws, reused for 2000 steps. Held-out energy is still computed on fresh draws. Adaptation is the same noiseless mixed reward. Seeds 15–19 are noiseless. Seeds 25–29 add unit Gaussian noise to that frozen pool.

## Why these bars

The parent aligned maps finished at mean update-40 return 7.781 with no noise and 7.810 with unit noise, against 5.672 for full identity. The fit-failure study found that a fixed noisy pool at 128 by 256 drops a known map to a small share of its gain, while the noiseless pool at that size keeps a substantial share. The bars use 6.5, which sits between the identity and the fresh-batch residual.

## Pass/fail

| ID | Rule |
|---|---|
| P0 | Noiseless pool: mean update-40 return at least 6.5. |
| P1 | Unit-noise pool: mean update-40 return at most 6.5. |

A miss is kept. If P1 fails because the return stays high, the residual fit is more robust than the extrapolation from the old gate, and the next run has to raise the dimension rather than retune this one.
