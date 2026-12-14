# Phase-2 hypotheses

Each claim needs its own evidence. A positive answer to an earlier claim does not answer a later one. Status is updated only after a run, and only from that run's artifacts.

| ID | Claim | Status on 2026-12-14, before P2-A |
|---|---|---|
| H1 | A distribution-preserving latent map can leave the initial action law unchanged. | Supported for the P2-A maps. At mu = 0, covariance error ≤ 0.0076 on 200,000 draws (`docs/results/p2a_controlled.md`). |
| H2 | Behaviorally equivalent policies can have different finite-horizon learning curves under the same mean-shift controller and the same per-update KL. | Supported for exact natural gradient and for one-dimensional e0 steering on the sign reward (identity stays at 0, step map reaches 5.657). Partial for full-space stochastic steering: the sign gap shrinks from 0.604 at update 5 to about 1.0 in level but identity reaches 4.662 against 5.657. On the product reward the order reverses by update 40. |
| H3 | A nonlinear interface can expose a reward direction that no linear subspace gets at first order, against the strongest linear comparator, not only against a random one. | Supported on the sign reward against the best one-dimensional linear axis: that axis finishes at 3.9997, the step map at 5.6569 (`docs/results/p2a_ridge.md`). Not supported on the product reward at update 40: the same axis finishes at 16 and the step map's axis at 4.514. |
| H4 | A useful nonlinear map can be learned from source rewards without the target optimum or an oracle map. | Supported on the sign-reward bandit at 2000 steps: energy 0.951, update-40 return 5.068, above the best linear axis at 3.9997 (`docs/results/p2b_learn_v2.md`). At 400 steps, and at batch 64 with noise sd 4, the same objective loses that update-40 comparison. It also succeeds when the reward is \(\mathrm{sign}(a_1)a_0\) on the frozen readout \(a=(\tanh(x_0), x_2)\): update-5 return 0.399 against 0.408 for the step map (`docs/results/p2c_readout.md`). The historical high-dimensional gate remains a failure. Not a robot policy. |
| H5 | A map learned on source objectives and then frozen improves RL on held-out objectives. | Supported for the sibling `sign(a2) a1`, which the same step map linearizes: mean return 5.169, energy 0.950, seeds 10–14 (`docs/results/p2b_sibling.md`). Not supported for a linear reward: mean return 0.368 against 5.657 for identity. |
| H6 | The benefit appears in naturally trained generative policies on manipulation tasks. | Not supported by the completed Can experiments. Square linear results are still running. No new robot nonlinear run is registered. |
| H7 | Accessible energy, or a stated refinement of it, predicts adaptation and says when a nonlinear interface should help. | Local energy matches the exact curves and the update-5 stochastic order. It misses the update-40 product curve (C14: step mean 9.619 vs predicted 4.514; identity mean 15.184). Same limitation already seen on Can e8000 (D-039). |

## Reading rule

H1–H3 on a constructed bandit do not establish H4–H6. H4 failing does not retract a positive H1–H3 result. H6 is the practical claim and is open until a pre-registered robot study finishes.
