# Phase-2 hypotheses

Each claim needs its own evidence. A positive answer to an earlier claim does not answer a later one. Status is updated only after a run, and only from that run's artifacts.

| ID | Claim | Status on 2026-12-14, before P2-A |
|---|---|---|
| H1 | A distribution-preserving latent map can leave the initial action law unchanged. | Mathematical statement is Proposition 1.2 in `docs/theory/DERIVATIONS.md`. P2-A checks it numerically for the interfaces in that study. Not yet run. |
| H2 | Behaviorally equivalent policies can have different finite-horizon learning curves under the same mean-shift controller and the same per-update KL. | Not yet run. P2-A is the first test, on a 3-dimensional Gaussian bandit. |
| H3 | A nonlinear interface can expose a reward direction that no linear subspace gets at first order, against the strongest linear comparator, not only against a random one. | The population identity for `b = w v_1` is already proved (energy 0 for every orthogonal map, up to `2/pi` for one pair rotation). P2-A asks whether that gap appears in the learning curve. |
| H4 | A useful nonlinear map can be learned from source rewards without the target optimum or an oracle map. | Unsupported by the historical learner: the synthetic gate found a planted 30% gain in 5 of 60 datasets, and the real Can map lost 9.7% to PSS-style. A revised learner is not yet registered. |
| H5 | A map learned on source objectives and then frozen improves RL on held-out objectives. | Not tested for any revised learner. The historical Can map did not improve matched-KL curves. |
| H6 | The benefit appears in naturally trained generative policies on manipulation tasks. | Not supported by the completed Can experiments. Square linear results are still running. No new robot nonlinear run is registered. |
| H7 | Accessible energy, or a stated refinement of it, predicts adaptation and says when a nonlinear interface should help. | Partly inconsistent already: on Can e8000, energy did not order the matched-KL curves (D-039). P2-A separates exact natural gradient, where energy is the local slope, from stochastic KL-target steps, where a zero gradient is normalized noise. |

## Reading rule

H1–H3 on a constructed bandit do not establish H4–H6. H4 failing does not retract a positive H1–H3 result. H6 is the practical claim and is open until a pre-registered robot study finishes.
