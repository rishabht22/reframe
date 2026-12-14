# P2-B: learning the sign-reward rotation

Run `p2b_learn_v1`, git `8ee7b49`, GPU 3 (NVIDIA L40S), wall 154 s. GPU 2 was occupied by another user and was not used. Artifact: `/ICONAS/users/rishabh/reframe/runs/phase2/p2b_learn_v1/result.json`. Four of five checks passed. S3 failed and is not revised.

The map is one pair rotation, last layer initialized at zero, trained for 400 Adam steps (batch 4096, learning rate 3e-4, angle penalty 1e-3) on rewards observed at mu = 0. It is then frozen. Adaptation is 40 KL-target steps of size 0.01 along the leading direction of a fresh gradient estimate. The training reward and the adaptation reward are the same.

## Sign reward, no advantage noise

Held-out normalized energy, seeds 0–4: 0.752, 0.721, 0.676, 0.770, 0.798. Mean 0.744 (S1, required > 0.7). The curve was still rising at the last checkpoint: the seed means of the logged evaluations are about 0.49 at step 100, 0.55 at 200, 0.62 at 300, and 0.74 at 400.

Update-5 return: 0.606, 0.606, 0.577, 0.615, 0.628. Mean 0.606 (S2, required > 0.45). The best linear axis from the ridge run is 0.191 at this update, and the step map is 0.707.

Update-40 return: 3.589, 3.095, 3.095, 3.049, 3.603. Mean 3.286. S3 required > 4.2, the ridge result of 3.9997 plus a margin. The learned maps do not beat that axis at update 40. Every learned direction is within a few degrees of e1 rather than e0. The objective finds a phase-shifted rotation, not the hand-built step in the first coordinate.

## Advantage noise of standard deviation 1

Sign-reward energies: 0.742, 0.712, 0.665, 0.760, 0.795. Mean 0.735, below the noiseless mean by 0.009 (S5). Update-40 returns: 3.536, 3.046, 2.957, 3.043, 3.617. Mean 3.240. At this noise level the fit is not the collapse seen in the high-dimensional gate. The drop is real and small.

## Linear reward

This reward is already first-order optimal at the identity. Final energies are 1.002, 1.001, 0.998, 1.001, 1.004 with no noise, and the same to three digits with noise of standard deviation 1. A cross-fitted energy on a finite sample can sit slightly above 1; that is not a gain past the population bound. Update-40 returns are 5.65 to 5.66, matching full-space identity. Training does not damage this solved reward (S4).

## Reading

H4 is partial on this example. From the identity, the existing objective learns a rotation whose early adaptation beats the best linear axis (0.606 against 0.191) and whose energy is about 0.74. At update 40 that rotation loses to the axis (3.286 against 3.9997). The miss is not advantage noise of this size. The training curve had not flattened, so a longer run is a separate study, not a change to these checks.
