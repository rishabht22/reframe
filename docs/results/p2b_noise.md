# Advantage noise on the sign-reward fit

Run `p2b_noise_v1`, git `421eed3`, GPU 3, wall 200 s, seeds 15–19. Artifact: `/ICONAS/users/rishabh/reframe/runs/phase2/p2b_noise_v1/result.json`. All three checks passed.

The fit is 2000 steps, batch 4096. Observed reward is the sign reward plus independent Gaussian noise. Evaluation and adaptation use the clean reward.

| Noise sd | Energy | Update 5 | Update 40 | Update-40 seeds |
|---|---|---|---|---|
| 0 | 0.9511 | 0.688 | 5.161 | 5.169, 5.303, 5.012, 5.168, 5.152 |
| 4 | 0.9323 | 0.681 | 4.929 | 5.052, 5.150, 4.675, 4.996, 4.771 |
| 8 | 0.9022 | 0.671 | 4.779 | 4.918, 5.043, 4.657, 4.880, 4.396 |

The sign reward has second moment 1, so standard deviation 8 is eight times that scale. Every seed at every noise level finishes above the best linear axis at 3.9997. The lowest seed at standard deviation 8 is 4.396. Energy falls from 0.951 to 0.902. This batch does not reproduce the collapse of the high-dimensional gate. That gate used a weak planted gain, many states, and far fewer effective samples per direction.
