# Noise sweep, fixed before the run

Study `p2b_noise_v1`. Standard deviation 1, in `p2b_learn_v1`, changed the sign-reward energy by 0.009. This run uses standard deviations 0, 4, and 8, seeds 15–19, and the same 2000-step fit.

The sign reward has second moment 1, so standard deviation 8 is eight times the reward scale. The batch is 4096. N0 requires the noiseless update-40 mean to stay above 4.2. N8 requires the noisiest fit to stay above 2.0, which is movement without claiming it beats the linear axis at 3.9997. ND requires the energy at standard deviation 8 to fall below the noiseless energy. Sigma 4 is reported only.

If N8 fails, this budget has collapsed. If ND fails because the two energies match, heavy noise did not move the fit at this batch size, which would separate this bandit from the high-dimensional gate.
