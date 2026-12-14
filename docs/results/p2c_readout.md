# Frozen tanh readout

Run `p2c_readout_v1`, git `fc2d843`, GPU 3, wall 69 s, seeds 25–29. Artifact: `/ICONAS/users/rishabh/reframe/runs/phase2/p2c_readout_v1/result.json`. Both checks passed.

The executed action is \(a=(\tanh(x_0), x_2)\). The reward is \(\mathrm{sign}(a_1)a_0\). The step map makes this \(\tanh(z_0)\), with normalized energy 0.930. Its update-5 return is 0.408 and its update-40 return is 0.9998. The linear axis \((e_0+e_2)/\sqrt{2}\) returns 0.114 at update 5 and 0.995 at update 40. Update 40 does not separate them.

| Seed | Energy | Update 5 | Update 40 |
|---|---|---|---|
| 25 | 0.8906 | 0.401 | 0.979 |
| 26 | 0.8918 | 0.399 | 0.965 |
| 27 | 0.8865 | 0.401 | 0.977 |
| 28 | 0.8870 | 0.398 | 0.968 |
| 29 | 0.8884 | 0.393 | 0.978 |
| Mean | 0.8889 | 0.399 | 0.973 |

The learned update-5 return matches the step map (0.399 against 0.408) and beats the linear axis (0.114). The reward was a function of the executed action, not of the latent coordinate. The initial action law is still the pushforward of the same Gaussian, because the readout sits on a Gaussian-preserving map.
