# Frozen-readout prediction, fixed before the run

Study `p2c_readout_v1`. The executed action is \(a=(\tanh(x_0), x_2)\), and the reward is \(\mathrm{sign}(a_1)a_0\). The step map makes this \(\tanh(z_0)\). The identity has gradient 0 at the origin. A direct Monte Carlo of the population step map gives update-5 return 0.408 and update-40 return 0.9998. The linear axis \((e_0+e_2)/\sqrt{2}\) gives 0.114 and 0.995. The step map's normalized energy on this reward is 0.930.

The learner sees only samples of this reward at \(\mu=0\). It does not see the step map. Q1 requires held-out energy above 0.6. Q2 requires update-5 return above 0.25, between the linear axis and the step map. Update 40 is not a separator, because both the axis and the step map have saturated.
