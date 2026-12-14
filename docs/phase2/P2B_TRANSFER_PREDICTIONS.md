# P2-B transfer, fixed before the run

Study `p2b_transfer_v1`. The map is trained on the sign reward for 2000 steps and frozen. Adaptation is then run twice: on the sign reward, and on the linear reward. The steering direction for each is estimated from that reward through the frozen map. Seeds are 5–9, not the seeds of the 2000-step fit already reported.

T1: sign-reward update-40 mean above 4.2, the same bar as the longer fit. This is a new-seed check that the learned map still beats the best linear axis, which finished at 3.9997.

T2: linear-reward update-40 mean below 5.0. Identity reaches 5.657 on that reward. The step map is first-order useless there. A map trained for the sign reward is predicted not to match identity.

The map does not see linear-reward samples during training. The controller does see the reward it is adapting to, when it picks its one direction. That is target information in the controller, not in the map.
