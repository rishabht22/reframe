# P2-B predictions, fixed before the run

Study `p2b_learn_v1`. Checks are the `checks` field of `configs/phase2/p2b_learn_v1.json`.

Question: on the sign reward, where the step map beats the best linear axis over 40 updates (3.9997 vs 5.6569), can the existing cross-fitted energy objective learn a pair rotation from the identity that beats that axis?

This is same-objective learning. The adaptation reward is the reward the map was trained on. It is not transfer, and it is not a robot result. The map is frozen before the 40 KL-target updates. The one-dimensional controller is the leading direction of a fresh gradient estimate, not a hand-chosen coordinate.

Noiseless sign reward: held-out normalized energy above 0.7, update-5 return above 0.45, update-40 return above 4.2. The last bar is the ridge result plus a margin. Missing it means this objective did not beat the best linear axis on the reward where that comparison is favorable.

Noiseless linear reward: held-out energy above 0.95. The identity is already optimal. Falling below that means training damaged a solved linear reward.

Sign reward with advantage noise of standard deviation 1: held-out energy below the noiseless sign mean. The size of the drop is reported and is not given a second threshold. Do not edit the config if the drop is small or if the noiseless run itself misses.
