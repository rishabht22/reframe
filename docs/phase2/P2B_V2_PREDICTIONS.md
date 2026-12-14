# P2-B longer fit, fixed before the run

Study `p2b_learn_v2`. Checks are in `configs/phase2/p2b_learn_v2.json`.

`p2b_learn_v1` stands. Its update-40 mean was 3.286, below the best linear axis at 3.9997. Its energy was still rising at step 400. This run asks only whether 2000 steps, with every other setting unchanged and with no advantage noise, pushes the held-out energy above 0.9 and the update-40 return above 4.2. Update 5 is predicted above 0.65, against 0.606 at 400 steps and 0.707 for the step map.

If L3 fails while L1 passes, more energy did not beat the linear axis at this horizon. If L1 fails, the objective has flattened below 0.9. Neither outcome edits v1.
