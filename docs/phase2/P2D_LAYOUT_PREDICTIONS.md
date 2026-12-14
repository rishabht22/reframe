# Layout study, fixed before the run

Study `p2d_layout_v1`. Dimension 6. The reward is `sign(x2) x0`. Coordinates 1, 3, 4, and 5 do not enter it. The best linear axis is `(e0+e2)/sqrt(2)`. Started at a mean of 0.001 along that axis, exact natural gradient finishes just under 4 after 40 steps of latent KL 0.01. That is check R0. If it fails, the adapter is wrong and the learned curves are not evidence.

The aligned layer rotates coordinates (0, 1) conditioned on coordinate 2. It is the D=3 solution with three inert coordinates. A1 and A2 require held-out energy above 0.7 and update-40 return above 4.2, the same bar the D=3 fit cleared at batch 4096.

The schedule is the default four-layer shared pair-rotation map. Its pairing is redrawn from the training seed and is not given the reward coordinates. Its five seeds are reported. There is no pass/fail bar. A high energy means gradient descent found the coordinates. A low energy means this budget does not, even though the reward is the strong sign reward and the batch is 4096.
