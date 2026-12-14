# P2-B transfer: a sign-trained map on a linear reward

Run `p2b_transfer_v1`, git `5e3ae26`, GPU 3, wall 101 s, seeds 5–9. Artifact: `/ICONAS/users/rishabh/reframe/runs/phase2/p2b_transfer_v1/result.json`. Both checks passed.

The map is trained for 2000 steps on the sign reward only, then frozen. Each adaptation picks its own one-dimensional direction from that reward through the frozen map.

Sign reward, the training objective: update-40 returns 5.164, 5.140, 5.005, 5.281, 5.055. Mean 5.129 (T1, required > 4.2). Energies 0.958, 0.950, 0.952, 0.950, 0.951. This repeats the longer fit on new seeds. The best linear axis remains 3.9997.

Linear reward, never seen in training: energies 0.0001, 0.0006, 0.0011, 0.0001, 0.0005. Update-40 returns 1.207, −0.001, 0.627, 0.001, 0.004. Mean 0.368 (T2, required < 5.0). Identity on this reward reaches 5.657. The learned rotation removes the first-order gradient of the linear reward. One seed wanders to 1.207. The others stay near zero.

The map is specific. It helps the reward it was trained on and does not help a reward for which the identity is already the right interface. Held-out improvement is not automatic. The controller saw the adaptation reward when it chose its direction. The map did not.
