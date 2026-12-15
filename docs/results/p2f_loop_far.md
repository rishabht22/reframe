# Closed-loop mixed thrust, target 20 (p2f_loop_far_v1)

Recorded 2026-12-14, 17:00 PST, from `runs/phase2/p2f_loop_far_v1/result.json`. Registration commit `183e16e`. The run printed `4/5` on GPU 0. The config was not edited.

Horizon 16, leak 0.5, target 20. The identity path of the one-step reward is not the comparison here. The comparison is the closed-loop cost.

| Interface | J0 | J5 | J40 |
|---|---|---|---|
| identity | −402.785 | −351.372 | −91.362 |
| residual | −402.489 | −331.249 | −32.168 |
| learned | −402.975 | −331.897 | −39.827 |

Update-40 identity seeds are −92.90, −92.47, −90.97, −87.42, −93.06. Residual seeds are −32.34, −32.18, −32.03, −32.20, −32.09. Learned seeds are −42.35, −37.13, −38.34, −36.70, −44.61. Learned source rho is 0.973, 0.981, 0.977, 0.983, 0.983.

F0 missed. The update-0 gap is 0.297 against a bar of 0.05. Seed standard deviations of that return are 0.24 and 0.32, so 0.297 is about one and a half standard errors of the difference of means. The bar was the target-1 tolerance. It does not show that the initial laws differ. It is still a missed check, and the bar is not widened.

F5, F40, L5, and L40 passed. At update 5 the residual leads by 20.1 and the learned maps by 19.5. At update 40 the residual leads by 59.2 and the learned maps by 51.5. The learned maps trail the oracle residual by about 7.7 and stay far ahead of the identity. Target 1 remains the case where five updates erase the gap. Target 20 is the case where one slope has not arrived and the second slope still matters.
