# Validation direction scan (p2f_validation_direction_v1)

Recorded 2026-12-14 from `runs/phase2/p2f_validation_direction_v1/result.json`. Predictions: `docs/phase2/P2F_VALIDATION_DIRECTION_PREDICTIONS.md`. The run printed `0/1` on GPU 1. No test split was read.

NONE missed. Every column, including source and success on Can e8000 and Square, accepted a direction. The held-out energies are about 10^{-4}:

| Policy | Column | Energy | Identity energy | Ratio |
|---|---|---|---|---|
| Can e8000 | source | 0.000357 | 0.000206 | 1.73 |
| Can e8000 | success | 0.000158 | 0.000093 | 1.71 |
| Square | source | 0.000265 | 0.000144 | 1.84 |
| Square | success | 0.000102 | 0.000046 | 2.19 |

The linear energies on these policies are about 0.02 to 0.05. A maximized ratio on half of 64 validation states clears 15% of a 10^{-4} baseline without reaching that linear scale. The miss does not justify a robot reinforcement-learning run, and it does not retract the Can no-go.
