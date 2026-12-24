# Review of the manuscript and the code

The passes asked for in `REFRAME_REDESIGN.md`, section 20. Each entry names an objection a skeptical reviewer could raise, and what was done. "Open" means that work is still to do; "limitation" means that the paper
says so and the project does not resolve it.

## Scientific review, first pass (2026-12-24, before E4 to E6 reported)

| # | Objection | Answer |
|---|---|---|
| S1 | Two of the three objectives ask for a different arm motion. They favor directions that move the arm, so the average over settings is no neutral verdict. | True, and said twice (results and limitations). Benchmark success alone also favors balanced directions, by less: 3.4 points [1.1, 5.6]. |
| S2 | At eight directions, the setting of PSS, the two rankings do not differ. | Said in the text and shown in Fig. 9a. The claim is limited to very few directions. |
| S3 | The raw ranking is not PSS: PSS replaces the noise inside its directions and uses another learner. | The method section says so, and the baseline is called "PSS-style" everywhere. |
| S4 | Balanced directions are nearly the arm-only directions. Leaving the gripper out of the ranking would do the same. | True for two of the three policies; the method section says so. It is a reason not to train both. To be repeated in the conclusion as plain advice. |
| S5 | The directions were computed once per policy, and "random" is a single draw. | Limitation, in the paper. The intervals describe training seeds only. |
| S6 | Perhaps balanced controllers win because they shift the noise farther. | Checked in the run records. In D1 both rankings end with a shift of 0.83 units on average (0.94 against 0.73 in D2, 0.86 against 0.74 in D3). Every update has the same size limit. |
| S7 | Training is short, 100,000 steps against millions in related work. | Limitation, in the paper: early adaptation only. |
| S8 | Square is missing from the training comparison. | It was dropped by a rule fixed before the final runs, because steering all directions made it worse. In the paper, with the numbers. |
| S9 | Less noise alone improves the frozen Can policies. Is training still worth it? | This is what E6 tests. Open until it reports; the paper will state the result either way. |
| S10 | Constant noise did well in development and badly in the final runs. | Reported with both sets of numbers and the likely reason (a very short search). No claim about the method at its own budget. |
| S11 | Many comparisons are shown. Which one counts? | One was fixed beforehand (balanced against raw, average of three settings, ten seeds). The text and Fig. 7 mark it. The others are described with intervals and without claims of significance. |
| S12 | The area under the curve was not defined precisely. | Fixed: it is the average score during training. |
| S13 | The simulated gripper uses only the sign of its command, so its response has no physical size. | Limitation, in the paper. With a continuous gripper the raw ranking may be more meaningful. |
| S14 | The gain in lifting is the same for all kinds of steering in D1. What do balanced directions add? | The replays (E3) show it: fewer cans still in the air or dropped at the end. This comparison was not planned, and the log says so. |

## Mathematical review, first pass (2026-12-24)

- The rankings were computed again from scratch for all three policies and k = 2, 4, 8. The subspaces agree with the stored ones (overlap 1.00000).
- The primary comparison, E1 and E2 were computed again from the outcomes of single episodes, with separate code. The numbers are the same.
- The paper has two displayed equations, the steering rule and the two averages. Both are needed. There are no proofs.
