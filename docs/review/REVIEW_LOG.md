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
| S9 | Less noise alone improves the frozen Can policies. Is training still worth it? | Tested in E6. For benchmark success hardly: halving the noise alone reaches 72%, more than any controller that acts with full noise, and training adds 9.2 points to that [-2.2, 20.6]. For the two new objectives yes: less noise does almost nothing, and balanced controllers lead by 34 points. The paper says both. |
| S10 | Constant noise did well in development and badly in the final runs. | Reported with both sets of numbers and the likely reason (a very short search). No claim about the method at its own budget. |
| S11 | Many comparisons are shown. Which one counts? | One was fixed beforehand (balanced against raw, average of three settings, ten seeds). The text and Fig. 7 mark it. The others are described with intervals and without claims of significance. |
| S12 | The area under the curve was not defined precisely. | Fixed: it is the average score during training. |
| S13 | The simulated gripper uses only the sign of its command, so its response has no physical size. | Limitation, in the paper. With a continuous gripper the raw ranking may be more meaningful. |
| S14 | The gain in lifting is the same for all kinds of steering in D1. What do balanced directions add? | The replays (E3) show it: fewer cans still in the air or dropped at the end. This comparison was not planned, and the log says so. |

## Mathematical review, first pass (2026-12-24)

- The rankings were computed again from scratch for all three policies and k = 2, 4, 8. The subspaces agree with the stored ones (overlap 1.00000).
- The primary comparison, E1 and E2 were computed again from the outcomes of single episodes, with separate code. The numbers are the same.
- The paper has two displayed equations, the steering rule and the two averages. Both are needed. There are no proofs.

## Engineering review, first pass (2026-12-24)

Read line by line: the ranking (`response.py`, `build_interfaces.py`), the training wrapper (`ppo_run.py`), the learner (`ppo.py`), the objectives, both baselines, the replays and the registered analysis. Then checked against the 140
training records of learned methods in D1 to D3 and E1, and the 15 constant-noise searches:

- Within a setting, the stored configurations of the learned methods differ only in the name and in the file of directions (and, for residual actions, the size of the correction).
- For every training seed, all methods have exactly the same 100 outcomes before training. So they share the evaluation episodes and noise, and start as the frozen policy.
- Every learned run has five evaluations of 100 episodes and 101,725 to 102,187 robot steps (a run ends with its last full batch).
- No file in `reframe/` and not the scheduler changed between the first and the last of these runs. One of them (D2, raw, seed 200) started while a new analysis script was not yet committed; the training code was the committed one.
- The stored directions have the hashes recorded when they were built (19 files for each Can policy).
- To do: the text at the top of `reframe/phase/interface.py` describes the steering rule of the development runs. The final runs take only the directions from this file and use the rule in `ppo_run.py`. The text should say so.

## Reproducibility review, first pass (2026-12-24)

- In a fresh copy of the repository, the registered analysis, the secondary measures and the tables of E2 and E4 were computed again from the committed results. Every file came out identical.
- Every number that the manuscript prints from a result is a macro written by `scripts/make_numbers.py`. The other numbers in the text are settings of the experiments. All sources named in `claim_manifest.json` are committed.
- The manuscript builds in that copy and has the same text.
- To do when the processors are free: the full test suite, and a repeat of the first updates of one final training run.

## Visual review, first pass (2026-12-24, before E6 reported)

Every page was rendered and looked at. Found and fixed:

- Fig. 10 had moved behind the references, onto page 9. The main part may not go past page 8. The figures of Section 7 are now placed earlier, and the last one is on page 8.
- In Fig. 2 the label of the lowest arrow touched the line.
- Fig. 3 said "environment step" where the text says "robot step", and three of its four marked steps were hidden behind grid lines.
- Fig. 5 named the policies differently from the text ("Can, 5000 epochs" instead of "Can (5000)").
- To do: look at all pages again when the last table and the conclusion are in.
