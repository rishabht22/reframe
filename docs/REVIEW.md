# Review record

Review passes asked for in section 20 of `REFRAME_REDESIGN.md`. Each entry: the doubt, what was checked, what changed. Written by the author of the
project (no outside reviewer has seen it yet).

## Scientific

| Doubt | Check | Outcome |
|---|---|---|
| Does selecting a phase help, or was steering everywhere trained too little? | Budget study, 2,500 to 160,000 updates (R-016) | The advantage on Square belongs to the small budget. Abstract, results and conclusion say so |
| Does the actor for all phases fail because of what it learned, or because the phases disturb each other? | Four separate actors used together, same total updates | No clear difference. The first explanation in the paper was removed |
| Does the best phase depend on the budget? | All single phases with 40,000 updates | No |
| Would smaller noise alone give the gain, without learning? | Frozen policy with 0, 25, 50 and 75% of the noise, in all phases and in single phases, and trained actors with only their shift or only their scale (R-017) | On Can yes, for the larger part (72% against 75% with the actor). On Square and for the second policy no. Now in the abstract, in its own subsection with a figure, and in the limitations |
| Is one phase enough when training is long? | 160,000 updates (R-018) | No, steering all phases is ahead on both tasks. The sentence "as good as" was removed |
| Is the score better than simple rules? | Seven rules on the same rollouts | Only slightly better than "where most failures end". Stated in the results |
| Is the score still useful with few episodes? | Score and training with 100 and 300 episodes | No. Stated in the results and in the limitations |
| Do the comparisons with DSRL and PSS represent the published systems? | They share our learner, data and budget | Called "style" everywhere, listed under limitations |
| Is the KL limit equal for all methods? | KL per decision measured in the evaluation | Not for the DSRL-style actor. Method text corrected, table added |
| Is the saved training relevant? | Training time measured | About one minute per run. Stated in the results |
| Do the intervals cover different pretrained policies? | All replicates of a condition share one checkpoint | No. Added to the limitations, together with the number of comparisons and the missing comparison with fine-tuning |
| Do five replicates carry the claims? | Exact sign-flip test | It cannot go below p = 0.06. The paper shows intervals and single replicates and names differences below ten points as open |
| Does it hold for other policies? | Second Can checkpoint with the precise objective, not used in development | Yes: the score names the place phase in all five replicates and it gains most. The test covers one more policy of the same task family, which the limitations say |
| Does steering survive errors of the object pose? | Constant errors of 10 and 20 mm (s.d.) | At 10 mm yes, at 20 mm partly on Can and not on Square. Stated in the analysis |
| Is there prior evidence for or against the Can result? | Literature search for noise selection without an actor | A constant noise vector found by search helps on Can and not on Square (Patil et al. 2026), the same pattern. Cited |

## Engineering

- The fast learner is tested against a PyTorch reference, the fast simulator step and the decoder against the originals (`tests/steer`, `tests/envs`).
- Two runs with 160,000 updates ended with invalid parameters. Cause (subnormal numbers with `-ffast-math`), fix and test: `EXPERIMENTS.md`. All other actors were checked.
- Untrained actors reproduce the frozen policy episode by episode. Common reset seeds and noise were checked on the raw files.

## Reproducibility

- P1, P2 and the means of all five conditions were recomputed from the raw run folders with a separate script that does not use the analysis module. All agree.
- A second script recomputed 43 numbers of the exploratory runs from the raw episode files (longer training, noise controls, position errors, small data sets, second policy). All agree.
- A fresh clone rebuilt the analysis, every figure, every table and the paper from `results/`. All generated files were identical to the committed ones, except for time stamps inside the PDF of the paper.
- Every claim is listed in `claim_manifest.json` and tested by `scripts/check_claims.py`: 30 of 30 hold.

## Mathematics

- The score is the policy gradient at zero steering strength, times a step size fixed by a KL limit. Derivation in the appendix, the only one in the paper.

## Writing and figures

- Every page of the final PDF was looked at. Changed: abstract and introduction shortened, two figures and two tables moved to the appendix, the large result table no longer stands alone on a page,
  labels of the ablation figure use the words of the text, open markers explained in the captions.
- "Almost all of the possible improvement" became "most of the improvement", because longer training of all phases goes higher.
- The setup now says which runs are registered and which were added afterwards.
- The simple rule "where most failures end" also finds the place phase of the second policy. The results say so.
- The main part has nine pages in the IEEE conference format. For a venue with a limit of eight pages including references it has to be cut.
