# Review record

Review passes asked for in section 20 of `REFRAME_REDESIGN.md`. Each entry: the doubt, what was checked, what changed. Written by the author of the
project (no outside reviewer has seen it yet).

## Scientific

| Doubt | Check | Outcome |
|---|---|---|
| Does selecting a phase help, or was steering everywhere trained too little? | Budget study, 2,500 to 160,000 updates (R-016) | The advantage on Square belongs to the small budget. Abstract, results and conclusion say so |
| Does the actor for all phases fail because of what it learned, or because the phases disturb each other? | Four separate actors used together, same total updates | No clear difference. The first explanation in the paper was removed |
| Does the best phase depend on the budget? | All single phases with 40,000 updates | No |
| Would shorter noise vectors alone give the gain, without learning? | Frozen policy with zero, half and bounded noise | see `EXPERIMENTS.md` |
| Is the score better than simple rules? | Seven rules on the same rollouts | Only slightly better than "where most failures end". Stated in the results |
| Is the score still useful with few episodes? | Score and training with 100 and 300 episodes | No. Stated in the results and in the limitations |
| Do the comparisons with DSRL and PSS represent the published systems? | They share our learner, data and budget | Called "style" everywhere, listed under limitations |
| Is the KL limit equal for all methods? | KL per decision measured in the evaluation | Not for the DSRL-style actor. Method text corrected, table added |
| Is the saved training relevant? | Training time measured | About one minute per run. Stated in the results |
| Do five replicates carry the claims? | Exact sign-flip test | It cannot go below p = 0.06. The paper shows intervals and single replicates and names differences below ten points as open |
| Does it hold for other policies? | Second Can checkpoint | see `EXPERIMENTS.md` |

## Engineering

- The fast learner is tested against a PyTorch reference, the fast simulator step and the decoder against the originals (`tests/steer`, `tests/envs`).
- Two runs with 160,000 updates ended with invalid parameters. Cause (subnormal numbers with `-ffast-math`), fix and test: `EXPERIMENTS.md`. All other actors were checked.
- Untrained actors reproduce the frozen policy episode by episode. Common reset seeds and noise were checked on the raw files.

## Reproducibility

- P1, P2 and the means of all five conditions were recomputed from the raw run folders with a separate script that does not use the analysis module. All agree.
- Every claim is listed in `claim_manifest.json` and tested by `scripts/check_claims.py`.

## Mathematics

- The score is the policy gradient at zero steering strength, times a step size fixed by a KL limit. Derivation in the appendix, the only one in the paper.

## Writing and figures

- to be completed with the final PDF
