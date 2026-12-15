# Source-only reflection discovery (p2f_discover_v1)

Recorded 2026-12-14 from `runs/phase2/p2f_discover_v1/result.json`. Registration commit `f2b136d`. The process started at git `37f8e7c` and printed `8/8` on GPU 0. The config was not edited.

Unit reward noise. 128 states by 256 draws. Five seeds, 100–104. A reflection is accepted only from the observed source pairs. The identity column is the same adaptation seed with no reflection.

| Layout | Reward | D | Mean return | Identity mean | Flips |
|---|---|---|---|---|---|
| aligned | mixed | 8 | 7.989 | 5.687 | (1, 2) in every seed |
| aligned | mixed | 16 | 7.992 | 5.688 | (1, 2) in every seed |
| aligned | mixed | 28 | 7.977 | 5.645 | (1, 2) in every seed |
| permuted | mixed | 8 | 7.992 | 5.696 | one reflection, indices change with the permutation |
| permuted | mixed | 16 | 7.986 | 5.678 | one reflection, indices change with the permutation |
| permuted | mixed | 28 | 7.980 | 5.666 | one reflection, indices change with the permutation |
| rotated | mixed | 8 | 5.705 | 5.705 | none |
| rotated | mixed | 16 | 5.655 | 5.655 | none |
| rotated | mixed | 28 | 5.696 | 5.696 | none |
| aligned | linear | 8 | 5.650 | 5.650 | none |
| aligned | linear | 16 | 5.652 | 5.652 | none |
| aligned | linear | 28 | 5.643 | 5.643 | none |

M8, M16, M28, and P28 passed, all above 7.0. L8, L8f, L28, and L28f passed: the linear reward accepts no reflection and the return gap is 0. Rotated layouts were not scored. They accept nothing, so the return stays on the identity.

The scan finds an axis-aligned sign interaction, including after a coordinate permutation, through D=28, at this noise level and this sample size. It does not find the same interaction after a dense rotation. It does not alter a pure linear reward. This is one reward family. It is not a robot result, and it is not the old synthetic gate.
