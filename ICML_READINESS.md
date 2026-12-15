# ICML readiness

Status on 2026-12-14, after the manuscript corrections in `b54e013` and before the discovery and displacement runs have finished. This is not a claim that the paper is ready to submit.

| Requirement | Status | Note |
|---|---|---|
| Initial action-law preservation | Partially complete | Pair rotations are proved and tested. Conditional reflections are tested as involutions when the flipped set and the condition set are disjoint. Finite-precision and decoder clipping are not re-audited in this pass. |
| Existing numerical claims | Partially complete | The discrepancies in sections 4.1–4.7 of the 2026-12-14 directive are checked in `CLAIM_AUDIT.md`. The rest of the manuscript is not yet recomputed. |
| Mathematical correctness | Partially complete | Existing local-energy arguments stand. Finite-horizon theory and a normal-score diagnostic are not extended in this pass. |
| Originality | Not yet evaluated | Citations have not been re-checked against the papers in this pass. |
| Automatic geometry discovery | Partially complete | Coordinate scan: axis-aligned and permuted sign interactions through D=28; a dense rotation stays on the identity. Direction search: rotated recovery clears 7.0 at D=8 and, with a longer search, at D=16. D=28 reaches 6.965 and misses 7.0. One reward family, unit noise. |
| High-dimensional effectiveness | Partially complete | The rotated D=28 miss is the remaining finite-sample gap for this reward. |
| Strong baselines | Partially complete | Robot comparisons use full mean, PSS-style, reward-linear, and random frames. The validation-selected basis is no longer called the strongest linear basis. |
| Robotic policy experiments | Failed scientific hypothesis | The frozen Can map's held-out gain is negative. Square success does not move. No new robot run has been started. |
| Source-to-target transfer | Partially complete | Synthetic reward transfer exists for the sign map. A frozen map has not been transferred to a new robot objective. |
| Robustness | Partially complete | Told-pair noise ladder is recorded. The new scan is at unit noise only. |
| Statistical rigor | Partially complete | Robot tables use three seeds and do not claim significance. |
| Negative results | Partially complete | The Can no-go, the failed gate, the product-reward reversal, and the untold-schedule failures remain in the manuscript. |
| Experimental cost | Not yet evaluated | Wall-clock totals are not assembled. |
| Figures and tables | Partially complete | Main figures exist. The manuscript corrections are not yet recompiled. |
| Reproducibility | Partially complete | Version-2 seeding has a regression test for one known version-1 collision. A full rebuild command for every table does not exist yet. |
| Manuscript | Partially complete | The known wording errors above are corrected. The paper is not rewritten around a finished discovery result. |
| Citation accuracy | Not yet evaluated | |
| Research integrity | Partially complete | Sealed test arrays were not reopened. Unsupported identity wording was removed. The map-energy interval [0.0150, 0.0336] is still unresolved. |

The central open scientific question is unchanged: a useful reflection can be specified by hand or told to a layer, and the previous untold schedule does not find it as dimension grows. Whether a source-only scan finds axis-aligned sign interactions is the run now on GPU 0.
