# Synthetic go/no-go gate: protocol (committed before the tuning results of the sequential form and before any power dataset)

Pipeline: D-033 and D-034 (all-pairs U_R with eq. 8 weights, baseline from the independent draws, per-state offset in the synthetic returns), random layout per dataset, ideal gain defined in the true planted subspace (calibration `calib_d034.json`).

## Choice of form and setting (D-031 item 3, rule fixed before the sequential tuning results exist)
- Candidates: form in {adapted_parallel, adapted_sequential} x setting in {p8 (p.8 values, hidden 64), h16 (hidden 16)}; each candidate fits both initialisations (identity-like and small random, `_rand`), each setting analysed alone.
- Data: tuning seeds (seed0 = 0), 5 datasets per structure (flip, smooth, varying), 30% ideal gain, noisy data: 15 datasets per candidate.
- Score of a candidate = (sum over its 15 datasets of the validation energy of the selected map, with the energy of the selected linear basis used for a dataset where no map is selected) / (sum of the validation energy of the selected linear basis) - 1.  A dataset without a selected map therefore counts as zero gain.  Validation energy is the eq. 8 mean on the 64 validation states.
- The candidate with the highest score is chosen.  If the two best scores differ by less than 0.01 the choice is called weak in the report and the higher score is still taken.
- Power study candidates: the chosen candidate and the p.8 starting setting (standard maps, `identity` and `small_random`), i.e. two settings times two initialisations, chosen per dataset on validation energy.  Nothing else enters.
- If the power study of the chosen form would take more than about 10 hours, it is not reduced here: the cost is reported.

## Sample sizes and seeds of the power study
- At least 20 datasets per structure at 15% and at 30% ideal gain; 100 datasets at 0% gain.  Fresh seeds: seed0 = 500000 (dataset r uses seed0 + 1000 r + 17).
- Gate: at least 80% go at the 30% gain for each of the three structures.  Also reported: go share at 0% (false go), no-go share at 30% (false no-go).
- Interleaved order: 30% and 15% first, 0% last; no stopping on interim results.
