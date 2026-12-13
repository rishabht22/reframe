# Why does fitting fail although a good map exists? Synthetic study (D-037 item 4)

Status: DESIGN, committed before any run.  Synthetic data only.  This is an explanation of a negative result, not another attempt to rescue the method: nothing from it is applied to the real data, no setting is changed, and the frozen real analysis is not touched.  The test states of the extension stay closed.

## Fact to explain
On synthetic data with a planted nonlinear structure and a known map of 30% ideal gain, the frozen procedure (sequential basis-adapted map, p.8 values, two initialisations, U_R from 128 states x 256 draws) reached a gain of 0.011 to 0.026 on average and a go in 5 of 60 datasets (docs/results/gonogo_gate_results.md).  Noiseless fits in the true subspace reached 0.013 to 0.022 (parallel form) against 0.33 to 0.38 for the known map.

## Common setup
- Generator of probe_gonogo_power.py (structures flip, smooth, varying; random layout per dataset; D = 28; per-state offset, D-034 pipeline).  Planted pair (I, J) rotated by an angle that depends on x_K.  Ideal gain = gain of the known map in the true planted subspace {A, I, J}, measured on the same datasets by the same code (oracle map), and reported in every cell.
- Starting point of every cell: the frozen procedure, i.e. adapted_sequential and adapted_sequential_rand, p.8 values (lr 3e-4, lam 1e-3, hidden 64, group batch 16, 2000 updates, patience 5), selection on validation energy, A/B training and all-pairs evaluation, 128 fit / 64 validation / 128 test states, 256 estimation draws + 32 normaliser draws, 30% ideal gain, U_R with k = 8.  Each cell changes ONE factor from this baseline, except where a cell says otherwise.
- Gain = test gain over the linear basis of the same cell, a dataset without a selected map counting as zero (as in the gate).  Reported per cell: ideal gain (mean), fitted gain (mean), fitted gain as a share of the ideal, verdict counts, mean best update.  Every cell is reported, also those that fail.
- At most 10 datasets per cell (cells use 3 to 5 per structure, stated below); seeds are tuning-range seeds disjoint from the power study (seed0 = 800000, dataset r uses seed0 + 1000 r + 17), the same seed for the same dataset across cells, so cells are paired.  With so few datasets only differences of the order of the ideal gain are interpretable; small differences are not claimed.

## Questions, cells and readings

### a. Representation: can the architecture express the good map?
a1. Direct regression (no reward data): train each map family, in the true subspace (k = 3), to reproduce the inverse of the known map (probe_gonogo_power.distill_to_oracle, 1500 steps), for the standard shared pair-rotation map, adapted_parallel and adapted_sequential.  Report the relative residual and the gain of the regressed map (evaluated like the known map).  5 datasets per structure.
- Reading: a gain near the ideal means the family can represent it, and a failing fit is then a search or data problem.  A gain far below the ideal at a small residual cannot happen by construction; a large residual or a gain far below the ideal means the family (pairing schedule and angle networks) cannot represent it.  No construction by hand is attempted: the regression answers the question more directly.
a2. Fit started at the regressed map (adapted_sequential, true subspace), noiseless data at 128 states and noisy data at 128 x 256.  5 datasets per structure.
- Reading: if the fit keeps its gain at both, the good map is a stable optimum and the failure is in the search from the p.8 start.  If it leaves the good map on noisy data but not on noiseless data, the objective with this budget has no preference for the good map (estimation).  If it leaves it already on noiseless data, the objective or the validation selection does not favour the good map.

a3 (added before the full run, after a smoke test of the pipeline on one flip dataset in which the regression of the adapted sequential form left the relative residual at 1.00 and the fitted gain at 0.017 against an ideal of 0.33).  Control for the reading of a1: the standard shared pair-rotation map regressed onto the known map in the ALIGNED layout, where the first layer of the map pairs the planted (I, J) and conditions on K (the layout of the earlier best-case tuning).  5 datasets per structure.
- Reading: a small residual and a gain near the ideal here, against a residual near 1 in the random layout, means that the failure to regress is about the pairing schedule (which pair of coordinates a layer rotates and which coordinates it conditions on) and not about the angle networks or the optimiser of the regression.  The adapted forms pair a basis coordinate with an outside coordinate by construction (D-031), in a frame rotated by Q, so the planted rotation of two basis coordinates by an angle of a third coordinate is expected to be outside their reach.  This is a hypothesis stated before the run, not a result.

### b. Optimisation: noiseless data, many states
Noiseless advantages (noise scale 0), 8 x more states (1024 fit / 512 validation), true subspace, adapted_sequential.  b1: 3 random starts (map seeds 0, 1, 2), p.8 values, each start analysed alone.  b2: the same with no early stopping and 6000 updates, start seed 0.  4 datasets per structure.
- Reading: if most starts reach a large share of the ideal gain, optimisation is not the limit when data are not the limit, and the failure comes from the data.  If few starts do, the landscape or the optimiser is the limit even without noise.  Spread across starts shows how much the start matters.

### c. Data: from the best case of b to the real budget
Same setting as b1 (seed 0), true subspace.  c1: noiseless, 128 x 256.  c2: noisy, 128 x 256 (the real budget).  c3: noisy, 1024 states x 256 draws.  c4: noisy, 128 states x 1024 draws.  5 datasets per structure.
- Reading: the cell where the share of the ideal gain collapses locates the limiting data dimension (states, draws or noise); c3 against c4 separates the number of states from the number of draws.

### d. Basis
d1. U_R with k = 8 (the frozen choice), d2. U_R with k = 16, each at the real budget (noisy, 128 x 256) and noiseless with 1024 states; the true subspace of cells b and c is the third level.  5 datasets per structure (4 for the noiseless 1024 cells).
- Reading: the gap between the true subspace and U_R is the cost of the estimated basis (earlier diagnosis: the planted directions have a squared projection of about 0.3 on U_R, near chance for 8 of 28).  If k = 16 closes the gap, the basis dimension is the issue; if not, the planted coordinates are not recovered by the linear energy at all.

### e. Signal strength
Real budget, noisy, adapted_sequential from the p.8 setting, with U_R (5 datasets per structure) and the true subspace (3 per structure).  e1: the linear loading of the planted pair (about 1% of the linear energy per coordinate) raised to 5%, 20% and 100% of the linear energy of coordinate A, with the nonlinear strength rq at its 30% calibration.  e2: the nonlinear strength raised so that the ideal gain is 60%, 120% and 240% (rq recalibrated per structure with the code of the gate, on the same layout; pair loading at 1%).  Ideal gain measured per dataset and reported.
- Reading: the smallest strength at which the fitted gain reaches half of the ideal gain on at least 80% of the datasets is the strength at which fitting starts to work (reported as a range given the sample size).  If it is far above 30%, the 30% planted gain is below what this fitting procedure can resolve at this budget.

## Compute
CPU only unless GPU 2 or 3 is free: one or two processes at nice 15, one thread each (the RL runs have first claim).  Resumable per dataset with raw result files in runs/fit_failure on the NAS; summaries committed by explicit path.  Expected 350 to 400 fits-pairs at about 70 to 300 s each.

## After the study
The D = 28 part of Experiment A is rerun with shared networks (5 seeds, D-025), as a separate step.
