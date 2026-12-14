# Phase 2 protocol

Registered 2026-12-14 by D-041, before any phase-2 run.

## What changed, and what did not

The owner authorized a new investigation of the original hypothesis: two generative policies can share an initial action distribution and still differ in how fast mean-shift reinforcement learning can adapt them, and a learned Gaussian-preserving nonlinear interface might create that difference.

D-037 is not reopened. Its map, its test split, and its −9.7% gain stay as reported. New runs use new identifiers. Sealed splits stay sealed. `runs/gonogo_real/result.test_arrays.npz` and `runs/generality/can_e8000/result.test_arrays.npz` remain the only reanalysis routes for those test reads.

Square `ext_square_td100_e3000_v2` continues under D-038. Phase 2 does not read its states and does not change its rewards.

## Order of evidence

1. **P2-A, controlled bandit.** Exact and stochastic mean-shift on identity, subspaces, an oracle step map, a smooth approximation, a random orthogonal map, and a frozen random pair rotation. Predictions: `docs/phase2/P2A_PREDICTIONS.md`. This can support H1–H3 and the local part of H7 only.
2. **P2-B, learning under noise.** A revised fit, pre-registered after P2-A, on synthetic rewards where the right answer is known, including null rewards where the nonlinear map should not win. The historical gate's failure is the baseline the revision has to beat. No threshold is chosen after seeing the revision's test draws.
3. **P2-C, sequential control.** A small continuous-control task with a frozen generative policy, source objectives disjoint from the held-out objective. Only if P2-B shows the learner can recover a known gap. The readout study already used the id `p2c`. The sequential study is `p2seq_track_v1`.
4. **P2-D, robot.** New runs on Lift, Can, or Square checkpoints, new probe identifiers, map frozen before target RL. Not a reuse of `ext_can_e5000_v1`.

Stopping inside this order is allowed. A failed P2-B ends the claim that the present learner finds useful maps. It does not delete P2-A if P2-A held.

## Rules that bind every phase-2 run

- Predictions, seeds, and the pass/fail rule are committed before the run.
- The output directory is new. A failed run is kept.
- Oracle maps are labeled oracles.
- CPU jobs: `CUDA_VISIBLE_DEVICES=""`, `OMP_NUM_THREADS=1`, nice 15 while Square or another heavy job is using the quota, otherwise nice 10. One heavy job at a time.
- GPU jobs only through `scripts/run_gpu3.py`, after `nvidia-smi`. D-044: one or two empty GPUs, otherwise CPU. No Slack note.
- Artifacts go under `/ICONAS/users/rishabh/reframe/runs/phase2/`.
- The manuscript may not cite a phase-2 number that is not in a saved artifact.

## Hypotheses

See `docs/phase2/HYPOTHESES.md`.
