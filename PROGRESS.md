# REFRAME Progress Log

Facts only. Newest entries at the bottom of the dated log. Gates and requirement IDs refer to RESEARCH_PLAN.md.

## Dated log

### 2026-12-12 (project kickoff, day 1 of the primary research window)

- Read all 18 pages of `REFRAME_Research_Proposal.pdf` (text extracted with `pdftotext -layout`; pages with equations and figures, including pp. 5, 6 and 8, rendered and viewed).
- The repository contained only the PDF (plus one commit, `1496be4 test`).
- Wrote the tracking documents: RESEARCH_PLAN.md (requirements register, stage list, stop criteria, ambiguities), PROGRESS.md, DECISIONS.md, EXPERIMENTS.md and .gitignore.
- Host resources observed: 64 CPUs, 377 GiB RAM, 7 NVIDIA L40S GPUs. At 00:36 all GPUs had other users' processes on them, so CPU-only work goes first. No GPU has been used.
- Reference repositories cloned to `/ICONAS/users/rishabh/reframe/external`: dppo (commit cc7234a), dsrl (commit 8d21b9c), robomimic (commit d309eae). Their HEAD commits were re-checked on 2026-12-12 and match.
- `/ICONAS/users/rishabh/reframe` currently contains: cache, checkpoints, data, external, logs, runs.
- No code, no experiments and no results exist yet.
- Audited RESEARCH_PLAN.md against the PDF: 226 requirements, 18 ambiguities. Resolved the open ambiguities in D-004 to D-013 before any robot data.
- Probe power simulation: the 64 x 16 starting budget has 11-65% power for a 15% gain (docs/design/PROBE_POWER.md, D-008).
- In progress: literature review, simulator and checkpoint setup, Gaussian-preserving maps and Experiment A.
- GPU 3 approved for project runs, one job at a time (D-014). Launcher tested: 96% utilization alone, about 25% with the sharing cap forced on, oversized job stopped when shared.
- Released checkpoints downloaded for Lift, Can and Square from both the DPPO and DSRL folders; not yet verified.
- Early review of the transform and energy code found no violation of the exact-preservation rules; tests and the formal audit are pending.
- Literature check: no equivalent method found; novelty is limited to the combination (D-016). Open items: one unreadable NeurIPS 2026 paper, partial reads listed in docs/literature/REVIEW.md, and blocked sources in SEARCH_LOG.md. LIT-01 to LIT-03 are therefore still in progress.
- Generator adapter audited: 22 tests pass, parity with the DPPO and DSRL code below 1e-5 for six checkpoints, initial noise never clipped. One always-true assertion was found and fixed.
- ICML 2027: main body limit 8 pages, mandatory AI disclosure, author list frozen on January 14. Re-read the rules after the update announced for December 15.
- Base success with native noise (DDIM 8, success_dppo, CPU, Wilson 95%): Can e5000 48.0% [41.2, 54.9] and Can e8000 74.5% [68.0, 80.0], Square td20 e8000 38.0% [31.6, 44.9], Square td100 e3000 48.5% [41.7, 55.4], n = 200 each. All four lie inside the D-009 headroom range. Provisional until the construction-time randomness check is done.
- Lift e5000: 75/100 in the first run, 79/100 after the simulator model seed was fixed (fe3438e). Lift e8000: 96/100 in the first run, rerun in progress. The raw records of the first Lift runs were first reported lost but survive, and are kept as v1_SUPERSEDED directories.
- CPU throughput: about 750 low-level steps/s with 10 workers on a shared host.
- GPU 3 is in use by another user. Our decode benchmark is queued and starts when the GPU is free (D-015).
- Simulator stage audited. Snapshot restore is bit-exact: 56 points in the agent's sweep, plus my own check of 100 steps on Can and Square in a second environment instance, error 0.0. Can and Square have no construction-time random model parameters, so their base results stand. Reported by the agent: 49 generator and environment tests pass.
- Decode benchmark on GPU 3 (81 s): 8 to 200 times the CPU rate at batch 64 and above, 88 MiB peak, CPU/GPU difference at most 7e-5. At small batches simulation time dominates.
- Generator settings locked (D-018). Started: source probes and reward registry; mean-shift PPO learner.
- Maths core: my own run of tests/transforms and tests/geometry gives 76 passed in 137 s. Results confirmed by derivation and Monte Carlo: strict separation (linear energy 0, single-layer map up to 2/pi), the parity limitation in two dimensions, and stationarity of the identity start for advantages without a linear part (D-019). Full Experiment A runs are still in progress.

## Gate status

| Gate (RESEARCH_PLAN.md) | Date window | Status |
|---|---|---|
| SCH-01 / 72-hour kill test | Dec 12-14 | not started |
| SCH-02 | Dec 15-20 | not started |
| SCH-03 | Dec 21-27 | not started |
| SCH-04 | Dec 28-Jan 3 | not started |
| SCH-05 | Jan 4-10 | not started |
| SCH-06 | Jan 11-13 | not started |
| SCH-07 | Jan 14-22 | not started |

## Next actions

1. Stage S0 (CPU, no GPU): start the literature check (LIT-01..03) and record date, URL, overlap and keep/drop per source. Verify the PSS and LARBRID facts quoted in the PDF (Ambiguity A-16).
2. (Done: D-004 to D-013) Record decisions for the open ambiguities that block early work, at least A-01 (shared U), A-02 (state input to the primary angle MLP), A-06 (evaluation steps in budget), A-07/A-08 (checkpoint and target counts), A-11 (state counts per split) in DECISIONS.md.
3. Stage S1 (CPU): scaffold the repository layout from p.12, the run-manifest schema, the reward registry with the test-ID access guard (ISO-01), and a pinned environment after the first reproducible run.
4. Stage S2 (CPU): implement Experiment A, the 2D contextual bandit with the closed-form twist gradient for kappa in {0, 0.5, 1, 2, 4} (KILL-D1).
5. Inspect the DSRL and DPPO Robomimic checkpoints in `external/` and under `/ICONAS/users/rishabh/reframe/checkpoints`; verify H, da, D, sampler steps and normalizers against D-003 before any GPU use.
6. Before any GPU job: re-check that at least one GPU is completely idle and set `CUDA_VISIBLE_DEVICES` explicitly (D-002).
7. Deadline reminder: the 72-hour kill-test decision is due by Dec 14 ("Kill or narrow by day 3").
