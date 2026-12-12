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
