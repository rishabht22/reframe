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

- Experiment A finished with separate angle networks. The D=28 part will be rerun with shared networks (D-025). The theory results were rechecked numerically.
- PPO learning checks on Can, plain success: three seeds of 100,000 steps went from 21/50, 19/50 and 23/50 to 59/100, 60/100 and 70/100. One 500,000-step run reached 80/100.
- Source-probe pilot (64 fit states, 16 draws): inconclusive. One extension was registered (D-023) and its simulation finished at 11:01: 320 states without errors.
- The labels ignored the success criterion and the learner used 4 of 7 reward weights. Both were found before the extension and fixed (D-022).
- Repeated noise draws from 32-bit seeding: effect negligible, seeding version 2 written for new runs (D-029).
- Map training fails on synthetic data with a random layout: no setting reached a go at a 30% ideal gain (D-030). The frozen basis misses the planted nonlinear directions. Two basis-adapted forms are the last change that will be tried (D-031).
- Signal check on real fit and validation states: linear energy clearly above zero, second-order energy not established (D-031).
- Running: capacity fits for the two adapted forms on GPU 2; RL pilot of the linear baselines on CPU (D-032), with predictions committed before training.
- Two estimates of the reward-linear basis disagreed on validation states (0.054 against 0.026). Causes: different normalizations and the noise of a single A/B split. The comparator rule is fixed in D-033. The PSS-style basis is about as strong as the reward-linear one.
- The final-analysis code was reviewed and corrected: PSS-style basis added as a candidate comparator, sensitivity analyses recomputed, and a no-go is reported as inconclusive if the synthetic gate failed.
- The test states of the extension are sealed. No verdict exists.
- Linear-baseline pilot finished (9 runs): random bases learned more slowly than reward-linear and PSS-style in all three seeds; the two informed bases are not separated. Full mean spent more KL per update, so it is not comparable yet (D-035).
- The fitted advantage baseline left a large per-state offset. It is replaced by the mean over independent draws (D-034). With it, validation energy on the validation objectives is 0.037 [0.015, 0.066] for U_R and 0.043 [0.018, 0.079] for PSS-style.
- The sequential map form stays below a 15% gain in U_R even without noise and is dropped. The parallel form is still to be tested.
- The chain of select, freeze and test was rehearsed on fit states only. It must be rehearsed again after D-034.
- 13:08: GPU 2 and GPU 3 are both in use by others. The synthetic gate study moves to the CPU and has priority there. The KL-matched RL check waits.
- 15:01 to 17:06: tuning evaluated and power study run. The synthetic gate failed: 2/20, 2/20 and 1/20 go at a 30% ideal gain, 0/100 false go.
- 17:36: methods frozen and the test states opened once. The trained map has a gain of -9.7% [-22.0%, 4.9%] over the PSS-style basis. No-go for this map, reported as inconclusive about nonlinear maps (docs/results/gonogo_result.md).
- The project narrows to the sufficiency of linear steering (D-037).
- 20:05: matched-KL RL on Can, 15 runs. The trained map was within 0.001 AUC of PSS-style in seed 10 and trailed in seeds 11 and 12. Random was below both informed bases in every seed (D-038).
- Next: the same linear question on can_dppo_e8000 and on Square (D-038). The fit-failure study runs overnight.

### 2026-12-12 (agent handoff)

- Codex took over from Claude Code on `main` at `f14271d`. The D-037 narrowing and the D-038 predictions remain the basis for the next runs.

### 2026-12-13

- First fast suite under the sandbox had 215 passes and 6 failures or errors due to the Numba cache path. With `NUMBA_CACHE_DIR=/tmp/reframe-numba-cache`, the same suite passed all 221 tests. The simulator, experiment and generator suite passed all 80 tests.
- Recomputed the 15 D-038 AUCs from raw records. The trained map minus PSS-style was +0.000682, −0.038184 and −0.086628 in seed order. Random trailed both informed bases in every seed and exceeded the trained map by 0.000829 in seed 12.
- The frozen `67c1f99` worktree reproduced the Can e5000 point estimates from the single read's saved arrays. That run's test split stayed closed.
- The fit-only `REHEARSAL_can_e8000_linear_v1` passed select, freeze, both NumPy audits, and the refusal checks. The independent RL audit reconciled a 24-run fixture with exact AUCs.
- Can e8000 selection used 128 fit and 64 validation states. PSS-style won 0.04822 to 0.04636. The selection and all basis files passed audit, and `freeze.json` was written at 00:13:53 PST at `0693b88`. The follow-up job waits for the completed probe, then performs the single test read, the saved-array audit, and the identity gate and matched-KL RL. It logs to `runs/generality/can_e8000/after_probe.log` on the NAS.
- Square v2 base collection and fit-only calibration are queued after the Can RL driver releases its CPU workers. The calibration requires an independent fit-only audit before the registry update and the full Square probe.
- The official ICML 2027 style is in use. The anonymous theory draft builds with the proof appendix and AI disclosure. The result sections depend on the D-037 decision.

### 2026-12-13 (third agent)

- Grok (Grok 4.7 in Cursor) joined as the third coding agent, in addition to Claude Code and Codex. Recorded in `AGENTS.md`. The goal, the PDF, and the rules in the handoff are unchanged.
- Scanned the git repo and `/ICONAS/users/rishabh/reframe` for Vera or a facial-robot project. None is in either tree. Nothing was removed. The other projects on this account stay outside this repo.

### 2026-12-13 (persistent goal, late)

- Can e8000 test split opened once at 23:29 PST. Primary success energies: PSS-style 0.0291 [0.0183, 0.0419], reward-linear 0.0250 [0.0148, 0.0374], all 28 directions 0.0331 [0.0219, 0.0463]. Random frames 0.0086 to 0.0123. Recomputation from the saved arrays matched to `2.8e-8`. Details in `docs/results/linear_generality_probe.md`.
- Identity gate for seeds 20, 21, and 22 passed (start success 40/50, 38/50, 36/50). Matched-KL training started at 23:35 PST, driver pid 2413396, no GPU.
- Fit-failure inventory is complete (396 + 45). The registered reading is in `docs/results/fit_failure_result.md`. At the real noisy budget the fitted share of the ideal gain collapses, including from a good start and in the true subspace. Noiseless data with 8× states does not. No setting meets the 80% half-ideal rule.
- GPU 2 was occupied by another lab user. No REFRAME GPU job was started. D-040 records the two-GPU cap and the missing Slack notice.
- `GOAL.md` is the continuation checklist.

### 2026-12-14

- Can e8000 matched-KL finished at 00:43 PST (`all done`, 12/12 `done.json`). Mean AUC: full mean 0.7681, PSS-style 0.7667, reward-linear 0.7573, random 0.7639. Identity held. Prediction 3 missed: random is below both informed bases only on seed 20. Start-to-final gains are mostly near zero. Recorded as D-039 and in `docs/results/linear_generality.md`.
- Square base stage started at 00:43 PST (`ext_square_td100_e3000_v2`, `--stage base`, 4 workers, nice 10, no GPU). Calibration from fit episodes is next, before any branching.
- Square base stage finished at 00:50 PST (560 episodes, selection 128/64/128, no branched states). Fit-only calibration: align weight 0.0601444534084896, deadline 215. Registry digest `cd93caa05df55873f96ec58ca647daa335e863982422a6bf568069f095a2bcbf`. Reward tests passed. A worktree of `67c1f99` still reproduces the Can e5000 freeze audit. Branching resumed at 00:56 PST, pid 1426010.
- 02:20 PST: D-041 registers a new phase. The D-037 gain of −9.7% is unchanged. P2-A is specified in `configs/phase2/p2a_controlled_v1.json` and has not been run. Square branching was at 33/320 states at 02:13 PST.
- 02:30 PST: P2-A finished. 14/15 checks passed. C14 missed: product-reward stochastic step mean 9.619 against the predicted 4.514. Reading in `docs/results/p2a_controlled.md`. The ridge addendum is registered and not run.
- 02:40 PST: ridge addendum passed 4/4. Best linear axis on the sign reward finishes at 3.9997 against the step map's 5.6569. On the product reward that axis finishes at 16. P2-B, learning that rotation, is registered and not run.
- 02:42 PST: P2-B on GPU 3 finished in 154 s. 4/5 checks. Update-5 return 0.606 beats the linear axis; update-40 return 3.286 does not. Noise sd 1 changes energy by 0.009. A 2000-step follow-up is registered and not run.
- 02:45 PST: the 2000-step fit passed 3/3. Mean energy 0.951, update-40 return 5.068, above the linear axis at 3.9997. A transfer run on new seeds is registered and not run.
- 02:48 PST: transfer on seeds 5–9 passed 2/2. Sign update-40 mean 5.129. Linear update-40 mean 0.368, against 5.657 for identity. The map is specific to the reward it was trained on.
- 11:19 PST: Square branching `ext_square_td100_e3000_v2` finished. 128 fit, 64 validation, 128 test states. Branch wall 37289 s, 16,639,806 low-level steps. Test energies are not read. Linear selection on fit and validation is next, then freeze.
- 14:03 PST: Square matched-KL finished, 12 runs, seeds 30–32. Audit passed. Mean AUC full 0.4975, PSS-style 0.4893, reward-linear 0.5043, random 0.4859. Predictions 1, 2, and 6 held. Predictions 3 and 5 missed. Every final Wilson interval contains the start rate. D-043 and `docs/results/NO_GO_REPORT.md`.
- 14:24 PST: closed-loop tracker `p2seq_track_v1` finished, 10/11. Feature step J40 −1.338 vs ridge −1.890. L40 missed: linear-plant gap 0.019 against a bar of 0.20. `docs/results/p2seq_track.md`.
- 16:55 PST: Experiment A shared-network rerun finished. Shared eight-direction paired gain +0.0034 ± 0.0576, interval covers zero. Disjoint −0.0370 ± 0.0400. All-28 readout of the shared map is +0.0678 ± 0.0491 over its own eight-direction readout. `docs/results/experiment_a.md`.
- 17:44 PST: `p2f_discover_v1` finished 8/8 on GPU 0. Source-only sign reflections recover the mixed-reward pair through D=28, including after a permutation. A dense rotation and a linear reward both stay on the identity. `docs/results/p2f_discover.md`.
- 17:49 PST: `p2f_sched16_audit_v1` finished 1/1 on GPU 1. All five seeds repeat the original returns exactly. Seed 70 mean displacement from the identity is 5.35 and the largest angle reaches π. `docs/results/p2f_sched16_audit.md`.
- 18:16 PST: `p2f_direction_v1b` finished 5/7 on GPU 0. A direction search recovers the mixed reward after a rotation at D=8 (mean 7.649). At D=16 and D=28 the means are 6.862 and 6.788, above the identity and below the bar of 7.0. Validation scores fall from about 0.90 to 0.61. `docs/results/p2f_direction.md`.
- 18:20 PST: `p2f_direction_v2b` finished 1/2 on GPU 0. Longer local search on fresh seeds reaches 7.496 at rotated D=16 and 6.965 at D=28. R28 misses 7.0 by 0.035. `docs/results/p2f_direction_v2.md`.
- 20:34 PST: `p2f_family_v1` finished 3/3 on GPU 0. Sign aligned 5.651, sign rotated 5.316, noise-4 rotated D=8 is 7.365. Product leads at update 5 and trails at update 40. `docs/results/p2f_family.md`.
- 20:34 PST: `p2f_validation_direction_v1` finished 0/1 on GPU 1. The 15% rule accepts every Can and Square validation column. The energies are about 1e-4. Test splits were not read. `docs/results/p2f_validation_direction.md`.

## Gate status

| Gate (RESEARCH_PLAN.md) | Date window | Status |
|---|---|---|
| SCH-01 / 72-hour kill test | Dec 12-14 | decided on Dec 12: go criteria not met, project narrowed (D-037) |
| SCH-02 | Dec 15-20 | not started |
| SCH-03 | Dec 21-27 | not started |
| SCH-04 | Dec 28-Jan 3 | not started |
| SCH-05 | Jan 4-10 | not started |
| SCH-06 | Jan 11-13 | not started |
| SCH-07 | Jan 14-22 | not started |

## Next actions

1. Square matched-KL is audited. Do not read its test split again. Do not add seeds to chase prediction 3.
2. The tracker is recorded. Do not edit `configs/phase2/p2seq_track_v1.json`.
3. Rerun the D = 28 part of Experiment A with shared networks when the CPU quota is free.
4. Continue the phase-2 hypotheses in `docs/phase2/HYPOTHESES.md`. Keep the historical no-go result in the manuscript.
5. Finish the ICML manuscript from the artifacts.
