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
- 20:05: matched-KL RL on Can, 15 runs. The trained map was no faster than PSS-style in any seed, and random bases were slowest (D-038). Linear steering is sufficient on this policy, by energy and by RL.
- Next: the same linear question on can_dppo_e8000 and on Square (D-038). The fit-failure study runs overnight.

### 2026-12-12 (agent handoff)

- Codex took over from Claude Code on `main` at `f14271d`. The D-037 narrowing and the D-038 predictions remain the basis for the next runs.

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

1. Select and freeze the Can e8000 linear bases once fit and validation finish. Run matched-KL RL and open the sealed probe test once after the freeze.
2. Calibrate Square on fit episodes, then run its linear probe and matched-KL RL under D-038.
3. Audit the 24 generality runs and the fit-failure study from raw records. Rerun the D = 28 part of Experiment A with shared networks.
4. Apply the D-037 stop rule to the audited evidence. If the evidence fails the rule, write the no-go report.
5. Tighten the theory section.
