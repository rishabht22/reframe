# Progress

Facts only. Reasons are in `DECISIONS.md`, runs in `EXPERIMENTS.md`.

## 2026-12-22

- Adopted `REFRAME_REDESIGN.md`, archived the first project's documents in `docs/legacy/`.
- Literature check: `docs/literature/REDESIGN_REVIEW.md`.
- Fast simulator stepping (`reframe/envs/fast_osc.cpp`), fast learner and decoder (`reframe/steer/fastnet.cpp`), each tested against
  the original implementation.
- All ten released files downloaded and hash-checked (`scripts/fetch_checkpoints.py`).
- Phases, objectives, steering interfaces, decision share, residual baseline, resumable runs.
- Pilots 1 and 2 failed, causes found (R-006, R-007). Pilot 3 improves on the frozen policy.
- Pilots 3 to 6, D to I: learner and offline-first adaptation work on Can. On Square only steering the reach helped in the pilots.
- Steering score developed, found to be too noisy on Square, improved (R-012, R-013).
- Second literature search, comparison methods tuned (R-015), protocol registered before any main run (commit 9febffa).
- 15:46 UTC: main experiments started.
- 16:12 UTC: `environment/setup.sh` tested in an empty workspace (23 minutes, mostly downloads), simulator, decoder and learner tests pass there.
- Older test suite: 203 passed, 28 skipped (reference repositories or first-project data not present).

## 2026-12-23

- 23:50 UTC (22 December): single-phase stage and baselines finished, 190 runs without errors.
- 00:00 UTC: a control showed that 10,000 updates are too few for steering all phases (R-016). Registered stages paused, budget study first.
- Paper text for the finished stages, abstract, introduction and conclusion written around the corrected finding.
- 04:10 UTC: numerical failure in the first two runs with 160,000 updates found and fixed (`EXPERIMENTS.md`). Registered ablations started at 04:03 UTC.
- 04:58 UTC: registered ablations finished (50 runs). 05:37 UTC: registered runs with fewer source episodes finished (40 runs). Online stage started.
- 07:06 UTC: registered online stage finished (40 runs). Second policy started.
- 08:00 UTC: second policy finished (30 runs). All registered stages complete. Exploratory runs with larger update budgets started from commit c473d3f.
- 10:18 UTC: the new control with less noise and no actor changes the reading of Can (R-017). Follow-ups registered as exploratory before they ran.
- 14:02 UTC: all 278 exploratory training runs complete. 14:04 UTC: all evaluations of the noise control complete. Robustness evaluations started, the last experiment.
- 14:39 UTC: last evaluation finished, no run is left. Final results packed, cost measured on the idle machine, paper built.
- 14:48 UTC: tests: `tests/steer` 51 passed, `tests/envs` 28 passed and 1 skipped, generators, geometry, probes, rewards and scripts 113 passed and 21 skipped, examples, steering and
  transforms 141 passed and 5 skipped, experiments 31 passed and 1 skipped (together 364 passed, 28 skipped). 30 of 30 claims hold, second independent recomputation without a difference, rebuild from a fresh clone identical.
