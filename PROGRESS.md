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
