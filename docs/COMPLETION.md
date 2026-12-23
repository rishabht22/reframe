# Evidence for the completion criteria

Section 21 of `REFRAME_REDESIGN.md`, checked on 2026-12-23.

| # | Criterion | Evidence |
|---|---|---|
| 1 | Research question established and justified | `RESEARCH_PLAN.md`, `DECISIONS.md` (R-001 onwards), introduction of the paper |
| 2 | Contribution checked against the literature | `docs/literature/REDESIGN_REVIEW.md`, three searches. The gap is modest and stated as such |
| 3 | Method fully implemented | `reframe/steer/` (phases, score, interfaces, learner, adaptation) |
| 4 | Tests pass | `tests/steer`, `tests/envs` and the older suites, last run listed in `PROGRESS.md` |
| 5 | Robotic manipulation experiments | 628 runs on Can and Square in robosuite with released diffusion policies, `EXPERIMENTS.md`, `results/` |
| 6 | Strong baselines | All phases, DSRL-style, PSS-style, random directions, action residual, less noise without learning, seven rules for choosing the phase. Fine-tuning of the policy weights was not run (limitations) |
| 7 | Independent data and protocols | Protocol committed before the first main run (9febffa). Pilots and tuning on other seeds. Sealed splits of the first project not opened |
| 8 | Uncertainty and independent seeds | Five replicates with their own rollouts, scores, training and evaluation seeds. 95% intervals in every figure and table |
| 9 | Ablations and failure analyses | Number of phases, directions, updates, data, separate actors, noise scale, parts of the actor, thresholds, position errors, motion of the gripper, where failures end, repaired and broken episodes |
| 10 | Resources and limitations | Cost section in the appendix, `results/cost.json`, limitations section |
| 11 | Numerical claims reproducible | `claim_manifest.json` with `scripts/check_claims.py` (30 of 30), two independent recomputations, rebuild from a fresh clone (`docs/REVIEW.md`) |
| 12 | Manuscript rewritten | `paper/`, nothing taken from the first manuscript |
| 13 | Limited mathematics | Five short equations in the main part, one derivation in the appendix |
| 14 | Robotics figures | Phases with simulator images, method drawing, gripper paths, single episodes with success and failure |
| 15 | Manuscript compiles | `make -C paper`, `paper/main.pdf`, 13 pages, no undefined references |
| 16 | Setup and experiment instructions | `README.md`, `environment/setup.sh` (tested in an empty workspace), `scripts/run_main.sh` |
| 17 | Skeptical review | `docs/REVIEW.md` |
| 18 | Resolvable issues addressed | `docs/REVIEW.md`. Open and out of reach here: real robot, image policies, outside reviewers |
