# Instructions for coding agents working in this repository

REFRAME studies how to adapt frozen, pretrained diffusion policies for robot manipulation. It was redesigned on
2026-12-22 (D-045).

## Read first, in this order

1. `REFRAME_REDESIGN.md`: the owner's binding specification. Never edit it.
2. `CONTINUE.md`: the current state and the next action. Update it whenever either changes.
3. `RESEARCH_PLAN.md`: the protocol. Then `DECISIONS.md` from D-045 on, `EXPERIMENTS.md` and `PROGRESS.md`.

`docs/legacy/`, `docs/phase2/`, `docs/handoff/`, `docs/results/` and D-001 to D-044 are the first phase: historical, not
binding, never edited. The lab-server and GPU rules in them do not apply here.

## Research rules

- Commit the design, prediction and pass rule of an experiment before running it. Report every run, including failures and
  missed predictions. Do not change a threshold after seeing a result, and do not add seeds to chase one.
- Development seeds and confirmatory seeds are disjoint (`RESEARCH_PLAN.md`, section 6). Confirmatory seeds are used only
  after the protocol is frozen.
- Never use the first phase's sealed test splits (`ext_can_e5000_v1`, `ext_can_e8000_v2`, `ext_square_td100_e3000_v2`).
- Every number in the manuscript traces to a committed file through `claim_manifest.json`. Tables and figures are generated
  by scripts. Never invent a result, a screenshot or a citation.
- Call a baseline by its paper's name only if it is a faithful implementation; otherwise "PSS-style", "DSRL-style".
- The owner is an undergraduate who must be able to explain all of it. Prefer the simpler method and plain wording.

## Working in the cloud container

- CPU only: 4 cores, 15 GB RAM, no GPU. Do not provision paid compute.
- Setup: `bash scripts/setup_cloud.sh`, then `python scripts/fetch_checkpoints.py`. Use `MUJOCO_GL=osmesa` and
  `OMP_NUM_THREADS=1`, and at most 4 simulator processes in total.
- The container is temporary. Large files go under `artifacts/` (git-ignored). Compact per-seed metrics, configurations and
  manifests go under `results/` and are committed as soon as a run ends.
- Jobs must be resumable. Never reuse a run directory. Fix root causes; do not loosen tests.
- Git: small, descriptive commits by explicit path, pushed to the branch the session was given. No force-push, no history
  rewriting, no pull request unless the owner asks. The repository is public: no secrets, checkpoints, datasets, e-mail
  addresses or names of other lab members.
