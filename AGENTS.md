# Instructions for coding agents working in this repository

This repository is the REFRAME research project. It was started by Claude Code and is continued by other agents. Before doing
anything:

1. Read `docs/handoff/ORIGINAL_GOAL.md`: the owner's standing goal, verbatim, and later instructions. It is binding.
2. Read `docs/handoff/CODEX_HANDOFF.md`: state of the project, running jobs, next steps, and rules.
3. `REFRAME_Research_Proposal.pdf` is the binding specification. The tracking documents are `RESEARCH_PLAN.md`,
   `DECISIONS.md`, `PROGRESS.md` and `EXPERIMENTS.md`. Keep them current.

Rules (details in the handoff, section 2):
- Commit predictions and designs before running experiments; report every run, including failures and missed predictions.
- Sealed test splits are read once, after a freeze. Never read the test split of `ext_can_e5000_v1` again.
- No new nonlinear-map training on real data (D-037).
- CPU: 6-core quota; `nice -n 10`, `OMP_NUM_THREADS=1`, `CUDA_VISIBLE_DEVICES=""` for CPU jobs. GPU: only GPU 2 or 3, one job
  at a time in total, only via `scripts/run_gpu3.py`, after checking `nvidia-smi`.
- Large files on the NAS under `/ICONAS/users/rishabh/reframe/`; never in git or home.
- Python: `/home/rishabh/.conda/envs/reframe/bin/python` with `PYTHONPATH=/home/rishabh/reframe`.
- Git: commit by explicit path, small descriptive commits, push to `main`; never force-push, amend, rebase, reset or `git add -A`.
  The repo is public: no secrets, data, checkpoints, emails, or names of other lab members.
- Never reuse a run directory. Fix root causes; do not loosen tests.
