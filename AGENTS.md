# Instructions for coding agents working in this repository

This repository is the REFRAME research project. Three coding agents work on it, under the same goal and the same rules.

## Agents

1. **Claude Code** started the project on 2026-12-12 (Opus coordinating Sonnet workers) and wrote the handoff.
2. **Codex** continued from that handoff on 2026-12-12, from `f14271d`.
3. **Grok** (Grok 4.7 in Cursor) joined on 2026-12-13, about 23:00 PST, as the third agent. The owner asked for this record.

## Before doing anything

1. Read `docs/handoff/ORIGINAL_GOAL.md`: the owner's standing goal, verbatim, and later instructions. It is binding.
2. Read `docs/handoff/CODEX_HANDOFF.md`: state of the project, running jobs, next steps, and rules.
3. `REFRAME_Research_Proposal.pdf` is the binding specification. The tracking documents are `RESEARCH_PLAN.md`,
   `DECISIONS.md`, `PROGRESS.md` and `EXPERIMENTS.md`. Keep them current.

Rules (details in the handoff, section 2):
- Commit predictions and designs before running experiments; report every run, including failures and missed predictions.
- Sealed test splits are read once, after a freeze. Never read the test split of `ext_can_e5000_v1` again.
- D-037 still closes the completed go/no-go study: do not retrain on its splits or reopen `ext_can_e5000_v1` or `ext_can_e8000_v2` test states. D-041 allows new nonlinear-map work only in the separate phase under `docs/phase2/`.
- CPU: 6-core quota; `nice -n 10`, `OMP_NUM_THREADS=1`, `CUDA_VISIBLE_DEVICES=""` for CPU jobs. GPU rules are in the next section
  and in D-040. Launches still go through `scripts/run_gpu3.py` after `nvidia-smi`. Do not bypass that launcher.
- Large files on the NAS under `/ICONAS/users/rishabh/reframe/`; never in git or home.
- Python: `/home/rishabh/.conda/envs/reframe/bin/python` with `PYTHONPATH=/home/rishabh/reframe`.
- Git: commit by explicit path, small descriptive commits, push to `main`; never force-push, amend, rebase, reset or `git add -A`.
  The repo is public: no secrets, data, checkpoints, emails, or names of other lab members.
- Never reuse a run directory. Fix root causes; do not loosen tests.

## ICON Lab server rules

Recorded 2026-12-13 from the owner's persistent-goal instruction. `GOAL.md` and D-040 carry the same rules. They apply to experiments, tests, debug jobs, subprocesses, and later sessions.

1. At most two physical GPUs for the whole project, not per script or per agent.
2. Before a GPU launch: `nvidia-smi`, process list, memory, and existing REFRAME jobs. Recheck immediately before the process starts. Set `CUDA_VISIBLE_DEVICES` to the chosen devices. CPU work sets `CUDA_VISIBLE_DEVICES=""`.
3. A GPU with another user's process is occupied. Low utilization does not make it free. Do not start there.
4. If REFRAME started on an empty GPU and another user later joins it, the existing REFRAME job may finish. Do not add more REFRAME work to that GPU.
5. On 2026-12-13 at 23:27 PST the owner stated that every GPU except GPU 2 was available. GPU 2 had another lab user's process. Do not start on GPU 2 while it is occupied.
6. Slack `#server` must be notified before REFRAME uses two GPUs. That message has not been sent. Until it has, use at most one GPU. Do not claim the message was sent.
7. Do not reserve a GPU with a dummy process. Do not use Docker. Do not use `sudo` or change system packages, drivers, or shared environments.
8. Large files go on `/ICONAS/users/rishabh/reframe/`. Keep the home directory at or below 200 GB. Do not delete other users' files or finished experiment results.
9. One heavy CPU job at a time, within the 6-core quota. `OMP_NUM_THREADS=1` unless a measured workload needs more. Do not use broad `kill` commands.
10. The launcher must refuse a GPU it cannot prove is free, and it must refuse a launch that would put REFRAME on a third GPU. `scripts/run_gpu3.py` is still the only launcher and still allows only GPU 2 or 3 with one lock. Extend it before using any other device. Do not start a GPU job outside it.
