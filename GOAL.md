# Persistent goal

Active since 2026-12-13, 23:26 PST. Updated 2026-12-14, 14:06 PST by D-043. This file is the continuation point after context compaction. The standing scientific directive is `docs/handoff/ORIGINAL_GOAL.md`. D-037 remains the historical go/no-go outcome. D-043 closes the linear generality stop rule. D-041 is the current phase. The extended window started 2026-12-14 02:48 PST (`docs/phase2/WINDOW.md`).

## Objective

Finish REFRAME to the standard of an ICML main-conference submission by investigating the original hypotheses H1–H7 in `docs/phase2/HYPOTHESES.md`. Do not regrade the completed go/no-go experiment. Do not force a positive result. A claim is kept only when its own evidence supports it.

## Completion criteria

- H1–H7 each have a recorded verdict: supported, partially supported, unsupported, or inconclusive, from evidence gathered under D-041. The D-037 go/no-go result stays in that record as a negative historical finding.
- The D-038 linear generality question is answered on Square as well as on the two Can checkpoints. D-043 records that answer.
- Implementations used for that answer are tested. Mathematical claims that the manuscript keeps have been checked against the code and the derivations.
- Required experiments have finished: Can e5000 matched-KL (done), Can e8000 probe and matched-KL, Square probe and matched-KL, fit-failure study, Experiment A at D = 28 with shared angle networks.
- Results, uncertainty, and missed predictions are recorded from raw artifacts.
- The ICML manuscript and appendix are written from those artifacts, compiled, and limited to what the evidence supports.
- A skeptical review has been applied and either fixed or written into the limitations.
- Tracking documents match the repository and the NAS artifacts.

A running experiment, a skeleton paper, or a single finished checkpoint is not completion.

## Current milestone

Square matched-KL finished at 14:03 PST and is audited (D-043). Informed 8-direction AUC matches full steering; the curves stay at the start rate; random is slower on one of three seeds. The linear study's p.15 outcome is `docs/results/NO_GO_REPORT.md`. Phase 2 bandit results stand (H1–H5 partial). The open scientific gap is a closed-loop task, then a high-dimensional noisy fit that matches the failed gate. No robot nonlinear run is registered. Experiment A at D = 28 is still planned.

## Remaining tasks, in order

1. Keep the Square and Can sealed splits closed. Do not add linear runs to chase the missed random-slower prediction.
2. Register and run a closed-loop sequential task (P2-C) whose predictions are committed before the learning curves. The plant must not be a single open-loop noise draw.
3. Keep the fit-failure reading tied to its raw files. Use it to design the high-dimensional noisy fit, on new data.
4. Rerun Experiment A, D = 28, shared angle networks, when it does not collide with a heavy job.
5. Finish the manuscript from artifacts, including the negative historical results and the flat Square curves, and audit it.

## Immediate next action

Register P2-C, the closed-loop tracker, before any of its learning curves are computed. CPU is free after the Square driver. Recheck `nvidia-smi` before any GPU launch. GPU 4 had another user's process at 14:06 PST.

## Active job

| Item | Value |
|---|---|
| Experiment | none running |
| Square RL | finished 14:03 PST, 12 runs, audit passed, D-043 |
| GPU | none held by REFRAME. Another user's process was on GPU 4 at 14:06 PST. Do not start there. GPU 2 was idle at that check; recheck before any launch. |
| Next | P2-C registration, then the run |

## Mandatory resource constraints

These restate the 2026-12-13 server instruction and D-040. They bind every later session.

- At most two physical GPUs for the whole project.
- Before every new GPU launch, run `nvidia-smi`. Do not start on a GPU that already has another user's process. Low utilization is not availability.
- If a REFRAME job was started on an empty GPU and another user later joins that GPU, leave the REFRAME job running. Do not add further REFRAME work to that GPU.
- GPU 2 was occupied by another lab user at 23:27 PST on 2026-12-13. The owner stated that every other GPU was unoccupied. Do not start work on GPU 2 while it is occupied.
- A message in Slack `#server` is required before REFRAME uses two GPUs. That message has not been sent. Until it has, use at most one GPU.
- `scripts/run_gpu3.py` still accepts only GPU 2 or GPU 3 and still takes one launcher lock. Do not bypass it. CPU jobs set `CUDA_VISIBLE_DEVICES=""`.
- No placeholder or dummy GPU processes. No Docker. No `sudo`. No system-wide changes.
- CPU quota is 6 cores (D-021): `nice -n 10` for main work, `nice -n 15` for background studies, one numerical thread. One heavy job at a time.
- Large artifacts stay on `/ICONAS/users/rishabh/reframe/`. Home directory stays at or below 200 GB.
- Do not stop, suspend, or modify another user's processes.
- Do not read `ext_can_e5000_v1` test states again. Do not read `ext_can_e8000_v2` test states again; use `runs/generality/can_e8000/result.test_arrays.npz`.
- Do not reopen sealed test splits. New nonlinear maps are allowed only under D-041, on new runs, never on `ext_can_e5000_v1` or `ext_can_e8000_v2` test states.
- Python: `/home/rishabh/.conda/envs/reframe/bin/python` with `PYTHONPATH=/home/rishabh/reframe`.
- Commit by explicit path. The repository is public: no secrets, checkpoints, datasets, or names of other lab members.
