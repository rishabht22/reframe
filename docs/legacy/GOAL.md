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

The manuscript states the bounded result. A source-trained Gaussian-preserving map does not beat linear steering on Can, and Square success does not move. A pair rotation can change learnability when the reward requires it, including in closed loop if the target is beyond one linear slope. An untold schedule does not find that pair from D=16 up. No robot nonlinear run is justified by the schedule results. The compiled draft is `paper/build/reframe.pdf`.

## Remaining tasks, in order

1. Keep the Square and Can sealed splits closed. Do not add linear runs to chase the missed random-slower prediction.
2. The tracker is finished (10/11, L40 missed). Do not retune it.
3. Keep the fit-failure reading tied to its raw files. Use it to design the high-dimensional noisy fit, on new data.
4. Rerun Experiment A, D = 28, shared angle networks, when it does not collide with a heavy job.
5. Finish the manuscript from artifacts, including the negative historical results, the flat Square curves, and the tracker miss, and audit it.

## Immediate next action

Experiment A is recorded. Do not retune it. The next torch job uses an empty GPU under D-044. Recheck `nvidia-smi` before launch. GPU 4 was occupied at 15:55 PST.

## Active job

| Item | Value |
|---|---|
| Experiment | none |
| Experiment A | finished 16:55 PST. Shared eight-direction gain +0.003 ± 0.058. Disjoint −0.037 ± 0.040. |
| GPU rule | D-044. Empty GPUs only, at most two. CPU only when none are empty. |

## Mandatory resource constraints

These restate the 2026-12-13 server instruction and D-040. They bind every later session.

- At most two physical GPUs for the whole project.
- Before every new GPU launch, run `nvidia-smi`. Do not start on a GPU that already has another user's process. Low utilization is not availability.
- If a REFRAME job was started on an empty GPU and another user later joins that GPU, leave the REFRAME job running. Do not add further REFRAME work to that GPU.
- D-044, 2026-12-14 15:53 PST: if one or two GPUs are empty, run there. If none are empty, use CPU. No Slack note. Any empty index is allowed, through `scripts/run_gpu3.py` only. A GPU with another user's process is not empty. CPU jobs set `CUDA_VISIBLE_DEVICES=""`.
- No placeholder or dummy GPU processes. No Docker. No `sudo`. No system-wide changes.
- CPU quota is 6 cores (D-021): `nice -n 10` for main work, `nice -n 15` for background studies, one numerical thread. One heavy job at a time.
- Large artifacts stay on `/ICONAS/users/rishabh/reframe/`. Home directory stays at or below 200 GB.
- Do not stop, suspend, or modify another user's processes.
- Do not read `ext_can_e5000_v1` test states again. Do not read `ext_can_e8000_v2` test states again; use `runs/generality/can_e8000/result.test_arrays.npz`.
- Do not reopen sealed test splits. New nonlinear maps are allowed only under D-041, on new runs, never on `ext_can_e5000_v1` or `ext_can_e8000_v2` test states.
- Python: `/home/rishabh/.conda/envs/reframe/bin/python` with `PYTHONPATH=/home/rishabh/reframe`.
- Commit by explicit path. The repository is public: no secrets, checkpoints, datasets, or names of other lab members.
