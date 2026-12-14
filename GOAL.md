# Persistent goal

Active since 2026-12-13, 23:26 PST. This file is the continuation point after context compaction. The standing scientific directive remains `docs/handoff/ORIGINAL_GOAL.md`. The latest decisions in `DECISIONS.md` override outdated parts of the proposal. D-037 and D-038 are the current scientific frame.

## Objective

Finish REFRAME to the standard of an ICML main-conference submission. Establish what the evidence supports about latent steering of frozen generative robot policies. Do not force the dropped nonlinear-map claim to succeed.

## Completion criteria

- The narrowed question in D-037 is answered from audited evidence, or a documented no-go report is written because the evidence is inconsistent.
- Implementations used for that answer are tested. Mathematical claims that the manuscript keeps have been checked against the code and the derivations.
- Required experiments have finished: Can e5000 matched-KL (done), Can e8000 probe and matched-KL, Square probe and matched-KL, fit-failure study, Experiment A at D = 28 with shared angle networks.
- Results, uncertainty, and missed predictions are recorded from raw artifacts.
- The ICML manuscript and appendix are written from those artifacts, compiled, and limited to what the evidence supports.
- A skeptical review has been applied and either fixed or written into the limitations.
- Tracking documents match the repository and the NAS artifacts.

A running experiment, a skeleton paper, or a single finished checkpoint is not completion.

## Current milestone

Can e8000 linear probe and its 12 matched-KL runs are finished and audited (D-039). Informed 8-direction means match full steering; random was not slower, and success barely moved. The fit-failure study is summarized. Square base episodes are done and the fit-only calibration is in the registry. Square branching is running. The D-037 stop rule waits on the Square energy and the Square learning curves.

## Remaining tasks, in order

1. Can e8000 matched-KL is audited (D-039). Do not reopen those runs.
2. Square fit-only calibration is done and branching is running (pid 1426010). When it finishes, freeze, read the test split once, and run the 12 Square matched-KL runs.
3. Apply the pre-registered predictions in `docs/results/linear_generality.md` to the Square runs as well. D-039 already records Can e8000.
4. Keep the fit-failure reading in `docs/results/fit_failure_result.md` tied to the raw files. Do not feed any of it back into real-data maps (D-037).
5. Rerun Experiment A, D = 28, shared angle networks, tags `hd-shared-net-v1` and `hd-disjoint-net-v1`, after the heavy RL jobs.
6. Apply the D-037 stop rule. Write the bounded paper or `docs/results/NO_GO_REPORT.md`.
7. Update `RESEARCH_PLAN.md` row by row for the narrowed claim.
8. Finish the ICML manuscript from artifacts, compile it, and do the final audit.

## Immediate next action

Let the Square branching probe finish. Then audit the fit and validation selection, freeze, and read the test split once. Do not start Experiment A until the heavy Square RL releases the CPU quota.

## Active job

| Item | Value |
|---|---|
| Experiment | Square probe `ext_square_td100_e3000_v2`, branching after fit-only calibration |
| Process | `scripts/run_probe.py --resume`, pid 1426010 |
| Workers | 4 |
| Niceness | 10 |
| GPU | none (`CUDA_VISIBLE_DEVICES=""`) |
| Log | `/ICONAS/users/rishabh/reframe/logs/ext_square_td100_e3000_v2_branch.log` |
| Data | `/ICONAS/users/rishabh/reframe/data/probes/ext_square_td100_e3000_v2` |
| Started | 2026-12-14 00:56 PST |
| Calibration | align weight `0.0601444534084896`, deadline 215, from 160 fit episodes |
| Status | Branching fit, then validation, then test. Do not read the test split for energies until the freeze. |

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
- No new nonlinear map on real data (D-037).
- Python: `/home/rishabh/.conda/envs/reframe/bin/python` with `PYTHONPATH=/home/rishabh/reframe`.
- Commit by explicit path. The repository is public: no secrets, checkpoints, datasets, or names of other lab members.
