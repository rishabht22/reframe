# Persistent goal

Active since 2026-12-13, 23:26 PST. Updated 2026-12-14, 02:20 PST by D-041. This file is the continuation point after context compaction. The standing scientific directive is `docs/handoff/ORIGINAL_GOAL.md`. D-037 remains the historical go/no-go outcome. D-041 is the current phase.

## Objective

Finish REFRAME to the standard of an ICML main-conference submission by investigating the original hypotheses H1–H7 in `docs/phase2/HYPOTHESES.md`. Do not regrade the completed go/no-go experiment. Do not force a positive result. A claim is kept only when its own evidence supports it.

## Completion criteria

- H1–H7 each have a recorded verdict: supported, partially supported, unsupported, or inconclusive, from evidence gathered under D-041. The D-037 go/no-go result stays in that record as a negative historical finding.
- The D-038 linear generality question is answered on Square as well as on the two Can checkpoints, or the missing piece is stated.
- Implementations used for that answer are tested. Mathematical claims that the manuscript keeps have been checked against the code and the derivations.
- Required experiments have finished: Can e5000 matched-KL (done), Can e8000 probe and matched-KL, Square probe and matched-KL, fit-failure study, Experiment A at D = 28 with shared angle networks.
- Results, uncertainty, and missed predictions are recorded from raw artifacts.
- The ICML manuscript and appendix are written from those artifacts, compiled, and limited to what the evidence supports.
- A skeptical review has been applied and either fixed or written into the limitations.
- Tracking documents match the repository and the NAS artifacts.

A running experiment, a skeleton paper, or a single finished checkpoint is not completion.

## Current milestone

Can e8000 linear probe and its 12 matched-KL runs are finished and audited (D-039). Square branching is the active heavy job. Phase 2 is open (D-041). P2-A, the controlled mean-shift example, is registered and not yet run. The historical nonlinear map remains a negative result.

## Remaining tasks, in order

1. Leave Square branching running. When it finishes, freeze, read the test split once, and run the 12 Square matched-KL runs under D-038. Do not retarget that probe.
2. Run P2-A from the committed config. Record every check, including misses. Do not edit the config afterward.
3. If P2-A's closed forms hold, use the curves as the controlled example and move to a pre-registered test of whether a map can be learned under noise (H4). Robot nonlinear runs wait on that gate.
4. Keep the fit-failure reading tied to its raw files. It explains the old learner. It is not a license to change the old real-data result.
5. Rerun Experiment A, D = 28, shared angle networks, after the heavy RL jobs.
6. Finish the manuscript from artifacts, including the negative historical results, and audit it.

## Immediate next action

Run the P2-A unit tests, commit the registration, then run `scripts/run_controlled_adapt.py` at nice 15 on one thread. Do not start a second heavy CPU job while Square branching holds the quota.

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
| Parallel light job | P2-A, one thread, nice 15, no robot data, only after its predictions are committed |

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
