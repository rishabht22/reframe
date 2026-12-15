# REFRAME Experiments: Run Status Table and Planned-Run Matrix

The PDF (p.17) requires: "Save an explicit run status table for all planned, completed, failed and excluded runs." (RUN-05) and (p.10) "Record every failed run." (STAT-03). Rows are entered only from saved logs and manifests (base evaluations: `scripts/register_base_eval.py`).

Status values: `planned`, `running`, `completed`, `failed`, `excluded`. Every `failed` and `excluded` run keeps its row with the reason in the Result column. Excluded objectives need the pre-fixed rule ID (FEA-02, FEA-05). The Result column holds a pointer to a saved summary or a short metric from the run's own logs, never a hand-typed number without a log path.

## Run status table

| Run ID | Experiment | Config | Commit | Seed | Checkpoint hash | Status | Artifact path | Result |
|---|---|---|---|---|---|---|---|---|
| base-can_dppo_e5000_ddim10 | base evaluation | can_dppo_e5000_ddim10 | b3642d9 | 10000-10199 | 61851045e6b5 | completed | runs/base_eval/can_dppo_e5000_ddim10 | success 120/200 = 60.0% [53.1, 66.5]; sampler sensitivity only |
| base-can_dppo_e5000_ddim8 | base evaluation | can_dppo_e5000_ddim8 | 71047cb | 10000-10199 | 61851045e6b5 | completed | runs/base_eval/can_dppo_e5000_ddim8 | success 96/200 = 48.0% [41.2, 54.9] |
| base-can_dppo_e5000_ddim8_mj237 | base evaluation | can_dppo_e5000_ddim8_mj237 | 7bb1ccd | 10000-10199 | 61851045e6b5 | completed | runs/base_eval/can_dppo_e5000_ddim8_mj237 | success 96/200 = 48.0% [41.2, 54.9]; MuJoCo version control only |
| base-can_dppo_e5000_ddim8_model | base evaluation | can_dppo_e5000_ddim8_model | 3b06d39 | 10000-10199 | 61851045e6b5 | completed | runs/base_eval/can_dppo_e5000_ddim8_model | success 145/200 = 72.5% [65.9, 78.2]; non-EMA sensitivity only |
| base-can_dppo_e8000_ddim10 | base evaluation | can_dppo_e8000_ddim10 | 7bb1ccd | 10000-10199 | f2960563eb82 | completed | runs/base_eval/can_dppo_e8000_ddim10 | success 182/200 = 91.0% [86.2, 94.2]; sampler sensitivity only |
| base-can_dppo_e8000_ddim8 | base evaluation | can_dppo_e8000_ddim8 | 65ee22a | 10000-10199 | f2960563eb82 | completed | runs/base_eval/can_dppo_e8000_ddim8 | success 149/200 = 74.5% [68.0, 80.0] |
| base-lift_dppo_e5000_ddim8_v1_SUPERSEDED_randcube | base evaluation | lift_dppo_e5000_ddim8_v1_SUPERSEDED_randcube | de6bcdf | 10000-10099 | 019af475a958 | completed | runs/base_eval/lift_dppo_e5000_ddim8_v1_SUPERSEDED_randcube | success 75/100 = 75.0% [65.7, 82.5]; superseded: random cube size per worker, replaced by v2 |
| base-lift_dppo_e5000_ddim8_v2_fixedcube | base evaluation | lift_dppo_e5000_ddim8_v2_fixedcube | 79082ca | 10000-10099 | 019af475a958 | completed | runs/base_eval/lift_dppo_e5000_ddim8_v2_fixedcube | success 79/100 = 79.0% [70.0, 85.8] |
| base-lift_dppo_e8000_ddim8_v1_SUPERSEDED_randcube | base evaluation | lift_dppo_e8000_ddim8_v1_SUPERSEDED_randcube | de6bcdf | 10000-10099 | 5feb20188cdb | completed | runs/base_eval/lift_dppo_e8000_ddim8_v1_SUPERSEDED_randcube | success 96/100 = 96.0% [90.2, 98.4]; superseded: random cube size per worker, replaced by v2 |
| base-lift_dppo_e8000_ddim8_v2_fixedcube | base evaluation | lift_dppo_e8000_ddim8_v2_fixedcube | c21659d | 10000-10099 | 5feb20188cdb | completed | runs/base_eval/lift_dppo_e8000_ddim8_v2_fixedcube | success 97/100 = 97.0% [91.5, 99.0]; excluded from adaptation: ceiling (D-018) |
| base-square_dppo_td20_e8000_ddim10 | base evaluation | square_dppo_td20_e8000_ddim10 | ab098a7 | 10000-10199 | 368ce5872948 | completed | runs/base_eval/square_dppo_td20_e8000_ddim10 | success 79/200 = 39.5% [33.0, 46.4]; sampler sensitivity only |
| base-square_dppo_td20_e8000_ddim8 | base evaluation | square_dppo_td20_e8000_ddim8 | 7164a58 | 10000-10199 | 368ce5872948 | completed | runs/base_eval/square_dppo_td20_e8000_ddim8 | success 76/200 = 38.0% [31.6, 44.9] |
| base-square_dsrl_td100_e3000_ddim10 | base evaluation | square_dsrl_td100_e3000_ddim10 | a2ab570 | 10000-10199 | e4b391aedc33 | completed | runs/base_eval/square_dsrl_td100_e3000_ddim10 | success 106/200 = 53.0% [46.1, 59.8]; sampler sensitivity only |
| base-square_dsrl_td100_e3000_ddim8 | base evaluation | square_dsrl_td100_e3000_ddim8 | 079f459 | 10000-10199 | e4b391aedc33 | completed | runs/base_eval/square_dsrl_td100_e3000_ddim8 | success 97/200 = 48.5% [41.7, 55.4] |
| bench-decode-gpu3 | decode benchmark | scripts/bench_decode.py | f24de7b | 0 | all six | completed | runs/bench_decode | CPU and GPU timings; max CPU/GPU difference 6.8e-5 |
| p2a-controlled-v1 | phase-2 controlled adaptation | configs/phase2/p2a_controlled_v1.json | 8ac662c | 0-4 | none (synthetic) | completed | runs/phase2/p2a_controlled_v1 | 14/15 checks passed; C14 missed (product step stochastic mean 9.619 vs 4.514); docs/results/p2a_controlled.md |
| p2a-ridge-v1 | best 1D linear axis addendum | configs/phase2/p2a_ridge_v1.json | d2f26d5 | 0-4 | none (synthetic) | completed | runs/phase2/p2a_ridge_v1 | 4/4 checks passed; sign J40 3.9997 vs step 5.6569; product J40 16; docs/results/p2a_ridge.md |
| p2b-learn-v1 | learn the sign-reward rotation | configs/phase2/p2b_learn_v1.json | 8ee7b49 | 0-4 | none (synthetic) | completed | runs/phase2/p2b_learn_v1 | 4/5 checks; S3 missed, J40 mean 3.286 vs bar 4.2; docs/results/p2b_learn.md |
| p2b-learn-v2 | longer sign-reward fit | configs/phase2/p2b_learn_v2.json | 72855bc | 0-4 | none (synthetic) | completed | runs/phase2/p2b_learn_v2 | 3/3 checks; energy 0.951, J40 5.068 vs linear axis 3.9997; docs/results/p2b_learn_v2.md |
| p2b-transfer-v1 | sign-trained map on a linear reward | configs/phase2/p2b_transfer_v1.json | 5e3ae26 | 5-9 | none (synthetic) | completed | runs/phase2/p2b_transfer_v1 | 2/2 checks; sign J40 5.129; linear J40 0.368 vs identity 5.657; docs/results/p2b_transfer.md |
| p2b-sibling-v1 | sign-trained map on the sibling sign reward | configs/phase2/p2b_sibling_v1.json | 3a4fe6c | 10-14 | none (synthetic) | completed | runs/phase2/p2b_sibling_v1 | 3/3 checks; sibling J40 5.169, energy 0.950; docs/results/p2b_sibling.md |
| p2b-noise-v1 | sign-reward fit under advantage noise | configs/phase2/p2b_noise_v1.json | 421eed3 | 15-19 | none (synthetic) | completed | runs/phase2/p2b_noise_v1 | 3/3 checks; sd 8 J40 4.779, energy 0.902; docs/results/p2b_noise.md |
| p2b-batch-v1 | sign-reward fit across batch sizes | configs/phase2/p2b_batch_v1.json | fc2d843 | 20-24 | none (synthetic) | completed | runs/phase2/p2b_batch_v1 | K4096 passed, J40 4.844; batch 64 J40 2.629; docs/results/p2b_batch.md |
| p2c-readout-v1 | tanh readout of a preserved latent | configs/phase2/p2c_readout_v1.json | fc2d843 | 25-29 | none (synthetic) | completed | runs/phase2/p2c_readout_v1 | 2/2 checks; energy 0.889, J5 0.399 vs step 0.408 and axis 0.114; docs/results/p2c_readout.md |
| p2d-layout-v1 | aligned pair versus default schedule in D=6 | configs/phase2/p2d_layout_v1.json | 8b5bc73 | 30-34 | none (synthetic) | completed | runs/phase2/p2d_layout_v1 | aligned J40 5.065; schedule J40 4.366, 5.217, 4.918, 0.834, 1.795; docs/results/p2d_layout.md |
| p2d-select-v1 | keep the schedule with the best source energy | configs/phase2/p2d_select_v1.json | c8bfc51 | 35-39 | none (synthetic) | completed | runs/phase2/p2d_select_v1 | selected seed 38, energy 0.965, J40 5.141; docs/results/p2d_select.md |
| p2d-select-b256-v1 | schedule selection at batch 256 | configs/phase2/p2d_select_b256_v1.json | 7e8739d | 40-44 | none (synthetic) | completed | runs/phase2/p2d_select_b256_v1 | selected seed 44, J40 4.235; seed 43 energy 0; docs/results/p2d_select_b256.md |
| p2seq-track-v1 | closed-loop leaky tracker, feature and linear plants | configs/phase2/p2seq_track_v1.json | 7dccd6e | 50-54 train, 60-64 oracle | none (synthetic) | completed | runs/phase2/p2seq_track_v1 | 10/11 checks. L40 missed (gap 0.019 vs bar 0.20). Feature step J40 −1.338 vs ridge −1.890. docs/results/p2seq_track.md |
| p2f-residual-v1 | mixed linear-plus-sign reward, residual rotation | configs/phase2/p2f_residual_v1.json | b423082 | 0-14 train, 20-24 oracle | none (synthetic) | completed | runs/phase2/p2f_residual_v1 | 8/8 on GPU 0. Residual J40 8.010 vs identity 5.672. Aligned learned 7.781. Selected schedule seed 6 at 7.842. docs/results/p2f_residual.md |
| p2f-budget-v1 | same residual on a fixed 128 by 256 pool | configs/phase2/p2f_budget_v1.json | 51f1c52 | 15-19 noiseless, 25-29 noise sd 1 | none (synthetic) | completed | runs/phase2/p2f_budget_v1 | 1/2 on GPU 0. Noiseless J40 7.748. Noisy J40 7.590, P1 missed the bar of 6.5. docs/results/p2f_budget.md |
| p2f-d28-v1 | residual and schedule at D=28, same noisy pool | configs/phase2/p2f_d28_v1.json | fc76aeb | 30-34 aligned, 35-39 schedule | none (synthetic) | completed | runs/phase2/p2f_d28_v1 | 2/2 on GPU 0. Aligned J40 7.675. Selected schedule seed 38 at 4.889, below the identity. docs/results/p2f_d28.md |
| p2f-d28-s8-v1 | D=28 aligned residual, noise sd 8 | configs/phase2/p2f_d28_s8_v1.json | 2e3cfa9 | 60-64 | none (synthetic) | completed | runs/phase2/p2f_d28_s8_v1 | 1/1 on GPU 0. Mean J40 6.657. Seed 60 is 6.480. docs/results/p2f_d28_s8.md |
| p2f-preserve-v1 | D=28 schedule with a linear-reward column | configs/phase2/p2f_preserve_v1.json | bd7b137 | 65-69 | none (synthetic) | completed | runs/phase2/p2f_preserve_v1 | 0/2 on GPU 0. Mean J40 4.246. Selected seed 68 at 4.044. docs/results/p2f_preserve.md |
| p2f-noise-v1 | aligned residual, fixed pool, noise sd 4 and 8 | configs/phase2/p2f_noise_v1.json | 3afc405 | 40-44 sd 4, 45-49 sd 8 | none (synthetic) | completed | runs/phase2/p2f_noise_v1 | 1/2 on GPU 1. sd 4 J40 7.378. sd 8 J40 6.610, N8 missed. docs/results/p2f_noise.md |
| p2f-noise16-v1 | aligned residual, fixed pool, noise sd 16 | configs/phase2/p2f_noise16_v1.json | bba544b | 50-54 | none (synthetic) | completed | runs/phase2/p2f_noise16_v1 | 1/1 on GPU 1. Mean J40 5.927. docs/results/p2f_noise16.md |
| p2f-sched8-v1 | untold schedule, D=8, fixed unit-noise pool | configs/phase2/p2f_sched8_v1.json | bd7b137 | 55-59 | none (synthetic) | completed | runs/phase2/p2f_sched8_v1 | 1/1 on GPU 1. Selected seed 59, J40 6.896. Other seeds 5.729, 3.632, 4.715, 4.345. docs/results/p2f_sched8.md |
| p2f-sched16-v1 | untold schedule, D=16, fixed unit-noise pool | configs/phase2/p2f_sched16_v1.json | c180017 | 70-74 | none (synthetic) | completed | runs/phase2/p2f_sched16_v1 | 1/1 on GPU 1. Selected seed 70, terminal return 5.657. Update 5 is 0.898 against 0.707 for the identity, and source energy is 0.862 against a population value of 1/2. The weights were not saved. docs/results/p2f_sched16.md |
| p2f-sched16-audit-v1 | retrains the D=16 schedule and saves displacement | configs/phase2/p2f_sched16_audit_v1.json | 981b255 | 70-74 | none (synthetic) | completed | runs/phase2/p2f_sched16_audit_v1 | 1/1 on GPU 1. Every return matches the original run. Seed 70 mean displacement 5.35, max angle π. docs/results/p2f_sched16_audit.md |
| p2f-discover-v1 | source-only sign-interaction reflections | configs/phase2/p2f_discover_v1.json | f2b136d | 100-104 | none (synthetic) | completed | runs/phase2/p2f_discover_v1 | 8/8 on GPU 0. Aligned and permuted mixed means are 7.977 to 7.992. Linear accepts no flip. Rotated accepts no flip and stays on the identity. docs/results/p2f_discover.md |
| p2f-direction-v1 | directional sign scan after an unknown rotation | configs/phase2/p2f_direction_v1.json | 60c9b49 | 110-114 | none (synthetic) | completed | runs/phase2/p2f_direction_v1b | 5/7 on GPU 0. The empty directory p2f_direction_v1 crashed before a row. Rotated means 7.649, 6.862, 6.788 at D=8, 16, 28. R16 and R28 missed 7.0. Linear accepts nothing. docs/results/p2f_direction.md |
| p2f-direction-v2 | longer local search on the rotated cells that missed | configs/phase2/p2f_direction_v2.json | e43db06 | 120-124 | none (synthetic) | completed | runs/phase2/p2f_direction_v2b | 1/2 on GPU 0. The empty directory p2f_direction_v2 crashed before a row. D=16 mean 7.496. D=28 mean 6.965, short of 7.0. docs/results/p2f_direction_v2.md |
| p2f-family-v1 | sign, product, and noise for the directional scan | configs/phase2/p2f_family_v1.json | 104e5bb | 130-134 | none (synthetic) | completed | runs/phase2/p2f_family_v1 | 3/3 on GPU 0. Sign aligned 5.651. Sign rotated 5.316. Noise-4 rotated D=8 is 7.365. Product leads at update 5 and trails at update 40. docs/results/p2f_family.md |
| p2f-validation-direction-v1 | sign scan on Can and Square validation advantages | configs/phase2/p2f_validation_direction_v1.json | 104e5bb | none | validation only | completed | runs/phase2/p2f_validation_direction_v1 | 0/1 on GPU 1. Every source and success column accepts. Energies are about 1e-4. Test splits were not read. docs/results/p2f_validation_direction.md |
| p2f-loop-v1 | closed-loop mixed thrust, target 1 | configs/phase2/p2f_loop_v1.json | ff2e657 | 80-84 oracle, 85-89 train | none (synthetic) | completed | runs/phase2/p2f_loop_v1 | 1/3 on GPU 1. Update-5 gap −0.001. Learned maps 0.031 behind identity. docs/results/p2f_loop.md |
| p2f-loop-far-v1 | closed-loop mixed thrust, target 20 | configs/phase2/p2f_loop_far_v1.json | 183e16e | 90-94 oracle, 95-99 train | none (synthetic) | completed | runs/phase2/p2f_loop_far_v1 | 4/5 on GPU 0. F0 missed by 0.30 on returns near −403. Residual leads by 59.2 at update 40. Learned maps lead by 51.5. docs/results/p2f_loop_far.md |

(The commit shown for the first base runs was read when the manifest was written, not at start. Run IDs follow `<experiment>-<checkpoint>-<target>-<method>-s<seed>`, for example `C-can1-T1-reframe-s0`. Artifact paths are under `/ICONAS/users/rishabh/reframe/runs`.)

## Planned-run matrix (empty; derived from pp. 10, 11 and 17)

All cells are blank until runs are registered in the status table above. Checkpoint, target and seed values are not yet fixed (see Ambiguities A-07, A-08, A-12 in RESEARCH_PLAN.md and DECISIONS.md). Registering a run means adding a row above with status `planned`.

### Methods (p.10, A.2 p.17)

| Method | Minimum causal suite (first six rows) | Pilot (Can, 1 seed each) | Full suite (Can/Square, >= 3 seeds per target) |
|---|---|---|---|
| Frozen base (no steering; evaluation only) | yes | n/a | |
| Identity, full mean (all D coordinates) | yes | | |
| Identity / random-k | yes | | |
| PSS-style linear-k | yes | | |
| Reward-linear-k | yes | | |
| REFRAME-k | yes | | |
| Natural-gradient / KL step (identity or reward-linear) | no; mandatory in toy study (Exp A) | | |
| Original DSRL/PSS (published SAC steering) | no; if reproducible | | |
| LARBRID | no; if reproducible (else labelled diagnostic critic, not LARBRID) | | |
| SAC secondary (bounded deterministic shifts) | no; only if PPO pipeline stable | | |
| DPPO (generator fine-tuning) | no; optional | | |

"Main trainable variants" for the Can pilot (p.17): full mean, random-k, PSS-style, reward-linear-k, REFRAME-k (five, each one seed).

### Experiments (p.11, p.17)

| Experiment | Scope | Planned runs | Registered |
|---|---|---|---|
| Toy test (Exp A) | 2D bandit, kappa in {0, 0.5, 1, 2, 4}; radial/quadratic zero-projection rewards; rotations vs natural-gradient | one run per kappa and estimator (closed form, score, finite difference), plus negative controls | 0 |
| Lift integration job | smoke test, first in run order | 1 | 0 |
| Exp B probes (naturally trained latent spaces) | unmodified Can and Square checkpoints; common stored native noise; delta in {0.002, 0.01, 0.05} | per checkpoint | 0 |
| Exp C pilot | Can, five trainable variants, 1 seed each | 5 | 0 |
| Exp C confirmation | Can and Square, three seeds minimum per condition and target (five preferred), budget 100,000 low-level steps per method/seed (initial) | methods x targets x seeds; initial planning figure 5 x 3 x 3 = 45 runs, 4.5M steps | 0 |
| Exp D ablation: k in {4, 8, D} | one primary task | 3 values x seeds | 0 |
| Exp D ablation: identity / random nonlinear / learned nonlinear | one primary task | 3 variants x seeds | 0 |
| Exp D ablation: one vs four rotation layers | one primary task | 2 variants x seeds | 0 |
| Exp D ablation: reward vs response objective | one primary task | 2 objectives x seeds | 0 |
| Exp D stretch: state-independent vs conditional map (with conditional linear baseline) | stretch | | 0 |
| Exp D stretch: source-task shuffle / held-out split | stretch | | 0 |
| Exp D stretch: stronger covariance / actor | stretch | | 0 |
| Optional: Push-T replication; flow-policy replication | optional; dropped first | | 0 |

### Confirmation matrix skeleton (per checkpoint; blank until targets and seeds are fixed)

| Method | Target 1 (seeds 1..3) | Target 2 (seeds 1..3) | Target 3 (seeds 1..3) |
|---|---|---|---|
| Identity, full mean | | | |
| Identity / random-k | | | |
| PSS-style linear-k | | | |
| Reward-linear-k | | | |
| REFRAME-k | | | |

Scheduling rule (p.17): methods round-robin so no method has systematically different hardware or start times; start the strongest baseline and REFRAME together; do not postpone the reward-linear control.

## Excluded objectives and runs

| Objective / run | Environment | Pre-fixed rule ID | Reason | Date |
|---|---|---|---|---|

(None yet. Exclusions must follow a rule fixed on pilot/validation objectives; confirmatory targets are never discarded because REFRAME loses.)

## Source-objective PPO checks (plain success; no map, no held-out objective)

These runs test the learner and the interaction budget. They compare no methods and are not evidence for REFRAME. Run directories are under `runs/adapt/` on the NAS.

| Run | Policy | Controller | Seed | Training steps | Success at start | Success at end | Status |
|---|---|---|---|---|---|---|---|
| RUN-01_lift_full_cpu | lift_dppo_e5000 | full mean | 0 | 24,397 | 35/50 | 38/50 | finished; pipeline check only |
| ppo_can_full_s0_100k | can_dppo_e5000 | full mean | 0 | 106,162 | 21/50 | 59/100, Wilson 95% [0.49, 0.68] | finished |
| ppo_can_full_s1_100k | can_dppo_e5000 | full mean | 1 | 106,204 | 19/50 | 60/100, Wilson 95% [0.50, 0.69] | finished |
| ppo_can_full_s2_100k | can_dppo_e5000 | full mean | 2 | 106,114 | 23/50 | 70/100, Wilson 95% [0.60, 0.78] | finished |
| ppo_can_full_s0_500k | can_dppo_e5000 | full mean | 0 | 505,167 | 21/50 | 80/100, Wilson 95% [0.71, 0.87] | finished; one seed |
| regress_can_full_s0 | can_dppo_e5000 | full mean | 0 | 2 updates | 21/50 | not applicable | finished; code check only |

All three Can seeds improve. On the 50 episode seeds shared by the first and last evaluation, failures that became successes against successes that became failures are 12/1, 14/0 and 17/2 (exact two-sided p = 0.003, 0.0001 and 0.0007). The 100,000-step budget therefore shows learning on this task but not saturation. One seed was run to 505,167 steps and reached 80/100. Its first 13 updates equal the 100,000-step run exactly. It had not clearly levelled off, so 100,000 steps covers a bit less than half of the gain seen by 500,000. The primary budget stays at 100,000 steps and measures early learning speed, not final performance. Full report: `docs/results/ppo_source_check.md`.

Notes on ppo_can_full_s0_100k:
- The starting evaluation and the final one share 50 episode seeds. On those, 12 failures became successes and 1 success became a failure (exact two-sided p = 0.003). This concerns one training seed and says nothing about variation between training seeds.
- The run ends at 106,162 steps because updates are made of whole rollouts of 2,048 decisions.
- Update KL was 0.011 to 0.016. The target is 0.01 and the early-stop threshold is 0.015, so the final step of an update can overshoot slightly.
- The run used the code before 382b67e. The regression run `regress_can_full_s0` repeats its first two updates with the new code: every logged training value, both evaluations and all 100 evaluation episodes are identical, timings aside. Seeds 0, 1 and 2 are therefore comparable.

## Experiment A (synthetic diagnostic)

Report: `docs/results/experiment_a.md`. Raw files: `runs/experiment_a/` on the NAS. Runs full-a, full-b, full-c, full-c-fine, hd-shared and hd-disjoint finished. full-main and full-highdim were stopped and are kept as incomplete.

- The twist gradient, the cubic limit, the 2/pi separation and the normal-score bound match an independent calculation (`docs/design/checks/theory_values.py`).
- Negative or inconclusive: at D = 28 and k = 8 the trained map does not significantly beat the reward-linear basis when source and held-out rewards share features (0.392 against 0.358, 3 seeds), and does not transfer when they do not (0.471 against 0.490).

## Source probe pilot: pilot_can_e5000_v1

Report: `docs/results/probe_pilot.md`. 64 fit and 64 validation states, 16 estimation and 8 normalizer draws, 704,274 low-level steps. The 64 selected test states were never simulated.

- Outcome: inconclusive. No basis has linear energy distinguishable from zero on validation states, and no trained map improved on its starting point.
- Component check on fit and validation states: the first chunk explains 10% of the variance of the full progress return and 13% for effort. Over its own four steps, the linear part is about 0.6 of the variance for progress, effort and path length.
- Next step: the single extension in D-023.

## Source probe extension: ext_can_e5000_v1 (D-023)

Simulation finished on 2026-12-12 at 11:01 after 5.3 hours, without errors. 128 fit, 64 validation and 128 test states, 288 draws each. Fit and validation files passed the integrity checks. Known issue: a small number of repeated noise vectors (D-029).

- Signal check on fit and validation states (D-030, D-031): linear energy 0.041 [0.028, 0.055] of the return variance for can_val_a, clearly above zero. Second-order energy 0.023 [-0.002, 0.047], not established. The best 8 second-order features do not carry over to validation states (0.003 [-0.003, 0.009]).
- Verdict (test states opened once, 2026-12-12, 17:36): no-go for the trained map, gain -9.7% [-22.0%, 4.9%] over the PSS-style basis. Reported as inconclusive about nonlinear maps, because the synthetic gate failed. See docs/results/gonogo_result.md.

## Linear baselines in RL, pilot (D-032): lin_can_{reward_linear,pss,random}_s{0,1,2}_100k

can_dppo_e5000, plain success (source objective), k = 8, 106,000 steps and 13 updates per run. All nine runs finished. The initial evaluation equals the full-mean run of the same seed in every episode. Recomputed from the raw records.

| Method | AUC to 100,000 steps, seeds 0, 1, 2 | Final successes of 100 | Mean KL per update |
|---|---|---|---|
| full mean (k = 28) | 0.511, 0.497, 0.567 | 59, 60, 70 | 0.014 |
| reward-linear | 0.477, 0.436, 0.572 | 57, 54, 57 | 0.008 |
| PSS-style | 0.508, 0.511, 0.549 | 62, 65, 60 | 0.008 |
| random | 0.407, 0.418, 0.477 | 51, 48, 46 | 0.008 |

- Outcome: random bases were slower than both informed bases in all three seeds. Reward-linear and PSS-style are not separated. No significance claim.
- Limitation: full mean spent almost twice the KL per update, so it is not comparable with the k = 8 methods here (D-035).
- Details and predictions: docs/results/linear_pilot.md

## Matched-KL RL on Can (D-035, D-037): kl_can_{full_mean,pss,reward_linear,random,trained_map}_s{10,11,12}_100k

can_dppo_e5000, plain success, 100,000 steps and 13 updates per run, KL target 0.01 per update (0.0100 to 0.0110 reached), seeding version 2. All 15 runs finished. The linear methods equal full mean in the initial evaluation, episode by episode. The trained map does so too when its noise is passed through the inverse map. Recomputed from the raw records.

- AUC means: reward-linear 0.585, PSS-style 0.558, full mean 0.546, trained map 0.516, random 0.468. Per seed in D-038.
- Outcome: the trained map was within 0.001 AUC of PSS-style in seed 10 and trailed in seeds 11 and 12 (+0.001, −0.038, −0.087). Random was below both informed bases in every seed. Three seeds support no significance claim.
- Details: docs/results/kl_matched_check.md

## D-038 linear generality and D-037 synthetic diagnostics

| Run or group | Design or config | Status | NAS path | Evidence or next gate |
|---|---|---|---|---|
| `ext_can_e8000_v1` | `linear_can_e8000.yaml` | superseded | `data/probes/ext_can_e8000_v1` | Interleaved order; stopped after six states (28b9787). |
| `ext_can_e8000_v2` | `linear_can_e8000_v2.yaml` | completed | `data/probes/ext_can_e8000_v2` | Test opened once on 2026-12-13. Energies in `docs/results/linear_generality_probe.md`. Do not read the test split again. |
| `REHEARSAL_can_e8000_linear_v1` | Can e8000 fit-derived rehearsal | completed | `runs/generality/REHEARSAL_can_e8000_linear_v1` | Freeze, single-read refusal path and independent audit passed. |
| Can e8000 matched-KL RL | seeds 20–22, four methods | completed | `runs/adapt/lg_can_e8000_*` | Finished 2026-12-14 00:43 PST. Audit in `docs/results/linear_generality.md`. D-039. |
| `ext_square_td100_e3000_v2` | `linear_square_td100_e3000_v2.yaml` | completed | `data/probes/ext_square_td100_e3000_v2` | Test opened once at 11:48 PST. Energies in `docs/results/linear_generality_probe.md`. Do not read the test split again. |
| Square e3000 matched-KL RL | seeds 30–32, four methods | completed | `runs/adapt/lg_square_e3000_*` | Finished 2026-12-14 14:03 PST. Audit in `docs/results/linear_generality.md`. D-043. |
| Fit-failure main pool | `fitfail_jobs.json`, 396 datasets | completed | `runs/fit_failure/raw` | Reading in `docs/results/fit_failure_result.md`. |
| Fit-failure a4 | `fitfail_jobs_a4.json`, 45 datasets | completed | `runs/fit_failure/raw_a4` | Feature correlations high on average; reward gains negative. |
| Experiment A shared-network rerun | D = 28, both feature splits, five seeds | completed | `runs/experiment_a/hd-{shared,disjoint}-net-v1` | Finished 16:55 PST. Eight-direction gain +0.003 ± 0.058 (shared) and −0.037 ± 0.040 (disjoint). docs/results/experiment_a.md. |
