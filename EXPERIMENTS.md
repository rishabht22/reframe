# REFRAME Experiments: Run Status Table and Planned-Run Matrix

The PDF (p.17) requires: "Save an explicit run status table for all planned, completed, failed and excluded runs." (RUN-05) and (p.10) "Record every failed run." (STAT-03). No experiments have been run. No results are recorded here; none may be entered except from saved logs and manifests.

Status values: `planned`, `running`, `completed`, `failed`, `excluded`. Every `failed` and `excluded` run keeps its row with the reason in the Result column. Excluded objectives need the pre-fixed rule ID (FEA-02, FEA-05). The Result column holds a pointer to a saved summary or a short metric from the run's own logs, never a hand-typed number without a log path.

## Run status table

| Run ID | Experiment | Config | Commit | Seed | Checkpoint hash | Status | Artifact path | Result |
|---|---|---|---|---|---|---|---|---|

(No runs yet. Run IDs follow `<experiment>-<checkpoint>-<target>-<method>-s<seed>`, for example `C-can1-T1-reframe-s0`. Artifact paths are under `/ICONAS/users/rishabh/reframe/runs`.)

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
