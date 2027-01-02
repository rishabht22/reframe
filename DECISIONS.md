# REFRAME Decisions and Deviations

Every choice that is not fixed by `REFRAME_Research_Proposal.pdf`, and every departure from it, is recorded here before the affected work starts. A decision that resolves an entry in RESEARCH_PLAN.md section 14 (Ambiguities) cites its A-number. A deviation changes or drops something the PDF requires and must say so explicitly; it never edits RESEARCH_PLAN.md rows (mark the row `dropped (D-nnn)` instead).

## Template (copy for each new entry)

```
### D-nnn: short title
- Date: YYYY-MM-DD
- Decision:
- PDF reference: page / section / requirement ID(s) (or "none: operational")
- Reason:
- Consequences:
- Deviation from the PDF: yes / no (if yes, state exactly which requirement is changed)
- Status: proposed / active / superseded by D-nnn
```

## Index

| ID | Date | Title | Deviation | Status |
|---|---|---|---|---|
| D-001 | 2026-12-12 | Large artifacts under /ICONAS | no | active |
| D-002 | 2026-12-12 | GPU usage policy | no | active |
| D-003 | 2026-12-12 | Initial checkpoint candidates | no | verified, superseded by D-018 |
| D-004 | 2026-12-12 | Which methods share the basis U | no | active |
| D-005 | 2026-12-12 | Primary map takes no observation input | no | active |
| D-006 | 2026-12-12 | Interaction accounting | no | active |
| D-007 | 2026-12-12 | Checkpoints and target objectives | no | active |
| D-008 | 2026-12-12 | Probe size and state splits | no | active |
| D-009 | 2026-12-12 | Operational go/no-go definitions | no | active |
| D-010 | 2026-12-12 | Evidence required for RQ4 | no (stricter) | active |
| D-011 | 2026-12-12 | Seeds and random streams | no | active |
| D-012 | 2026-12-12 | Order of external baselines and PPO stability test | no | active |
| D-013 | 2026-12-12 | Dates | no | active |
| D-014 | 2026-12-12 | GPU 3 only, one job at a time | no | active (replaces the GPU selection rule in D-002) |
| D-015 | 2026-12-12 | Do not start GPU jobs beside another user's job | no | active (tightens D-014) |
| D-016 | 2026-12-12 | Claims narrowed after the novelty review | no | active |
| D-017 | 2026-12-12 | Controls added by the novelty review | no (additional controls) | active |
| D-018 | 2026-12-12 | Frozen generator settings locked | no | active (verifies and replaces D-003) |
| D-019 | 2026-12-12 | Map initialization and the headroom bound | no (one added variant) | active |
| D-020 | 2026-12-12 | Reward registry: span problem and added objectives | no | active |
| D-021 | 2026-12-12 | CPU quota of 6 cores and scheduling | no | active |
| D-022 | 2026-12-12 | Success criteria must reach the labels; offline and online rewards must agree | no | active |
| D-023 | 2026-12-12 | The one validation extension: more draws per state, design fixed in advance | no | active |
| D-024 | 2026-12-12 | Amendment to D-023: a failed fit is not a no-go; tune map training before real data | no | active |
| D-025 | 2026-12-12 | Angle networks must be shared across pairs, as the PDF specifies | corrects one | active |
| D-026 | 2026-12-12 | Disclosure: progress check read metadata of nine sealed test states | no | active |
| D-027 | 2026-12-12 | GPU 2 allowed as well as GPU 3 | no | active |
| D-028 | 2026-12-12 | Power study: planted structure must not be aligned with the fitted map | no | active |
| D-029 | 2026-12-12 | Repeated noise draws caused by 32-bit seeding | no | active |
| D-030 | 2026-12-12 | Frozen basis limits the map; signal check on fit and validation data; correction to D-024 | no | active |
| D-031 | 2026-12-12 | Signal check result; one last bounded change to the map, then the verdict | no | active |
| D-032 | 2026-12-12 | Pilot of the linear baselines in RL on the source objective | no | active |
| D-033 | 2026-12-12 | Linear comparator and normalization of the energy | no | active |
| D-034 | 2026-12-12 | Per-state correction of the advantage baseline | yes, small | active |
| D-035 | 2026-12-12 | Result of the linear pilot; match the KL spent per update, not only its cap | no | active |
| D-036 | 2026-12-12 | Freeze for the go/no-go test, and how each outcome is read | no | active |
| D-037 | 2026-12-12 | Go criteria not met: the project narrows; question and plan | no | active |
| D-038 | 2026-12-12 | Matched-KL RL result on Can, and the generality check on two more policies | no | active |
| D-039 | 2026-12-14 | Can e8000 matched-KL result; random was not slower | no | active |
| D-040 | 2026-12-13 | ICON Lab GPU cap, occupancy, and Slack notice | no | active |
| D-041 | 2026-12-14 | New phase: nonlinear questions reopened; D-037 outcome unchanged | yes | active |
| D-042 | 2026-12-14 | Pack environment reset indices after a SeedSequence collision | yes, small | active |
| D-043 | 2026-12-14 | Square matched-KL result; linear generality stop rule closes | no | active |
| D-044 | 2026-12-14 | Empty GPUs, up to two; no Slack gate | yes | active |

## Entries

### D-001: Large artifacts live under /ICONAS/users/rishabh/reframe
- Date: 2026-12-12
- Decision: Large artifacts (checkpoints, datasets, source trajectories, replay buffers, logs, caches, run outputs, external reference repositories) are stored under `/ICONAS/users/rishabh/reframe` (subdirectories currently: cache, checkpoints, data, external, logs, runs). The repository holds code, configs, manifests and small summaries. The in-repo `artifacts/` path from the PDF layout is gitignored and may be a symlink into the /ICONAS tree.
- PDF reference: p.12 section 11 ("Store large replay buffers outside the repository and save reproducible manifests"; layout lists `artifacts/` as gitignored); MAN-03, SW-03.
- Reason: keeps the repository small and satisfies the PDF rule on replay buffers; compatible with the layout.
- Consequences: manifests must record absolute paths and SHA-256 hashes so runs are reproducible from the repository plus the /ICONAS tree. Resolves Ambiguity A-18.
- Deviation from the PDF: no.
- Status: active

### D-002: GPU usage policy
- Date: 2026-12-12
- Decision: Use at most two GPUs in total, and only GPUs that are completely idle at launch (no other users' processes). Every GPU job sets `CUDA_VISIBLE_DEVICES` explicitly and records the IDs in its run manifest. Prefer one GPU per independent run; no multi-GPU training. CPU-only work is done first. Host as observed 2026-12-12: 64 CPUs, 377 GiB RAM, 7 NVIDIA L40S GPUs, all shared with other users' processes at 00:36.
- PDF reference: p.1 ("One to two GPUs"); p.12 MAN-04 ("Run all experiments with explicit GPU IDs and avoid multi-GPU training unless profiling shows a clear need"); p.17 CFG-11 ("one GPU per independent run").
- Reason: the GPUs are shared; the PDF caps the plan at one to two GPUs and requires explicit IDs.
- Consequences: GPU runs may be delayed when no GPU is idle; schedule GPU stages (S3 onward) against availability and record waits in PROGRESS.md. Profiling (RES-01) must use the same policy.
- Deviation from the PDF: no (stricter than the PDF, which does not require idle GPUs).
- Status: active

### D-003: Initial checkpoint candidates (pending verification)
- Date: 2026-12-12
- Decision: Initial candidates for the frozen generator are the released DSRL / DPPO Robomimic checkpoints with H = 4, da = 7, D = 28 and an 8-step DDIM sampler. These values are taken from the starting configuration in the PDF and from the plan to use these checkpoints; they are not yet verified against the actual checkpoints.
- PDF reference: p.9 BEN-01, BEN-02; p.17 CFG-02, CFG-03 ("Example H = 4, da = 7, D = 28"; "Infer from actual checkpoint"; "Published checkpoint architecture, normalizers and sampler settings take precedence").
- Reason: the PDF names released DSRL or DPPO-compatible checkpoints as the primary path.
- Consequences: Before use, verify checkpoint SHA-256, H, da, D, executed prefix he, sampler (DDIM steps), normalizers, observation horizon and deterministic sampling; reload test TST-01 must pass. If any value differs, the checkpoint values take precedence over this entry and a new decision supersedes it. If compatibility fails see RSK-08 and BEN-04.
- Deviation from the PDF: no.
- Status: verified, superseded by D-018

### D-004: Which methods share the basis U
- Date: 2026-12-12 (before any robot probe or RL data)
- Decision: U_R denotes the reward-linear top-k basis estimated on the fit split. Reward-linear-k, REFRAME-k and the random-nonlinear ablation all use the same frozen U_R. Full mean uses U = I (k = D), random-k a seeded random orthonormal basis, PSS-style its own response basis. The random-nonlinear map has the trained map's architecture with random weights, scaled so its RMS angle on N(0, I) matches the trained map.
- PDF reference: p.7, p.10; A-01, A-09
- Reason: The p.7 rule exists to separate map effects from basis selection, which concerns the REFRAME versus reward-linear contrast. The p.10 baselines are defined by their own bases.
- Consequences: REFRAME minus reward-linear measures only the map. Random-nonlinear matches the amount of distortion, so it tests learning and not magnitude.
- Deviation from the PDF: no
- Status: active

### D-005: Primary map takes no observation input
- Date: 2026-12-12 (before any robot probe or RL data)
- Decision: The primary T_phi receives only z. The observation-conditioned map is an ablation, always paired with an observation-conditioned linear comparator.
- PDF reference: p.3, p.7; A-02
- Reason: p.7 states a global (state-independent) map for the primary method.
- Consequences: None beyond the ablation plan.
- Deviation from the PDF: no
- Status: active

### D-006: Interaction accounting
- Date: 2026-12-12 (before any robot probe or RL data)
- Decision: The executed prefix he is the released checkpoint's own act_steps. The per-run budget counts training low-level simulator actions. Evaluation steps do not consume the budget but are logged separately and included in total cost. All source, probe-branch and validation steps are counted in source cost. Evaluation runs on the current policy when training first crosses each 10,000-step mark, and the actual step count is recorded.
- PDF reference: p.3, p.10, p.14, p.17; A-06
- Reason: Evaluation does not inform the learner. Charging it would only rescale the axis equally for all methods.
- Consequences: If he = 4, 100,000 steps is about 12 PPO updates of 2048 decisions. Whether that is enough is decided on validation objectives only, as p.14 allows, and applied equally to every method.
- Deviation from the PDF: no
- Status: active

### D-007: Checkpoints and target objectives
- Date: 2026-12-12 (before any robot probe or RL data)
- Decision: Can and Square are the two primary tasks. Confirmation uses two checkpoints per task where a second released one exists; otherwise the gap is reported. The target suite has at least three objectives in total with both tasks represented, and aims for two per task if measured throughput allows. The exact list is frozen with a hash before any target run.
- PDF reference: p.9, p.14; A-07, A-08
- Reason: Takes the stronger reading of the PDF where affordable and its stated minimum otherwise.
- Consequences: Any reduction follows the p.14 resource rule and is recorded here.
- Deviation from the PDF: no
- Status: active

### D-008: Probe size and state splits
- Date: 2026-12-12 (before any robot probe or RL data)
- Decision: Fit, validation and test states come from disjoint episodes. 64 states x 16 draws per split is for pipeline checks only. Confirmatory evaluation aims for about 256 states x 64 draws, set by measured throughput. Every go/no-go statement reports the minimum detectable effect.
- PDF reference: p.9, p.14; A-11; docs/design/PROBE_POWER.md
- Reason: Simulation shows 64 x 16 has 11-65% power for a 15% relative gain even when the map is known.
- Consequences: Higher source cost, fully counted and identical for all reward-informed methods. The PDF conditions larger probes on runtime, so an unaffordable size is reported as a limitation.
- Deviation from the PDF: no
- Status: active

### D-009: Operational go/no-go definitions
- Date: 2026-12-12 (before any robot probe or RL data)
- Decision: Headroom: base success on the objective lies in [10%, 90%], and at least one small local-search shift improves it. Stable denominator: the 95% interval of the reward-linear energy excludes zero. Repeatable gain: pooled relative gain of at least 15%, a paired 95% interval above zero with episodes as clusters, and a positive sign in at least two of three independent continuation-seed replicates. Only one validation extension is allowed. The hierarchical bootstrap is used only with at least 5 seeds and 3 targets; otherwise raw per-seed results are shown.
- PDF reference: p.9, p.10, p.14; A-13
- Reason: The PDF leaves these terms undefined; fixing them before data prevents post hoc choices.
- Consequences: If the interval includes zero and the minimum detectable effect exceeds 15%, the outcome is called inconclusive, not negative.
- Deviation from the PDF: no
- Status: active

### D-010: Evidence required for RQ4
- Date: 2026-12-12 (before any robot probe or RL data)
- Decision: Natural-gradient / exact local-KL steps are mandatory in the toy study and are also computed in the Experiment B local-gain test. A larger actor and learned covariance for both reward-linear and REFRAME are run on at least one Can target, although the PDF lists them as a stretch test.
- PDF reference: p.2, p.10, p.11; A-05, A-10
- Reason: RQ4 asks whether a stronger controller removes the advantage and cannot be answered otherwise.
- Consequences: Extra runs, scheduled after the primary suite and before optional ablations.
- Deviation from the PDF: no (stricter)
- Status: active

### D-011: Seeds and random streams
- Date: 2026-12-12 (before any robot probe or RL data)
- Decision: RL seeds are 0, 1, 2, then 3 and 4 if affordable. Named independent streams (environment, evaluation, policy noise, network init, minibatch, map init, probe noise, continuation) derive from numpy SeedSequence. Environment and evaluation streams are shared across methods for a given seed and target.
- PDF reference: p.7, p.10, p.12, p.17; A-12
- Reason: Gives the paired comparisons p.10 requires.
- Consequences: Stream definitions are stored in every manifest.
- Deviation from the PDF: no
- Status: active

### D-012: Order of external baselines and PPO stability test
- Date: 2026-12-12 (before any robot probe or RL data)
- Decision: Original DSRL/PSS (SAC) and LARBRID are attempted after the primary suite and before optional ablations. PPO counts as stable when, on validation objectives with 3 seeds, no run diverges, the mean update KL stays within twice the target, and full-mean steering improves on the base.
- PDF reference: p.8, p.10, p.17; A-15
- Reason: The PDF calls them priority external baselines but gates SAC on a stable primary pipeline.
- Consequences: Failures to reproduce are disclosed, and modified versions are never given the published name.
- Deviation from the PDF: no
- Status: active

### D-013: Dates
- Date: 2026-12-12 (before any robot probe or RL data)
- Decision: Stage 0 is the literature check. The kill-test map uses the full architecture. No new research direction starts after January 13; later runs are limited to missing seeds and independent reruns.
- PDF reference: p.1, p.4, p.14; A-03, A-04
- Reason: The narrowest reading consistent with every passage.
- Consequences: None.
- Deviation from the PDF: no
- Status: active

### D-014: GPU 3 only, one job at a time
- Date: 2026-12-12
- Decision: GPU work runs only on GPU 3, one job at a time, started through `scripts/run_gpu3.py`. Alone on the GPU a job runs uncapped. If another user's process is present, our compute share is held near 25%, the job pauses when the GPU is busy, and it is stopped above 4 GiB or when free memory gets low. The GPU is not held with placeholder jobs.
- PDF reference: p.1, p.12, p.17; operational
- Reason: project owner's instruction of 2026-12-12. It replaces the rule in D-002 that allowed up to two completely idle GPUs.
- Consequences: GPU jobs queue behind each other. Wall-clock results must report paused time, which the launcher logs. Timing comparisons are valid only for runs without sharing.
- Incident: another user's job on GPU 3 ended within about 20 seconds of our first 17-second, 528 MiB launcher test (00:48:51 to 00:49:08). No signal was sent to it and no uncorrected GPU memory errors were recorded; the cause is unknown.
- Deviation from the PDF: no
- Status: active

### D-015: Do not start GPU jobs beside another user's job
- Date: 2026-12-12
- Decision: Until the job that ended near our first GPU test (D-014, incident) is known to have ended normally, no REFRAME job starts on GPU 3 while another user's process is on it. If someone joins during one of our runs, the D-014 sharing limits apply. Work that can run on CPU does so instead of waiting.
- PDF reference: none: operational
- Reason: the other user returned to GPU 3 at about 00:54 and the cause of the earlier ending is unknown.
- Consequences: GPU availability is uncertain, so plans and budgets assume CPU inference unless profiling shows a GPU is needed.
- Deviation from the PDF: no
- Status: active

### D-016: Claims narrowed after the novelty review
- Date: 2026-12-12 (before any robot probe or RL data)
- Decision: The paper claims only the combination: exact prior preservation by construction, source training on first-order accessible energy, and evaluation on held-out rewards against the best reward-aware linear subspace at matched capacity. Pair rotations, learned noise maps, reward-aware linear noise subspaces and source-trained invertible noise maps are cited as prior work. Contribution 2 is described as the objective and protocol, not as a new architecture.
- PDF reference: p.2, p.4, p.15; docs/literature/REVIEW.md section E
- Reason: No equivalent method was found, but every ingredient has precedent (LP-DS, Noise Hypernetworks, Parrot, ASNS, LAW). The spot-checked quotes match the papers.
- Consequences: STOP-03 is not triggered. 'Rotations on Latent Hyperspheres' (NeurIPS 2026) could not be read in full and remains an open novelty risk that must be closed before submission.
- Deviation from the PDF: no
- Status: active

### D-017: Controls added by the novelty review
- Date: 2026-12-12 (before any robot probe or RL data)
- Decision: Added to the plan: (a) a non-preserving residual map with the same capacity and source training, (b) an LP-DS-style state- and noise-conditioned controller at matched parameter count, (c) a second estimator of the linear comparator based on an average gradient outer product of a fitted advantage model. The stronger of the two linear bases on source validation is the main comparator. (a) and (b) run on at least one Can target after the primary suite.
- PDF reference: p.4, p.10, p.11; D-012
- Reason: These answer the strongest expected objection: that preservation is unnecessary, or that the gain only reflects a weak controller.
- Consequences: Extra source fitting and runs. They come before optional ablations and after the primary matched suite.
- Deviation from the PDF: no (additional controls)
- Status: active

### D-018: Frozen generator settings locked
- Date: 2026-12-12 (after base evaluation, before any probe or RL data)
- Decision: All experiments use the DSRL release settings: EMA weights, 8-step DDIM with eta = 0, unclipped N(0, I) initial noise, H = he = 4, D = 28. Checkpoints: can_dppo_e5000 (screening), can_dppo_e8000, square_dppo_td20_e8000 and square_dsrl_td100_e3000. Lift e5000 is for integration tests only; Lift e8000 is excluded because its success is at the ceiling (97%).
- PDF reference: p.9, p.17 (published sampler settings take precedence); D-007
- Reason: These are the published latent-steering settings for this setup. All four main checkpoints fall inside the D-009 headroom range with them.
- Consequences: Base success depends strongly on these settings. Can e5000: 48% as locked, 60.0% with 10 DDIM steps, 72.5% with non-EMA weights. Can e8000: 74.5% as locked, 91% with 10 steps. Results therefore describe this deployed policy, not the best sampler for the checkpoint. This is stated in the paper, and the alternative sampler is a robustness check if the primary result is positive.
- Deviation from the PDF: no
- Status: active

### D-019: Map initialization and the headroom bound
- Date: 2026-12-12 (before any robot map is trained)
- Decision: The primary map keeps the identity initialization the PDF specifies. One additional variant is pre-registered: the same architecture with a small random last layer (a single scale fixed in advance, 0.1), trained on the same source data. The choice between the two uses source-validation groups only and is made once. Both are reported. The pilot also reports the normal-score bound rho_NS, the largest first-order energy any Gaussian-preserving map could reach for the measured advantages.
- PDF reference: p.7, p.16 step 4, p.17; docs/theory/DERIVATIONS.md sections 10 and 11
- Reason: The identity is a stationary point of eq. 8 when an advantage has zero linear Gaussian projection, which is where a nonlinear map could help most. With a nonzero linear projection inside U it is generally not stationary, so the PDF default may work. This is measured, not assumed. A non-identity start still preserves the prior exactly.
- Consequences: One extra map fit per checkpoint, counted in source cost. Selecting between two variants adds a little validation optimism, so the final estimate uses test states only.
- Caveat: the bound applies per state and objective. A single map shared across states and objectives can reach much less, and noisy returns inflate or deflate the estimate, so it is a diagnostic and not a target.
- Deviation from the PDF: no for the primary map; the variant is an addition
- Status: active

### D-020: Reward registry: span problem and added objectives
- Date: 2026-12-12 (before any map is fitted and before any test-objective statistic is computed)
- Finding: The example weights of proposal p.17 make the held-out combination (1, 1, 0.15, 0.02) an exact linear combination of the three training weights, with coefficients (-2.5, 1.5, 2). The same holds for the validation weights (0, 0.5, 0.5). For a fixed base policy the advantage is linear in the reward, so these held-out advantages are the same combinations of training advantages. First-order transfer to them is close to automatic and is not evidence of generalization.
- Decision: (1) Every result is reported separately for in-span and out-of-span objectives, and the out-of-span held-out criteria carry the transfer claim. (2) The training set gains the clearance and path-efficiency preferences that the p.9 table lists for Can, and an alignment preference for Square. (3) Validation gains one out-of-span criterion of a different type from the test criteria: success before a deadline. (4) The test criteria (tighter placement for Can, tighter insertion for Square) stay as registered, subject to the pre-declared feasibility rule D-009. (5) The p.17 example weights stay in the registry.
- PDF reference: p.3, p.9 (task table), p.17 (registry values are "starting examples, not validated")
- Reason: RQ2 asks about unseen objectives. An in-span target would answer it trivially.
- Consequences: More training objectives for every reward-informed method, the same for all. No new simulation is needed, because the raw features are stored per step. The registry is frozen by hash after the pilot and before the confirmatory fit.
- Note: an episode ends at the first benchmark success, so a tight criterion is judged at that moment, without a chance to correct. This is part of the objective's definition and is stated in the paper.
- Deviation from the PDF: no
- Status: active

### D-021: CPU quota of 6 cores and scheduling
- Date: 2026-12-12
- Finding: The host limits this account to 6 CPU cores in total (cgroup `cpu.max` = 600000/100000), shared by all our processes. A Can simulator step costs about 7 ms of CPU, so the ceiling is about 800 low-level steps/s across all jobs. Running more workers than that only adds waiting.
- Decision: Treat the quota as the lab's allocation and do not work around it. Run one simulation-heavy job at a time with 6 to 8 workers and one thread each. Plan from the total of about 800 steps/s. Move network inference, map fitting and PPO updates to GPU 3 whenever it is available, since that frees CPU for simulation.
- PDF reference: p.14 (resource rule: plan from measured throughput), p.17 (4 to 16 workers, adjust after the benchmark)
- Consequences: With 50 episodes every 10,000 steps, evaluation costs more simulation than the 100,000 training steps. A 45-run suite needs roughly 11 million steps, about 4 hours at the ceiling, and a 256 x 64 probe about 1 hour. Both fit the research window. Timings taken while jobs overlapped are not valid performance measurements.
- Deviation from the PDF: no
- Status: active

### D-022: Success criteria must reach the labels; offline and online rewards must agree
- Date: 2026-12-12 (found in code review, before the pilot analysis and before any run on a registry objective)
- Finding: Three faults in committed code. (1) The offline label path (`reward_matrix`, `load_source`) ignored the success criterion, so the deadline objective had the same labels as ordinary success, and the tight-placement and tight-insertion tests would have too. (2) The learner's online reward used only the first four of seven weights, dropping clearance, path and alignment penalties. (3) The learner evaluated criteria on one-step traces, so a deadline always counted as met.
- Affected results: none. The finished Lift run and the running Can check use the plain success objective.
- Decision: Both paths compute rewards through the same functions. An objective whose criterion or weight has no matching channel raises an error and never falls back to ordinary success. A test compares offline and online rewards for every registered objective on real rollouts. Deadlines count low-level steps from the start of the episode, also for probes that branch in mid-episode.
- PDF reference: p.9 (task table), p.13 (splits and isolation), p.17 (registry)
- Consequences: No result on a registry objective is valid unless it was produced after this fix. The pilot simulation is unaffected, because it stores raw features.
- Deviation from the PDF: no
- Status: active; fixes verified 2026-12-12. Commits f402064 (offline labels) and 382b67e (online reward). The agreement test covers every registered objective on real Lift, Can and Square rollouts and passed in an independent rerun (19 passed). In the Can pilot's fit split the deadline criterion now changes the label of 372 of 786 successful branches, across 44 of 64 states.

### D-023: The one validation extension: more draws per state, design fixed in advance
- Date: 2026-12-12, before any extension data exists
- Finding: The 64 x 16 pilot on can_dppo_e5000 detects no linear accessible energy on held-out states for any basis. An independent estimate from all 128 fit and validation states gives 0.043 of Var(G) over all 28 directions, 95% interval [-0.020, 0.106]. Randomness after the first chunk accounts for most of Var(G). The go criterion of p.14 needs a stable denominator, so the pilot is inconclusive: neither go nor no-go.
- Why more draws: the noise of the energy estimate falls roughly as 1/draws but only as 1/sqrt(states). In simulation (`docs/design/checks/power_draws_vs_states.py`), power for a true 15% gain is 0.31, 0.74 and 0.99 for 256 x 64 and 0.91, 1.00 and 1.00 for 128 x 256, at linear energies 0.02, 0.04 and 0.08. The simulation is optimistic: the map is known, the states are identical in strength and the noise is Gaussian. It replaces the pilot report's statement that the sample size is unattainable.
- Decision: This is the single extension that p.14 permits. There will be no second one for this go/no-go.
  1. Policy can_dppo_e5000, new run directory, new episodes disjoint from the pilot. States: 128 fit, 64 validation, 128 test. Draws per state: 256 for estimation plus 32 for the normalizer, one continuation each, in three disjoint blocks with independent continuation seeds.
  2. Map training keeps eq. 7 and eq. 8 with the A/B split. Evaluation uses the all-pairs version of the same cross-product, which has the same expectation and lower variance. Estimates are never clipped.
  3. Validation states select the map checkpoint, the initialization variant (D-019) and the stronger linear basis (D-017). Test states are read once, after the maps, the bases and the registry are frozen by hash.
  4. Primary quantity: relative gain in mean normalized energy on test states over the selected linear basis, averaged over the validation objectives. Also reported: each objective separately, in-span and out-of-span, and all controls.
  5. Go: the linear energy's 95% interval lies above zero, the gain is at least 15%, its paired interval clustered by episode lies above zero, and the gain is positive in at least two of the three blocks. No-go: the interval for the gain lies below 15%. Anything else is inconclusive and is reported as such, and under p.14 the project then narrows rather than searching further.
- Discount: stays at 0.99 per low-level step (p.17). Changing it did not reveal a stronger signal in the pilot.
- Known limitation: an episode ends at the first success, so finishing early improves every reward term together. The training and validation advantages correlate at 0.75 to 1.00. Transfer between them is therefore a weak test, and the held-out placement criterion carries the claim (D-020).
- Cost: about 92,000 branches, about 166,000 CPU-seconds, about 8 hours on the 6-core quota.
- PDF reference: p.8 (eq. 7 and 8), p.9 (64 x 16 is a start), p.14 (go criteria, one extension)
- Consequences: supersedes the 256 x 64 size in D-008. Only one policy is covered; Square and the second Can policy follow only after a go.
- Deviation from the PDF: no
- Status: active

### D-024: Amendment to D-023: a failed fit is not a no-go; tune map training before real data
- Date: 2026-12-12, before any extension data exists
- Finding: On synthetic data of the D-023 size with a planted useful map, training with the starting values of p.8 overfits. Validation energy peaks at about 2% above the start at update 400 and falls to half by update 2,000. The selected map is then close to the identity, its gain is close to zero, and D-023 would say no-go although a useful map exists. The information is in the data: without any training, the cross-state mean of the second-order Hermite coefficients finds the planted coordinate pair in 12 of 12 datasets (`docs/design/checks/shared_quadratic_energy.py`).
- Decision:
  1. Tune the training procedure on synthetic data only, over learning rate, angle penalty, hidden width, group batch size and weight decay, with several kinds of planted structure, so the settings do not fit a single example. The map family, the objective (eq. 7 and 8), the A/B split and the frozen basis stay as they are.
  2. On real data at most two settings are fitted, the p.8 starting values and the tuned one, each with the two initializations of D-019. Validation states choose among them. All of them are reported.
  3. A no-go as defined in D-023 counts as one only if the tuned procedure reaches a go in at least 80% of synthetic datasets whose ideal map gives a 30% gain. Otherwise the outcome is inconclusive.
  4. A diagnostic that needs no training is reported beside the verdict, for fit and validation states, and for test states after the freeze: second-order Hermite energy of the advantages, per state and shared across states, with a permutation null. Shared energy close to zero means that a map common to all states has no quadratic structure to expose. Clear shared energy together with a failed map means that the training failed. The diagnostic does not change the verdict and covers second order only.
- Unchanged: data, states, primary quantity, threshold, blocks, single extension, sealed test states.
- PDF reference: p.8 (values are starting points, tuned only on source validation), p.14 (go criteria)
- Consequences: the pilot's map fit, which used the starting values, is not evidence against nonlinear maps.
- Deviation from the PDF: no
- Status: active

### D-025: Angle networks must be shared across pairs, as the PDF specifies
- Date: 2026-12-12, while the extension is being simulated and before any map is fitted to it
- Finding: The proposal's practical configuration (p.7) asks for shared two-layer 64-unit angle MLPs. The code had this option but defaulted to a separate network for each rotated pair, and no test covered the shared form. At D = 28 the map had 146,972 parameters. This departure from the PDF was not recorded, and the stage audit missed it. It probably contributes to the overfitting in D-024; that is to be measured, not assumed.
- Decision: The default becomes one network per layer, shared by its pairs, with a one-hot pair label as an extra input so that pairs can still rotate differently. The label is a constant, not a coordinate, so the Gaussian-preservation proof is unchanged. The separate-network form stays available only as a labelled capacity ablation.
- Affected results: the D = 28 part of Experiment A (`hd-shared`, `hd-disjoint`), all other default four-layer map results there, the map fit in the Can pilot, and the first tuning runs. They remain on record as separate-network results. The D = 28 part and the default four-layer fits are to be rerun with shared networks. The closed-form checks, the single-layer results with one pair, the source probes and the PPO runs are not affected.
- PDF reference: p.7 (practical configuration), p.17 (map settings)
- Consequences: the random-nonlinear control and the residual control must match the new capacity.
- Deviation from the PDF: this entry removes one
- Status: active; fix assigned, not yet verified

### D-026: Disclosure: progress check read metadata of nine sealed test states
- Date: 2026-12-12, 06:27, during the extension simulation
- What happened: While checking the speed of the run, the lead opened the state files directly, outside `load_source`, and printed the chunk index and the total number of simulated steps of the 22 states finished so far. Nine of them were test states (test_0000 to test_0007 and test_0009). This broke the rule in D-023 that nothing reads the test split before the freeze.
- What it revealed: no noise, rewards, advantages or comparison between methods. The step total does carry some outcome information, because episodes end at success. For example, the total of test_0009 equals the maximum, so none of its branches succeeded.
- Effect: no design choice, setting, threshold or objective was changed because of it, and none will be. The states stay in the test set, because dropping them now would itself be a choice based on what was seen. The final report states this, and also gives the primary result without these nine states as a sensitivity check.
- Prevention: progress is checked only through file counts and the run log.
- PDF reference: p.13 (isolation)
- Deviation from the PDF: no; a lapse in our own sealing rule
- Status: active

### D-027: GPU 2 allowed as well as GPU 3
- Date: 2026-12-12, 10:04
- Decision: The project owner offered GPU 2. `scripts/run_gpu3.py` now accepts `REFRAME_GPU=2`; GPU 3 remains the default and every other GPU is refused. One REFRAME job runs at a time over both GPUs, with one lock. The rules of D-014 and D-015 apply on both: no start while anyone else is on the GPU, uncapped when alone, reduced share and pausing when someone joins.
- Evidence: at 10:04 GPU 2 had no process, 2 MiB in use and 0% load in repeated readings. A short job through the launcher ran on it, GPU 4 was refused, and GPU 3 was refused because it was occupied.
- PDF reference: p.1 and p.14 (one to two GPUs, explicit device IDs)
- Consequences: updates D-014. Map tuning, the synthetic power study and the Experiment A rerun move to GPU 2.
- Deviation from the PDF: no
- Status: active

### D-028: Power study: planted structure must not be aligned with the fitted map
- Date: 2026-12-12, 10:42, after the first tuning results on synthetic data and before the freeze or any analysis of the extension data
- Finding: The synthetic study plants its structure on a coordinate pair that the first layer of the fitted map rotates, with the right coordinate as context, because both use map seed 0. With other seeds tried (17, 1017, 2017, 3017, 4017, 5017), no layer has that combination. Real structure has no reason to match the arbitrary pairing of our map, so power measured this way is too optimistic.
- Decision:
  1. The coordinates of the planted structure are drawn at random for each dataset, independently of the map's pairing. Tuning and the power study use this random layout. The aligned layout is reported separately as a best case.
  2. D-024 item 3 did not say how to combine the planted structures. The stricter reading applies: the tuned procedure must reach a go in at least 80% of datasets at a 30% ideal gain for each of the three structures, under the random layout. If it does not, a no-go on real data is reported as inconclusive about nonlinear maps in general.
  3. The ideal gain is measured in the true planted subspace. An earlier definition, through the estimated basis, let learned maps appear to gain about 100%. Those runs are discarded for power but kept on file.
- Seen before this decision: aligned tuning runs at a 30% ideal gain with the starting values, six datasets per structure (go in 3, 6 and 5). No real extension result was seen. The choice makes a claimed no-go harder, and does not change what counts as a go.
- Also recorded: sharing the angle networks (D-025) did not reduce overfitting in these runs. It stays because the PDF specifies it.
- PDF reference: p.14 (go criteria)
- Deviation from the PDF: no
- Status: active

### D-029: Repeated noise draws caused by 32-bit seeding
- Date: 2026-12-12, 11:05, after the extension simulation and before any analysis of its returns
- Finding: In the 192 fit and validation states, 354 noise vectors occur more than once among 55,296 draws. In the pilot it is 1 vector among 3,072. The seed of each draw is a 64-bit number from numpy's SeedSequence, but PyTorch's CPU generator uses only its lowest 32 bits, and for our structured keys those bits collide about a thousand times more often than chance. The noise distribution itself is correct (largest mean 0.012, largest covariance error 0.013).
- Effect: 181 of the 354 repeats link a fit state with a validation state, and 2 occur inside one state. A repeat between states shares the noise but not the state, the continuation or the advantage. A repeat inside a state adds to the energy estimate. In the worst case one such repeat changes the mean energy over 128 states by about 7e-6 of Var(b), against a linear energy of about 4e-2 in the pilot estimate. The data remain usable.
- Decision:
  1. The primary analysis uses all draws, as registered in D-023.
  2. A sensitivity analysis keeps only the first occurrence of each repeated vector, in the order fit, validation, test, with the correct number of draws per state. If the verdict differs, the result is reported as inconclusive.
  3. New probe runs draw their noise with numpy generators that use the full SeedSequence state. Hashing into a 32-bit PyTorch seed was tried and still gave 2 repeats in 55,296 draws. A test checks that the streams have no repeats at the size of the extension.
  4. The PPO code derives its PyTorch seeds in the same way. Its policy noise comes from one generator per run, so it is not affected. Its evaluation streams use few indices. The new seeding applies to runs started after the learning checks, and the version is recorded in each manifest.
- Extension data: 320 state files, combined sha256 6b94db34909435458c1ca01c489bed1d83fc5cf1f9c91a2467db5dd9c66e7304. All 192 fit and validation files passed the checks on shapes, blocks, missing values and distinct episodes. Test files were only hashed.
- PDF reference: p.16 (independent noise draws), p.12 (seeds in the manifest)
- Deviation from the PDF: no
- Status: active; new seeding assigned, not yet implemented

### D-030: Frozen basis limits the map; signal check on fit and validation data; correction to D-024
- Date: 2026-12-12, 11:25, before any return of the extension data has been analysed
- Finding on synthetic data: No training setting reached a go on the random layout (9 settings, 5 datasets for each of 3 structures, 30% ideal gain). The frozen reward-linear basis contains the linear direction (squared projection 0.92 to 0.98) but the planted nonlinear pair only about as much as a random basis would (0.23 to 0.74, chance 0.29). The ideal map, read through that basis, gains 14%, 2% and 10% instead of 30%. A map that also turns the nonlinear signal into the basis could do better, but the fixed random pairing often cannot.
- Correction to D-024 item 4: It said that second-order energy shared across states must be non-zero for a common map to help. That is wrong. The energy is averaged over states after squaring, and the actor can choose the sign of its shift in each state. A common map can expose a feature whose effect changes sign between states. The relevant quantity is the per-state energy, and whether a few features carry it in all states. The shared mean is only a special case.
- Decision: Before more engineering, measure on the real fit and validation states whether there is a signal to work with. Test states stay sealed. Reported for every training and validation objective, with episode-clustered intervals and a within-state permutation null:
  1. linear energy over all 28 directions, and in the basis fitted on fit states and evaluated on validation states;
  2. per-state second-order Hermite energy;
  3. second-order energy in the best 8 features, chosen on fit states and evaluated on validation states.
- Use: these numbers guide the next engineering step. They are not the verdict. Two readings are fixed now. If the lower end of the linear interval is not above zero, the go rule of D-023 cannot be met with this policy. If the second-order energy is also indistinguishable from zero, changes to the map are not justified by this data, and the project moves to the narrowing step of p.14.
- PDF reference: p.7 (the basis may be learned or fixed; frozen for the primary comparison), p.8 (tuning on source validation), p.14 (kill or narrow)
- Deviation from the PDF: no
- Status: active

### D-031: Signal check result; one last bounded change to the map, then the verdict
- Date: 2026-12-12, 11:30. Test states are still sealed.
- Result of D-030 on 128 fit and 64 validation states (`docs/design/checks/extension_signal.py`), objective can_val_a, as a share of the return variance:
  - linear energy 0.041 [0.028, 0.055], permutation null SD 0.003. The other six objectives give 0.030 to 0.047, and every interval is above zero.
  - The basis fitted on fit states captures the linear energy on validation states: 0.051 [0.029, 0.074].
  - second-order energy 0.023 [-0.002, 0.047], null SD 0.013. The intervals of all seven objectives include zero, most of them only just.
  - second-order energy in the best 8 features, chosen on fit states and read on validation states: 0.003 [-0.003, 0.009].
- Reading: D-030 fixed readings for two cases, and neither fits exactly. Linear signal is clearly present, so a go is possible. Second-order signal is weak and not established, and no common second-order features were found. For scale, a 15% gain on can_val_a needs about 0.006. The held-out estimate is 0.003, and its interval includes 0.006. This suggests a small effect or none, but does not settle it. Orders above two are not covered by this check.
- Decision: one last change to the map, with a fixed end.
  1. The map works in coordinates adapted to the frozen basis: T' = Q T Q^T, where the first 8 columns of the fixed orthogonal matrix Q are the basis and the rest complete it. T' is Gaussian-preserving, because Q is orthogonal. The pairs join one coordinate inside the basis with one outside, so that a rotation can carry nonlinear signal into the basis. U itself, the objective and the controls do not change.
  2. Exactly two forms are tried on synthetic data: parallel pairs in four layers as now, and one pair per layer with all other coordinates as context. p.7 allows both. Nothing else is added.
  3. If one form passes the gate of D-028, it becomes the tuned setting of D-024. If none passes, the tuned setting is the better of the two on synthetic validation energy, and a no-go on real data can only be reported as inconclusive.
  4. In either case the methods are then frozen and the test states are opened once. There is no further round.
- If the verdict is not a go, the project narrows as p.14 and p.15 require. The main question becomes whether linear, reward-aware steering is already sufficient for a naturally trained policy, as a bounded negative result supported by the theory, the diagnostics and matched RL runs. The proposal allows this only if it is robust and informative (p.15).
- PDF reference: p.7 (eq. 6, fixed or learned U, one pair at a time or parallel pairs), p.14, p.15
- Deviation from the PDF: no
- Status: active

- Addendum, 2026-12-12, 13:25: After its noiseless fits finished at 12:33, the sequential form was dropped from the power study because it stayed below a 15% gain in U_R even without noise (0.093, 0.128 and 0.126 for flip, smooth and varying). That shortcut conflicts with item 3, which needs both forms compared on synthetic validation energy. The first four datasets of the parallel form gave 0.02 to 0.11, which is lower. The sequential form is therefore back in the tuning step. The form and setting with the highest mean validation gain over the 15 tuning datasets is used, and a dataset without a selected map counts as zero gain.

### D-032: Pilot of the linear baselines in RL on the source objective
- Date: 2026-12-12, before any of these runs
- Purpose: The matched linear baselines are needed whatever the verdict on the map is. The pilot also gives a first test of RQ3: does accessible energy measured on probes predict how fast RL learns?
- Design: can_dppo_e5000, plain success (a source objective), 100,000 steps, seeds 0, 1 and 2, the same PPO settings for all. Methods: full mean (k = 28, the three finished runs), reward-linear (k = 8), PSS-style (k = 8), random basis (k = 8, one fixed basis for each seed). The bases are built from the extension's fit states only.
- Fixed before training: the bases with their hashes, and the energy of each basis on the validation states for can_train_a, the registered objective closest to plain success. The predicted order follows from those energies.
- Primary quantity: normalized area under the success curve up to 100,000 steps (D-012), as paired differences per seed. Raw values are shown for every seed. With three seeds no significance is claimed.
- Seeds: these runs keep the first seeding version (D-029), so that they pair with the finished full-mean runs. The main suite uses the new version.
- Not used for: choosing map settings, thresholds or held-out objectives.
- Budget: from the 500,000-step run, 100,000 steps stays the primary budget. It measures early learning speed, at a little under half of the gain seen by 500,000 steps. A 250,000-step secondary run for the two strongest methods is optional.
- PDF reference: p.10 (baselines, endpoints), p.14 (controlled pilot)
- Deviation from the PDF: no
- Status: active

### D-033: Linear comparator and normalization of the energy
- Date: 2026-12-12, 12:10. Based on fit and validation states only. Test states are sealed.
- Question: The D-030 check gave the reward-linear basis a validation energy of 0.054 for can_train_a. The predictions of the RL pilot gave 0.026, below the PSS-style basis (0.044).
- Finding (`docs/design/checks/linear_basis_comparison.py`, can_train_a, 64 validation states, 95% intervals by episode):

| Basis | Pooled: mean energy / mean variance | Eq. 8: mean of energy / (variance + eps) |
|---|---|---|
| reward-linear, all pairs, eq. 8 weights | 0.058 [0.032, 0.083] | 0.035 [0.019, 0.054] |
| reward-linear, all pairs, pooled weights | 0.055 [0.033, 0.077] | 0.048 [0.020, 0.094] |
| reward-linear, one A/B split, three seeds | 0.050 to 0.053 | 0.028 to 0.041 |
| reward-linear as saved for the pilot (one A/B split) | 0.046 [0.024, 0.068] | 0.026 [0.014, 0.040] |
| PSS-style as saved for the pilot | 0.060 [0.034, 0.087] | 0.044 [0.022, 0.071] |
| random, three bases | 0.008 to 0.015 | -0.002 to 0.040 |
| all 28 directions | 0.066 [0.039, 0.096] | 0.079 [0.026, 0.177] |

  1. The normalizations differ. With the per-state normalization of eq. 8, the 6 heaviest of 64 states hold 32% of the weight, and for all 28 directions one state supplies 48% of the summed absolute energy.
  2. The saved basis uses a single random A/B split, which adds noise to the basis.
  3. The PSS-style basis, which uses no reward, has the higher point estimate than the saved reward-linear basis in both normalizations. Against the all-pairs estimates the differences are small compared with the intervals. No ranking of the two is established.
- Decision:
  1. The registered primary quantity (per-state normalization, D-023) does not change. The pooled ratio is reported beside it. A go also requires a pooled gain with a point estimate above zero.
  2. U_R is estimated from all pairs of draws with the eq. 8 weights. This has the same expectation as the A/B estimate and no split noise. The choice was made after seeing the validation scores above, and it is not the variant with the highest score.
  3. The comparator is the stronger of U_R and the PSS-style basis on validation states, by the primary quantity on the validation objectives. The gain over the other basis is reported too.
  4. The synthetic gate uses the same estimator for U_R. The synthetic problem has no decoder, so it has no PSS-style candidate. That is a limitation of the gate.
- RL pilot (D-032): it continues with the saved bases and the committed predictions. A secondary prediction is added now: by the pooled energy, the random bases (0.008 to 0.015) learn more slowly than the PSS-style and reward-linear bases (0.060 and 0.046). When this was written, the reward-linear run of seed 0 had finished (57/100) and the PSS-style run of seed 0 had reached 81,630 steps (31/50). No random-basis run had trained yet. PPO normalizes advantages over the whole batch and not per state, so the pooled energy may be the better predictor. The pilot can test that.
- PDF reference: p.8 (eq. 8), p.10 (strongest matched linear baseline), p.14 (gain where the denominator is stable)
- Deviation from the PDF: no
- Status: active; code change assigned

### D-034: Per-state correction of the advantage baseline
- Date: 2026-12-12. Based on fit and validation states only. Test states are sealed.
- Finding: The final analysis subtracted a baseline fitted on separate episodes, as p.16 step 3 says. On the real validation states this leaves an offset in each state. The squared per-state mean of b is 49% to 55% of the mean of b^2 for six of seven objectives, and 18% for can_train_clear. In the synthetic data it is 0.5%, so the synthetic tests could not show the problem.
- Why it matters: Eq. 3 defines b with mean zero in every state. The offset does not bias the energy in the numerator (p.16 says the same). It does enter the denominator E b^2, which then measures baseline error as well as the advantage, and it adds noise to the numerator. Simulation with 28 dimensions and 32 draws: an offset of 1.5 nearly doubles the standard deviation of the energy estimate (1.25 against 0.67) without bias.
- Effect on validation states (validation objectives, eq. 8 normalization, centred on the state's own draws): U_R 0.024 to 0.033, PSS-style 0.020 to 0.042. The order of the two bases flips.
- Decision:
  1. The baseline of each state and objective is the mean return over its 32 independent normalizer draws. The fitted baseline does not depend on the draw, so it would cancel exactly if it were subtracted first. This therefore replaces it in the main analysis. The normalizer draws are not used in the numerator, so the estimate stays exactly unbiased. The simulation confirms this: 0.2473 +- 0.0033 for a true value of 0.25.
  2. The normalizer v is the sample variance over the same 32 draws.
  3. Centring on the state's own estimation draws is not used. It shrinks the energy by a factor of about 1 - 2/n, and it reuses the draws of the numerator.
  4. The same code is used for U_R, map training, selection, the test stage and the synthetic gate. The synthetic data get a per-state offset of realistic size.
  5. The analysis with the fitted baseline alone is reported beside the result. It does not change the verdict.
- What was known when this was decided: the table above, including the flip in the order. The scores of the chosen variant had not been computed. The reason for the choice is eq. 3, not the scores. The correction raises the energy of both linear bases, so it does not make the comparison easier for the map.
- Consequence for the basis: D-033 uses the basis with the higher validation energy for the comparator and for the map, so that only T differs between the two. If that is the PSS-style basis, the map is not built on the reward-linear basis that p.16 step 4 names. This is recorded with the result, and the gain over U_R is reported too.
- PDF reference: p.5 (eq. 3), p.8 (baseline on disjoint episodes, eq. 7 and 8), p.16 (steps 3 and 4, reward estimation details)
- Deviation from the PDF: yes, small. The baseline comes from disjoint draws at the same state, and not from a model fitted on separate episodes. Independence from the draws in the numerator, which is the reason for the rule on p.8, is kept. The price is that this baseline needs repeated draws per state, which only the probe data have.
- Status: active; code change assigned

### D-035: Result of the linear pilot; match the KL spent per update, not only its cap
- Date: 2026-12-12, after all nine runs of D-032. Recomputed from the raw records.
- Result (normalized area under the success curve to 100,000 steps, seeds 0, 1, 2): full mean 0.511, 0.497, 0.567; reward-linear 0.477, 0.436, 0.572; PSS-style 0.508, 0.511, 0.549; random 0.407, 0.418, 0.477.
- Predictions:
  1. The committed prediction was a tie among the three k = 8 methods (eq. 8 normalization). It holds for reward-linear against PSS-style and fails for the random bases, which are lower in all three seeds. The predicted order among the random bases also failed.
  2. The secondary prediction (pooled energy, D-033) was that random bases learn more slowly. It holds in all three seeds against both other bases.
  3. Three seeds of one checkpoint support no significance claim. The secondary prediction was added after the fit of the two normalizations on validation data was known, and before any random run had trained.
- Flaw in the design: All methods had the same KL cap but did not spend the same KL. The mean KL per update was 0.014 for full mean, which stopped early in 2 to 5 of 13 updates, and 0.008 for every k = 8 run, which never stopped early. Comparisons among the k = 8 methods are at equal KL. Comparisons of k = 8 with full mean are not, and no conclusion is drawn from them.
- Decision for the main suite: match the KL that is spent. In each update the actor takes minibatch steps until the latent KL to the old policy reaches the target of 0.01, with at most 20 epochs. The critic keeps its 4 epochs. The number of updates, the data per update and the network sizes stay equal. The KL actually spent is reported for every run. Whether the target is reached by all methods is checked on the source objective first.
- PDF reference: p.8 (latent KL target, initially 0.01 per update; matched update count), p.10 (matched protocol)
- Deviation from the PDF: no. The PDF asks for a KL target; the earlier implementation used it only as a cap.
- Status: active; code change and check assigned

### D-036: Freeze for the go/no-go test, and how each outcome is read
- Date: 2026-12-12, 17:26, before the test states are opened
- Synthetic gate: failed (2/20, 2/20 and 1/20 go at a 30% ideal gain, 0/100 at zero gain; docs/results/gonogo_gate_results.md).
- Selected on fit and validation states:
  1. Linear basis and comparator: PSS-style (0.0429, against 0.0365 for U_R). The map therefore uses the PSS-style basis and not the reward-linear one of p.16 step 4 (D-034).
  2. Map: basis-adapted sequential form with the p.8 values, 100 updates, validation energy 0.0488.
- Audit before the freeze (`docs/design/checks/freeze_audit.py`, separate numpy code): both energies reproduced. Inverse error 8e-15 in double precision, largest covariance error 0.005 at a sampling level of 0.006.
- State of the evidence before the test: the validation gain is 14% with a 95% interval of [-29%, 42%], on the same states that selected the checkpoint. The pooled gain is -6% [-15%, 9%]. No gain is established on validation.
- Frozen: registry, basis, other basis, map, settings and selection file, by hash, with the git commit, in freeze.json of the run. The test states are read once. The arrays of that read are saved for audit.
- Reading, fixed now:
  1. Go (all conditions of D-023 and D-033): continue with the second Can policy and Square.
  2. No-go or no map selected: reported as inconclusive about nonlinear maps, because the gate failed. The statement that this trained map does not reach a 15% gain is still reported.
  3. Inconclusive: reported as such.
  4. After 2 or 3 there is no further extension, tuning round or new data for this question (D-023, D-031). The project narrows as p.14 and p.15 require.
- PDF reference: p.8, p.14, p.15
- Deviation from the PDF: no new one
- Status: active

### D-037: Go criteria not met: the project narrows; question and plan
- Date: 2026-12-12, 17:43, after the go/no-go test (docs/results/gonogo_result.md)
- Result: The trained map has a gain of -9.7% [-22.0%, 4.9%] over the PSS-style basis. The go criteria of p.14 are not met. The one permitted extension is used. The reported verdict is inconclusive about nonlinear maps, because the training procedure misses good maps on synthetic data.
- Decision: The claim that a source-trained nonlinear map improves adaptation is dropped for this project, unless the RL runs below contradict the energy result. No further map forms, tuning rounds or probe data are used to rescue it. The project narrows to what p.15 allows: a bounded negative result, only if it is robust and informative.
- Narrowed question: For naturally trained policies, is linear steering in a few directions already sufficient, does accessible energy predict learning speed, and what makes a nonlinear interface hard to learn from realistic source data?
- Work needed before that can be claimed:
  1. RL at matched KL on Can: full mean, PSS-style, reward-linear, random and the frozen trained map, three seeds each, source objective first. p.15 asks for a match in energy and in RL learning curves, so the energy result alone is not enough.
  2. The link between energy and learning speed, over bases that cover a wide range of energies.
  3. Generality for the linear question: the second Can policy and Square. These runs measure linear energy and RL with linear bases. They do not reopen the map test.
  4. Synthetic study of why fitting fails although a good map exists (sample size, optimization, choice of basis), and the rerun of the D = 28 part of Experiment A.
  5. The theory section with its limits.
- Stop rule: If items 1 to 3 do not give a consistent picture, the outcome is a documented no-go report and no paper is forced (p.15).
- Predictions for item 1, fixed before the runs: pooled energies on the test states are 0.037 for PSS-style, 0.032 for the trained map and 0.029 for reward-linear. Random bases had 0.008 to 0.015 on validation for can_train_a. Learning speed should scale with the square root of the energy. Expected: the trained map does not learn faster than the PSS-style basis (paired AUC difference within 0.05), and random bases are slowest. Full mean against PSS-style is predicted in docs/results/kl_matched_check.md.
- PDF reference: p.14 (kill or narrow, go criteria), p.15 (linear steering already sufficient; do not force a paper)
- Deviation from the PDF: no
- Status: active

### D-038: Matched-KL RL result on Can, and the generality check on two more policies
- Date: 2026-12-12, 20:10, after the 15 runs of D-037 item 1. Recomputed from the raw records.
- Result (normalized AUC to 100,000 steps, seeds 10, 11 and 12, KL 0.0100 to 0.0110 in every update):

| Method | AUC per seed | Mean | Minus PSS-style, per seed |
|---|---|---|---|
| reward-linear | 0.586, 0.540, 0.628 | 0.585 | +0.056, -0.013, +0.039 |
| PSS-style | 0.530, 0.554, 0.590 | 0.558 | 0 |
| full mean | 0.481, 0.560, 0.597 | 0.546 | -0.049, +0.007, +0.007 |
| trained map | 0.531, 0.515, 0.503 | 0.516 | +0.001, -0.038, -0.087 |
| random | 0.422, 0.479, 0.504 | 0.468 | -0.108, -0.075, -0.086 |

- Reading:
  1. The trained map was within 0.001 AUC of PSS-style in seed 10 and trailed in seeds 11 and 12. Together with the energy result, this supports the p.15 narrowing on this policy.
  2. The mean AUCs of the informed 8-direction bases were within 0.05 of full steering at equal KL. Random was below both informed bases in every seed. Accessible energy predicted that difference again, as in the pilot. Reward-linear had the lowest pooled energy among the informed variants and the highest AUC.
  3. Three seeds and one policy support no significance claim. Evaluation noise per point is about 0.07.
- Predictions missed: the ratio of actor steps (3.0 to 3.7 against 1.3 to 2), the clip fraction, and the order of the informed bases. Random was not slowest in seed 12. These are listed in docs/results/kl_matched_check.md.
- Next, D-037 item 3, generality of the linear finding:
  1. Policies: the second Can checkpoint (can_dppo_e8000, base success 74.5%) and one Square checkpoint (td100 e3000, base success 48.5%). Both meet the headroom rule of D-009.
  2. For each policy: a probe run in the D-023 format (128 fit, 64 validation and 128 test states, 256 plus 32 draws), the D-034 baseline, U_R and PSS-style bases from fit states, the comparator chosen on validation states, linear energies of all bases on test states read once after the bases are frozen. Then matched-KL RL with full mean, PSS-style, reward-linear and random, three new seeds each, plain success.
  3. Square first needs the calibrated weight for square_train_align and the deadline of square_val_deadline, both from fit-split episodes, as the registry requires.
  4. No nonlinear map is trained or tested on these policies. The map question is closed for this project (D-037).
- Predictions, fixed now: on both policies the informed 8-direction bases have test energy and AUC similar to full mean, PSS-style and reward-linear are within 0.05 of each other in AUC, and random bases are slower in at least two of three seeds.
- PDF reference: p.9 (two checkpoints for confirmation), p.14, p.15
- Deviation from the PDF: no
- Status: active

### D-039: Can e8000 matched-KL result; random was not slower
- Date: 2026-12-14, 00:43 PST, after all 12 runs. Recomputed from the raw records by `docs/design/checks/linear_generality_audit.py`.
- Result: Mean normalized AUC is full mean 0.7681, PSS-style 0.7667, reward-linear 0.7573, random 0.7639. Seeds 20, 21, 22. Every run ended after update 13, past 100,000 steps. The identity gate held. Per-seed numbers and the prediction score are in `docs/results/linear_generality.md`.
- Reading:
  1. The informed 8-direction means are within 0.05 AUC of full steering. Reward-linear seed 20 is the one comparison outside ±0.07 (−0.0729).
  2. PSS-style and reward-linear are within 0.05 on every seed.
  3. Prediction 3 is missed. Random is below both informed bases only on seed 20. On seeds 21 and 22 it has the highest AUC. Its success energy is still about a third of the PSS-style energy, so energy did not order these learning curves.
  4. Start-to-final success for the informed bases is mostly near zero or negative. The policy already succeeds on 36/50 to 40/50 at the start. A 100,000-step budget does not separate the bases here.
  5. PSS-style seed 20 spent one update at KL 0.009789 and hit the 20-epoch cap once. Full-mean seed 21 clip fraction is 0.039. Actor steps stayed in the registered bands. Three seeds support no significance claim.
- Stop rule: closed by D-043. Square energy and Square matched-KL were still required when this entry was written.
- PDF reference: p.15 (linear steering already sufficient; do not force a paper)
- Deviation from the PDF: no
- Status: active

### D-040: ICON Lab GPU cap, occupancy, and Slack notice
- Date: 2026-12-13, 23:40 PST, after the owner's persistent-goal instruction and the statement that every GPU except GPU 2 was available
- Decision: REFRAME uses at most two physical GPUs in total. A new job starts only on a GPU that `nvidia-smi` shows has no other user's process. GPU 2 stays unused while another lab user is on it. A Slack `#server` notice is required before any two-GPU use; it has not been sent, so the working cap is one GPU until it is. `scripts/run_gpu3.py` remains the only launcher and still accepts only GPU 2 or 3. Extend that launcher before using any other free device. Do not hold a GPU with a dummy process. CPU jobs set `CUDA_VISIBLE_DEVICES=""`. D-014's sharing cap and D-015's refusal to start beside another user stay in force. D-014's "one GPU job at a time" is widened only up to this two-GPU cap, and only after the Slack notice.
- PDF reference: none: operational
- Reason: the owner's server rules of 2026-12-13, together with the existing allow-list in D-014 and D-027. The availability statement does not by itself authorize a third GPU or a launch beside another user.
- Consequences: current Can e8000 RL stays on CPU. No GPU is taken for it. Two-GPU work waits on the Slack notice and on a launcher that can see every permitted device.
- Deviation from the PDF: no
- Status: superseded in part by D-044. The two-GPU cap and the refusal to start on an occupied GPU stay. The Slack gate and the GPU 2/3 allow-list do not.

### D-044: Use empty GPUs, up to two; no Slack note
- Date: 2026-12-14, 15:53 PST
- Context: The owner withdrew the Slack `#server` requirement and the earlier device allow-list. The instruction is to run work on a GPU when one or two are empty, and on CPU only when none are.
- Decision:
  1. No Slack note is required before using one or two GPUs.
  2. A GPU is usable only when `nvidia-smi` shows no other user's compute process. Low utilization does not make an occupied GPU empty.
  3. REFRAME may hold at most two such GPUs at once. Any empty index is allowed. `scripts/run_gpu3.py` is still the only launcher. It refuses an occupied GPU and a third GPU.
  4. If one or two GPUs are empty, the job runs on them. If none are empty, it runs on CPU. That is the standing choice for new launches.
  5. Do not reserve a GPU with a dummy process. CPU-only processes still set `CUDA_VISIBLE_DEVICES=""`.
- This supersedes the Slack sentence and the one-GPU waiting rule in D-040, and the GPU 2/3 allow-list in D-027, for new launches. Finished runs stay as they were.
- Status: active

### D-041: New phase authorized; the D-037 go/no-go outcome stays
- Date: 2026-12-14, 02:20 PST, before any phase-2 run
- Context: The owner directed a new research phase that supersedes the ban on further nonlinear-map work in D-037, GOAL.md, and AGENTS.md. The completed go/no-go experiment is not to be rewritten.
- Decision:
  1. D-037's measured outcome stands. The map trained for `ext_can_e5000_v1` gained −9.7% [−22.0%, +4.9%] over the PSS-style basis and did not meet the go rule. That result is not regraded. `ext_can_e5000_v1` and `ext_can_e8000_v2` test states stay sealed. No file from those runs is overwritten.
  2. D-037's ban on new nonlinear maps applies to that study. It does not apply to a separately registered phase. New maps, new objectives, and new runs are allowed only under `docs/phase2/`, with predictions committed before each run.
  3. D-038 and D-039 stay in force for the linear generality study. Square `ext_square_td100_e3000_v2` is not retargeted. Its test split is not read early.
  4. Phase 2 starts with P2-A, a controlled mean-shift example that uses no robot data (`configs/phase2/p2a_controlled_v1.json`). Robot nonlinear runs wait until a revised learner passes a pre-registered synthetic gate on new data.
  5. An oracle map is reported as an oracle. It is not evidence that a map can be learned.
- PDF reference: p.14–15 (kill or narrow). The owner's 2026-12-14 directive restores the original hypotheses as questions for the new phase.
- Reason: the owner explicitly authorized the new phase and required the historical negative result to remain.
- Consequences: agents may train new Gaussian-preserving maps on new synthetic problems and, later, on newly registered real runs. They may not use a sealed test split, the old trained map's test arrays, or target rewards to choose a map.
- Deviation from the PDF: yes. The PDF stop rule was applied in D-037. Continuing nonlinear-map research after that stop is a deviation authorized by the owner, not a revision of the old experiment.
- Status: active

### D-042: Pack environment reset indices after a SeedSequence collision
- Date: 2026-12-14, 11:53 PST, after the Square matched-KL driver refused seed 30
- Context: `check_reset_seeds` found one repeated simulator reset seed for `square_dsrl_td100_e3000|success_original`, seed 30. The pair is environment indices (slot 6, episode 377) and (slot 7, episode 899). Both `SeedSequence` pools are identical, so this is a spawn-key collision, not a chance 32-bit draw. Seeds 31 and 32 do not collide. No run directory was created. The frozen Square bases stay seeds 30–32.
- Decision: For the environment stream only, the spawn key is `(environment, slot * 100000 + episode)` instead of `(environment, slot, episode)`. Episode indices at or above 100000 are refused. The check is not weakened. Finished Can runs are not redone. Square seeds stay 30, 31, and 32, so the frozen random bases still match.
- PDF reference: none. D-029 required distinct reset seeds and said to change the seed rather than ignore a collision. The registered seeds cannot change without a second test read of the random bases.
- Reason: appending another spawn-key field does not separate this pair, because the two keys already hash equal and stay equal when extended the same way. Packing slot and episode into one integer does separate them.
- Consequences: new runs draw different simulator reset integers than they would have under the old key. Methods of one run still share streams. The identity gate is unchanged.
- Deviation from the PDF: no
- Status: active

### D-043: Square matched-KL result; the linear generality stop rule closes
- Date: 2026-12-14, 14:06 PST, after the driver printed `all done` at 14:03 PST. Recomputed from the raw records by `docs/design/checks/linear_generality_audit.py --policy square_e3000`.
- Result: Mean normalized AUC is full mean 0.4975, PSS-style 0.4893, reward-linear 0.5043, random 0.4859. Seeds 30, 31, 32. Every run ended after update 13, past 100,000 steps. The identity gate held. Per-seed numbers and the prediction score are in `docs/results/linear_generality.md`. The sealed Square test states were not read again.
- Reading:
  1. The informed 8-direction means are within 0.05 AUC of full steering. No seed is outside ±0.07.
  2. PSS-style and reward-linear are within 0.05 on every seed.
  3. Prediction 3 is missed. Random is below both informed bases only on seed 32. On seeds 30 and 31 it has the highest AUC. The same miss is already recorded for Can e8000.
  4. Prediction 5 is missed. Informed start-to-final gains lie between −0.08 and +0.02. Every final Wilson interval contains that run's start rate. A 100,000-step budget does not move Square success. The AUC match is a match of flat curves.
  5. Explained variance is 0.564 to 0.623, below the Can band and inside the factor-of-1.5 allowance. KL, actor steps, and the epoch cap match the registration. Random seed 30's clip fraction sits just under 0.06.
- Stop rule: D-037 items 1 to 3 are measured. The consistent statement is that informed 8-direction steering stays within 0.05 mean AUC of full 28-direction steering on Can e5000, Can e8000, and Square. The statements that random frames are slower, and that accessible energy orders these learning curves, hold on Can e5000 and fail on the two later policies. That is the bounded linear result. It does not by itself make a paper, which is the p.15 outcome recorded in `docs/results/NO_GO_REPORT.md`. D-037's nonlinear no-go is unchanged. No further linear run is added to chase the missed random-slower prediction. Phase 2 continues under D-041 as a separate question.
- PDF reference: p.15 (do not force a paper when the picture is inconsistent)
- Deviation from the PDF: no new one. D-041 remains the owner's authorization for the later phase.
- Status: active

---

# Redesigned project (from 2026-12-22)

Entries above this line belong to the first phase and are not edited. They bind new work only where an entry below says so.
"PDF" there means `docs/legacy/REFRAME_Research_Proposal.pdf`.

### D-045: The project is redesigned as an experimental robotics study
- Date: 2026-12-22
- Decision: `REFRAME_REDESIGN.md` replaces the research proposal as the binding specification. The first phase's tracking documents moved unchanged to `docs/legacy/`.
- Reason: owner's instruction. The nonlinear map did not improve robot adaptation, and the project had become more mathematical than the owner wants.
- Consequences: the first phase's results, decisions and sealed test splits stay as they are. Its hypotheses, stop rules and venue no longer bind.
- Status: active

### D-046: CPU-only cloud execution
- Date: 2026-12-22
- Decision: all new work runs on the CPUs of the cloud container. The lab rules (D-001, D-002, D-014, D-015, D-021, D-027, D-040, D-044) do not apply. Large files live under `REFRAME_ROOT`, by default `artifacts/`. Compact results are committed under `results/`, because the container is temporary.
- Reason: owner's instructions ("continue with all on cpu"). There is no GPU.
- Consequences: about 390 simulator steps per second in total limits the matrix. The plan prefers few tasks, enough seeds and a sample-efficient learner.
- Status: active

### D-047: Phase-conditioned steering is the working hypothesis, with a cheap test first
- Date: 2026-12-22, before any new experiment
- Decision: start from the owner's suggested direction. Before any training, measure whether the influential noise directions differ between task phases (gate G1 in `RESEARCH_PLAN.md`). If the gate or the literature check fails, choose one of the listed alternatives.
- Reason: PSS reports that 8 fixed directions already keep at least 97.9% of these policies' response, so the advantage may exist only at smaller dimensions or not at all. The test needs rollouts and policy evaluations only.
- Status: active

### D-048: Fix the learner before comparing interfaces
- Date: 2026-12-22, before any new experiment
- Decision: learner, step budget and hyperparameters are chosen with full 28-direction steering on development seeds, before any reduced interface is trained.
- Reason: in the first phase the learning curves on Can e8000 and Square were nearly flat, so agreement between methods there says little. Tuning on the full baseline avoids favouring the proposed method.
- Status: active

### D-049: From phase-specific directions to gripper against arm directions
- Date: 2026-12-22, after B1, before any training run
- Evidence (registered): G1 passed by its rule on Square, only in the transport phase (gain 0.33, 0.42, 0.24 at k = 1, 2, 4). No cell passed on Can, for either checkpoint. The registered prediction (grasp or place passes; nothing above 0.02 at k = 8) was wrong on both counts: transport passed, and its gain at k = 8 was 0.031.
- Evidence (exploratory, same rollouts, all three policies): outside Square's transport phase, 83 to 98% of the mean response comes from a tenth of the states, those where a tiny change of the noise flips the gripper command. The gripper channel holds 86 to 99% of the raw response in approach, grasp and place, and the leading directions are gripper directions there. When every state counts equally, phase bases on Square gain at most 0.05 over one global basis, and usually nothing. On the two Can policies gains of up to 0.2 remain, mostly in place at k <= 2. So the Square result mainly says that the gripper does not switch during transport.
- Decision: stop pursuing phase-specific bases as the main method. New question: when only a few noise directions can be steered, should they be chosen by raw response (as PSS does, which mostly selects gripper directions) or by a ranking in which arm motion counts too? The gate's threshold and result stay as recorded.
- Reason: a phase method would mostly rediscover when the gripper is active. The new question is narrower, concerns a published method directly, is easy to explain, and is informative whichever way it comes out: gripper timing may be exactly what adaptation needs.
- Next: repeat the exploratory finding on fresh episodes with the published recipe (experiment C1), then train.
- Status: active

### D-050: What happens if the soft actor-critic learner fails gate G2
- Date: 2026-12-22, 13:30 UTC. Written after the four seed-100 runs of B2, while the seed-101 runs were under way with only their untrained starting score seen.
- Evidence so far: with seed 100, full steering ended below the frozen policy in all four settings (start 0.60; end 0.27, 0.13, 0.45, 0.22). The update equations, discounts and time-limit handling were re-read and no error was found. In the runs with discount 0.9975 and target entropy 0 the critic's mean value rose to +71, although no return can exceed 0 apart from a small entropy bonus. This is overestimation by the critic.
- Decision: finish and report all eight runs. If every setting ends below its starting success on average over both seeds, skip the optional 200,000-step continuation, because longer training of a learner that makes the policy worse is a poor use of the budget. Then replace the learner by the first phase's PPO (`reframe/steering/ppo.py`), as experiment B2b in `EXPERIMENTS.md`. If one setting does improve on average, follow the B2 rule as registered.
- Why PPO: its controller starts exactly at the frozen policy, explores with the policy's own noise, and changes by a fixed small amount per update. First-phase records (not re-verifiable here) show full steering going from about 0.45 to 0.63 on this policy in 100,000 steps, over six runs.
- Consequence for the interface: PPO adds a learned shift to the k chosen coordinates of the noise, `w = eps + U mu(s)`, instead of replacing them. The phase label is no longer an input. This also makes the method simpler to explain.
- Not claimed: that soft actor-critic cannot work here. DSRL uses larger networks, more updates and a longer budget.
- Status: active
- Outcome, 14:50 UTC: all eight runs finished. Every setting ended below its start on average (-0.17 to -0.38). The switch to PPO (B2b) applies.

### D-051: PPO with KL 0.01 and 1,024 decisions per update is the learner for every interface; arm-only ranking dropped at k = 4
- Date: 2026-12-22, 16:35 UTC
- Evidence: B2b (`results/b2b_can_ppo/table.json`). Full steering rose from 0.46 to 0.65 on Can, two seeds. Gate G2 passed by its registered rule.
- Decision: use this one setting for all interfaces in B3 and in the confirmatory experiment, so no interface gets its own tuning. It was
  tuned with full steering only, which cannot favour the small interfaces.
- The arm-only interface is left out of the training comparison at k = 4, because it spans the same directions as the balanced one (overlap
  0.997 on Can and 0.9995 on Square, computed from the saved interfaces before any training). H3 is reworded accordingly: raw should
  behave like gripper-only steering.
- Status: active

### D-052: Design of the confirmatory experiment, before B4 to B6 report
- Date: 2026-12-22, 19:44 UTC
- Evidence: B3. The paired difference between balanced and raw varies a lot between seeds (standard deviation 0.072 in AUC), so one task cannot resolve an
  effect of 0.03 with an affordable number of seeds.
- Decision: 10 seeds for balanced and raw, 5 for every other method. The primary estimate averages the difference over the settings for each seed, which
  narrows its interval without adding seeds later. Each setting is also reported alone. All rules are in `RESEARCH_PLAN.md`, section 9.
- Alternative considered: 10 seeds for every method. Rejected, because it would need more than one and a half times the computing for comparisons that carry no main claim.
- Status: active

### D-053: Square leaves the training comparison; a deadline objective is tried as the third setting; the residual baseline is evaluated without exploration noise
- Date: 2026-12-22, 21:46 UTC, before any confirmatory seed was used
- Evidence: B4 failed its rule (full steering lowers Square success from 0.54 to 0.48 in 100,000 steps and to 0.43 in 200,000). B5 passed (precise placement 0.40 to 0.68).
  B6 showed that the residual baseline loses success to its own exploration noise during evaluation.
- Decision: (1) no Square training runs in the confirmatory experiment. The negative result and the Square response analysis (C1, C2) stay in the paper. (2) B7 tests a deadline
  objective on Can e8000 with full steering only. If it passes, it becomes D3. (3) B6b chooses the residual size again, with a noise-free evaluation.
- Reason: comparing directions says nothing where even full steering cannot learn. Two settings would leave the primary interval at about 0.04 to either side. The third change
  can only help a competitor of our method.
- Known bias, to be stated in the paper: both new objectives mostly need different arm motion. If the hypothesis is right they favour the balanced ranking more than
  benchmark success does, and all training results come from one task family (Can).
- Alternatives rejected: tuning the learner on Square until it works (open-ended, and only full steering would be tuned); adding seeds instead of a setting (less breadth for the same cost).
- Status: active

### D-054: New title and the ICML 2027 paper format
- Date: 2026-12-24, 15:36 UTC, at the owner's request
- Decision: the title is "Strongest Is Not Best: The Gripper Hijacks Noise Steering in Diffusion Policies". The manuscript uses the official ICML 2027 style files, unchanged, in `paper/`.
- Rules read on icml.cc on this day: at most 8 pages for the main part (longer papers are rejected); references, impact statement, AI disclosure statement and appendices do not count; one file; anonymous; no acknowledgements and no link to a
  public repository in the submitted version; abstract of four to six sentences; an AI disclosure statement is required and has to say how the tools were used and how the results were checked.
- Consequences: the full results table, the placement figure, the noise-scale table, the robustness details, the learner settings and the soft actor-critic note moved to appendices. The Acknowledgments section became the required disclosure,
  still the only place that mentions AI tools. One sentence in it can only be written by the owner: what they checked themselves.
- Scope of the title: it is about steering very few directions. With eight directions the two rankings do not differ, and the paper says so.
- Status: active

### D-055: Phase three. A broader question, a fast simulator and more policies
- Date: 2026-12-25, 02:45 UTC. Authority: the owner's goal of this day ("keep working and improving the idea and tests ... full control to edit the full project and make everything more significant,
  and the title and paper idea more significant"). The integrity rules of `REFRAME_REDESIGN.md` stay in force. The finished paper of phase two is kept in git (commit 4edd5ab).
- Reason: phase two answers a narrow question on one task family (Can), with 100,000 training steps, and its advantage is gone at eight directions. Half of the noise alone matched the trained controllers on the original task.
- Working question: **which part of a frozen diffusion policy's noise decides the outcome, can that be measured before any training, and does the measurement tell where and how noise steering will work?**
  The rankings of phase two (how strongly noise moves the *action*) are one guess at this. The value of the outcome is what matters, so we measure it directly, by restarting the simulator from the same state with different noise.
- Tools, both new: (1) `reframe/fastsim`, robosuite's control loop in C, about seven times faster; it must agree with robosuite step by step before the first contacts and in success rate over many episodes, or it is not used.
  (2) nine more released DPPO policies: chunks of 1, 8 and 16 steps, two-arm Transport, single-operator demonstrations, U-Nets (`scripts/fetch_checkpoints.py --all`).
- **Stage X, exploratory.** Seeds 300 to 399 only. Free to look, to fail and to change direction; no claim of the paper may rest on these runs, and the paper says that the idea came from them. Everything run is listed in `EXPERIMENTS.md`.
- **Stage Y, confirmatory.** Seeds 400 to 449, unused until a protocol with predictions and pass rules is committed. Settings used for confirmation include policies on which no training was done in stage X.
- The first phase's sealed splits stay closed. Its seeds (0 to 32) and those of phase two (100 to 109, 200 to 209) are not reused for new claims; their published results may be used as development evidence for the new idea.
- Alternatives rejected: adding only a second task to the existing paper (breadth without a larger idea); paid GPUs (not allowed).
- Status: active

### D-056: The idea of the paper: you can only steer what you can predict
- Date: 2026-12-25, 07:40 UTC. Authority: D-055 (owner's goal of 25 December).
- Decision: the paper is rebuilt around one law. For small doses, the share of a noise controller's KL cost that turns into success equals the squared correlation between the episode's outcome and the
  controller's summed score, measured on recorded episodes of the frozen policy (`docs/phase3/THEORY.md`). Working title: **"You Can Only Steer What You Can Predict"**.
- Evidence so far, all exploratory (stage X): on Can the law predicted the success of 14 deployed controllers at 0.3 to 3 nats with a typical error of 1 to 4 points and no fitted number; on Square it predicted that
  nothing helps much, and nothing did; the start explains only 12% to 16% of the variance of success on three policies.
- Dropped as main ideas: a price per nat as a method (LP-DS has it, and it did not help in X6); always taking the best candidate of a critic (it destroyed the policy in X5); the balanced ranking of phase two, which stays as one
  of the controller families the law compares.
- Consequence for the next runs: exploration stays on the three policies already opened (Can e5000, Can e8000, Square td100). The other twelve are **not** analysed before the confirmatory protocol is committed, so that they can test the law. Looked at so far on
  those twelve: frozen success (X1), a few treatments of the Lift policies (X1), and nothing else; four finished blocks of Square td20 (X3) were not analysed.
- Status: active

**Correction to D-056 (25 December 2026, 08:42 UTC).** Two statements above are wrong; the text is left as it was written.

- "Four finished blocks of Square td20 (X3) were not analysed": all blocks of Square td20 had finished at 06:33 UTC, before the decision, and the script had written its
  start share to `results/x3_start_luck/square_dppo_td20_e8000.json`, which was committed at 06:40 UTC. I had not read the number, and no judge was fitted to that
  policy. So for the share of luck in the start, Square td20 is not an untouched policy, and the confirmatory protocol has to say so. For the efficiency law it still is.
- The time of the decision was 07:37 UTC, not 07:40.
- Added at 08:53 UTC: "a few treatments of the Lift policies (X1), and nothing else" is also wrong. Half noise had been measured (200 episodes, seed 300) for six of the
  twelve: the three Lift policies, Can mh, Can ph and Can U-Net. Anything the paper says about half noise on these is therefore a repetition with new seeds, not a first look.

## D-057: the confirmatory protocol of phase three is frozen

- Date: 2026-12-25, 10:26 UTC. Authority: D-055, D-056.
- Protocol: `RESEARCH_PLAN.md`, section 10; analysis with the pass rules: `scripts/stage_y.py`, tested on made-up results in `tests/luck/test_stage_y.py`.
- Fourteen held-back policies judge four hypotheses: the start is the smaller part of luck (H1), the efficiency law predicts controllers that were never run (H2), efficiency tells which policies PPO improves (H3), and choosing by efficiency
  improves the frozen policy (H4).
- The draft allowed slopes from 0.5 to 1.5 for H2. X10 gave 0.90 with an rms error at the level of chance, so the range was narrowed to 0.6 to 1.4 before any seed from 400 on was used.
- The predictions (measurement files) of a policy are committed before any of its controllers is run or trained.

## D-058: one more registered test, the law for controllers trained by reinforcement learning

- Date: 2026-12-25, 22:09 UTC, before any run of Y3 has started. Y1 and Y2a were complete and most of Y2b was known, so H2 already looked like it would pass on judges fitted to recordings.
- Reason: the theory says that the law holds for every small controller, however it was obtained. All controllers tested so far were fitted to recordings. PPO with a fixed noise size learns a pure shift of the noise, so its judge is known exactly.
- **H6.** Over the 32 controllers of Y3 (eight policies, two interfaces, two seeds), scaled to one nat, predicted and measured gains correlate at 0.7 or more, and the slope through zero lies between 0.6 and 1.4: the rule of H2.
  Efficiency is measured on the recordings of Y1 (seed 400), the controllers run on seed 402, 400 episodes each; every prediction is committed before the first of these runs, which `scripts/trained_law.py` checks.
- Expected: 60%. The rehearsal X16 measured efficiencies between 0.002 and 0.019 on Can and zero on Square; if most of the 32 are near zero, noise in the test episodes can push the correlation below 0.7 even if the law is right.
- Every controller is reported. The rules of `RESEARCH_PLAN.md`, section 10, apply. H1 to H5 do not change.
- Secondary analysis, declared on 26 Dec, 05:46 UTC, before any controller of Y4 has run: the registered prediction treats a negative correlation as no change. To first order such a controller loses what its opposite would gain, so the same comparison is also reported with signed predictions. H6 is judged by the registered rule only.
- Status: active

## D-059: two registered tests of how PPO spends its nats

- Date: 2026-12-26, 04:34 UTC. Known at this time: 14 of the 32 runs of Y3 (seed 410 without Square mh). On the policies that decide in every simulator step PPO had made things worse (Can mh 0.51 to 0.35 and 0.52 to 0.03, Can ph 0.78 to 0.63), so H3 will probably fail.
- Observation (post hoc, on these 14 runs and those of X6): the cost of the trained controllers is close to K delta T, with K updates, the KL limit delta = 0.01 per update and T decisions per episode. The distance from the frozen noise grows about linearly with the updates (exponent 1.06 on average), as for steps in unrelated directions.
  Only on Lift e5000, the policy with the highest efficiency, does it grow faster (1.55). On these 14 runs the rule below gives a log correlation of 0.98.
- **H7** (Y5). For the 18 runs that do not exist yet, with predictions committed now: the logarithms of predicted and measured cost correlate at 0.85 or more, and the median ratio on policies other than Lift e5000 lies between 1/2 and 2; the average growth exponent is below 1.3 on these policies and above 1.3 on Lift e5000. Expected: 90% for the cost, 80% for the growth.
  Caveat: 16 of the 18 runs repeat policies that were seen with another seed; only Square mh is new.
- **H8** (Y6). If the damage comes from the size of the walk, a limit per episode should prevent it. With delta set to 30 / (K T), the final success over the 16 runs (four policies, two interfaces, two seeds) is higher than with the usual limit in the paired runs of Y3: the 95% interval of the mean difference, resampling the 16 pairs, lies above zero. Expected: 85%.
  Also reported, without a pass rule: the measured cost (expected median between 15 and 60 nats), and the change against the frozen policy (expected small, within 0.05 on Square, positive on Can).
- The policies of Y6 are all policies of Y3 with K delta T above 100 nats. 30 nats is about what the successful runs on Lift spent (35 and 46). H1 to H6 and their rules do not change.
- Status: active

## D-060: a registered test of steering in rounds on held-back policies

- Date: 2026-12-26, 12:58 UTC, before any run of Y7 to Y9. Known: H1 to H8; the rehearsal X18 on three opened policies. There, predicted and measured gains of the 18 steps correlated at 0.90 with a slope of 0.90. Can e5000 went from 41% to 88%, Hopper from 1,156 to 1,656. Square td100, whose efficiency was zero in the recordings of the frozen policy, still rose from 51% to 58% in four small steps, each predicted, and then stopped.
- Reason: the law is about small steps, and one step of 3 nats gains 0.12 standard deviations on average. After a step, the steered policy is again a frozen policy with Gaussian noise. It can be recorded, a new judge can be fitted, and the law predicts the next step.
  This is the constructive side of the paper: measure, steer, measure again, stop when nothing can be predicted any more.
- **Policies**, chosen by a rule and not by their results in rounds. *Steer*: the six held-back policies whose learned shift had an efficiency with a 95% interval above zero in Y2a (Lift e5000, Lift e8000, Can ph, Can mh, Walker2d, HalfCheetah).
  *Leave*: the held-back policies with a frozen success between 0.25 and 0.9 whose interval includes zero (Can U-Net, Square td20, Square U-Net), where little should happen.
  Left out because of their cost or because hardly anything can change: both Transport policies, Square ph and mh (below 0.2), Lift U-Net (above 0.9).
- **Y7** (`configs/phase3/y7_rounds.json`, `scripts/path.py` exactly as in X18, seed 420): six rounds of 3 nats, 2,048 episodes each, five folds, a last evaluation on 2,048 new starts. `scripts/rounds_judge.py` applies the rules.
- **H9.** Over all 54 steps, the gain predicted before a round and the gain measured after it (in standard deviations of the score before the round) correlate at 0.7 or more, and the slope through zero lies between 0.6 and 1.4. Expected: 80%.
- **H10.** On the six policies of the first group, the total gain after six rounds and the part of it beyond the first round both have a 95% interval (resampling policies) above zero. Expected: 85%.
- Without a pass rule: the group that should be left alone (expected after Square td100: a mean gain between 0 and 0.3 standard deviations, below that of the first group), and the result of a user who stops at the first round whose efficiency interval includes zero.
- **Y8**, a control: the first judge alone at 18 nats, the dose of all rounds together, on the starts of the last evaluation (`scripts/one_big_step.py`). It asks whether recording again is needed. Expected: rounds are better on at least five of the six policies (75%).
- **Y9**, PPO with the same number of simulator steps as the rounds, on the three policies of the first group that PPO was trained on (Lift e5000, Can ph, Can mh), all directions, seed 412. (a) The usual setting, trained for longer.
  (b) A setting that should suit a large budget: about the same number of updates as in Y3 (200), so batches that are 9 to 14 times larger, and a limit of 30 / (K T) per update. **H11.** Averaged over the three policies, the last evaluation of the rounds is higher than that of the better of the two PPO settings (chosen per policy, in favor of PPO), by more than two standard errors.
  Expected: 75%. The configuration is written when the number of steps of the rounds is known, and committed before the runs.
- One seed per policy. The unit of the intervals is the policy. All results are reported, also if the rounds do harm.
- Status: active

## D-061: rounds and long PPO runs are repeated with a second seed

- Date: 2026-12-26, 22:47 UTC. Known: all of Y7 and Y8 (first group). Not known: any result of Y9, whose first evaluation has not happened yet.
- Reason: Y7 and Y9 use one seed per policy. The intervals of H9 and H10 resample policies and episodes, but not the training of the judges or of PPO. A reader cannot see how much a second run would differ. The seeds are not added to rescue
  a result: H9 and H10 have passed, and H11 is judged on Y7 and Y9 as registered, whatever the repetition shows.
- **Y10** (`configs/phase3/y10_repeat.json`): the six policies of the first group again, seed 421, everything else as in Y7. **H12:** the rules of H9 (on the 36 steps) and of H10 hold again for this seed alone. Expected: H10 95%, H9 80%, both 78%.
  Without a pass rule: the difference of the total gain between the two seeds; expected below 0.1 standard deviations on at least five of six policies.
- **Y11** (`configs/phase3/y11_long_ppo_repeat.json`): the six PPO runs of Y9 again, seed 413, same budgets and settings. The rule of H11 is applied a second time to seeds 421 and 413 and, for the paper, to the averages of both seeds. No new hypothesis.
- Order: after Y9. A complete version of the paper is written before the repetition ends, and updated afterwards.
- Status: active

## D-062: a descriptive title

- Date: 2026-12-27, 03:51 UTC. The owner asked for a title like those of most ICML papers.
- **"An Efficiency Law for Noise Steering of Pretrained Diffusion Policies"** replaces the working title "You Can Only Steer What You Can Predict" of D-056. It names the main result (the law) and what it is about. The old title stays in the text as the short form of the idea.
- 03:52 UTC, on the owner's advice: **"An Efficiency Law for Noise Steering of Pretrained Robot Diffusion Policies"**, because all policies control (simulated) robots and the title should not promise more.
- Status: active

## D-063: the paper is rewritten as a robotics paper in standard terms

- Date: 2026-12-27, 04:03 UTC. The owner asked for a focused, normal ICML paper about robot policies, without metaphors (coin flips, luck, price, judge) and side topics.
- New order: introduction, related work, preliminaries, steering efficiency, iterative noise steering (with an algorithm), experiments with one main table, limitations. Registered hypotheses move to a table in the appendix with their outcomes; the main
  text says how many failed. "Judge" becomes critic, "luck" variance, "price" minimum KL cost, "rounds" iterations, "held back" held out. Theory of few directions, choice of a controller and importance sampling move to the appendix.
- Results, numbers and registered rules do not change.
- Status: active

## D-064: a DSRL-style baseline and PPO on more policies

- Date: 2026-12-27, 04:14 UTC. Known: everything up to Y9, the first results of Y10 and X21. Not known: any run of the baseline.
- Reason: DSRL is the best known method for steering the noise of robot policies, and its authors write that they have no "clear way to quantify in advance how much improvement is possible with a given diffusion policy"
  (arXiv 2506.15799, discussion). A robotics reader will ask for a comparison with it. The noise-aliased variant needs about 30 passes through the diffusion policy per training step and a GPU; the SAC variant, which the authors use for
  Transport with networks of 128 units, runs on this machine.
- Implementation: `reframe/luck/dsrl_sac.py`, after their released code and settings; the differences are listed there. It is called "DSRL-style (SAC)" in the paper.
- **X22** first, on a development policy, to test the implementation and choose between the two noise limits of the authors. Then, registered separately before it starts, the comparison on held-back policies with the simulator steps
  of the rounds, and PPO with these steps on the policies of the first group where it is missing (Lift e8000, Walker2d, HalfCheetah).
- Every outcome is reported, also if DSRL-style training is better than the rounds.
- Status: active

## D-065: PPO with equal simulator steps on the rest of the first group (H13)

- Date: 2026-12-27, 04:20 UTC. Known: H11 (rounds better than PPO by 12.8 points on Lift e5000, Can ph and Can mh together, PPO better on Lift e5000), all rounds of Y7. Not known: any PPO run on Lift e8000, Walker2d or HalfCheetah.
- Reason: H11 covers three of the six policies on which the rounds are recommended. Two of the missing ones are walking robots with a reward in every step, where PPO is known to be strong, so this is the harder half of the comparison.
- **Y12**: the two settings of Y9 (usual; large batches with a limit of 30 / (K T)), the simulator steps that the rounds of Y7 recorded, seed 412, 400 test episodes. On the walking robots PPO is rewarded in every step
  (divided by 100 times the average reward per step of the frozen policy), and falling ends the episode for the learner. Nothing is tuned for them.
- **H13**: over Lift e8000, Walker2d and HalfCheetah, the last score of the rounds (Y7) is higher than that of the better PPO setting, on average by more than two standard errors, in standard deviations of the frozen outcome.
  Expected: 45%. PPO may well win on the walking robots; then the paper says that the rounds are the better choice for sparse success rewards and long horizons, not in general.
- The table of the paper shows all six policies, whatever comes out.
- Status: active

## D-066: robot policies that see through a camera (H14, H15)

- Date: 2026-12-27, 04:54 UTC. Known: the success of the three frozen policies on 48 episodes each (X23). Not known: anything about steering them; no critic has been fitted to any of their episodes.
- Reason: the largest limitation of the paper is that every policy observes low-dimensional simulator states. DPPO also releases policies that see a 96 x 96 image (wrist camera for Lift and Can, front camera for Square) and the
  arm's own state. The owner asked for a paper about robot policies; this makes it apply to visuomotor ones.
- How: the policy network is an image encoder followed by a diffusion MLP. `VisionSim` renders the camera after every decision with robosuite's renderer, runs the encoder once, and returns the 137 numbers that enter the MLP. The
  rest of the pipeline is unchanged. Tests show the same images as robosuite and the same features and predictions as the released code. The reflection in the floor (one percent) is not drawn, which saves four fifths of the time.
- **Y13**: the rounds with the settings of Y7 on all three policies, seed 422. No policy is left out, although Square (about 12%) lies below the range of 25 to 90% used for Y7.
- **H14**: the total gain after six rounds, in standard deviations of the frozen outcome and averaged over the three policies, is larger than two standard errors, and so is the gain of at least two of the three. Expected: 80%.
- **H15**: over the 18 steps, the rule of H9 (correlation at least 0.7, slope between 0.6 and 1.4). Expected: 40%, because the gains of Can and Square will be small.
- Expected scores: Lift 81 to 95%, Can 88 to 93%, Square 12 to 15%.
- Status: active

## D-067: confront DSRL's published results; reuse all rollouts

- Date: 2026-12-27, 05:22 UTC.
- Problem: the published learning curves of DSRL (arXiv 2506.15799, Figures 3 and 4; read off the figure) end near 96% on Can after 1.3 million simulator steps, 97% on Square after 3 million, and 3,000 on Hopper after 1 million. Can e5000,
  Square td100 and Hopper are the same released policies that we use for development. Our iterations end at 88%, 58% and 1,656 with 2 to 9 million steps. Beating PPO is therefore not enough: a paper that recommends our algorithm must say how it
  compares with DSRL, and the algorithm should be better.
- Offline check first (no simulation, recordings of development policies): learning the noise scale in addition to the mean raises the efficiency on Hopper (0.056 to 0.063), not on Can (0.050 to 0.048) or Square (0.003 to 0.001).
- Main weakness of our algorithm: every iteration learns from its own rollouts only and forgets the rest. Robot and frozen policy never change, so what a noise vector does in a state stays true. A decision recorded under an
  earlier controller can be reused with the weight p_now(x | s) / p_then(x | s), which stays close to one because every step is small. This allows many short iterations.
- X24 tests this on development policies. X22 tests our DSRL-style baseline beside it, so that both are compared in the same simulator with the same number of steps.
- Y10 to Y13 wait. They were planned with the first version of the algorithm. Their results stay registered; runs that have started will be finished or reported as unfinished. If the new version is better on the
  development policies, it is registered for the held-out policies with new seeds, and the first version is reported as an ablation.
- Status: active

## D-068: the critic chooses among action candidates

- Date: 2026-12-27, 06:31 UTC.
- What was known: critics on actions have two to six times the efficiency of a mean shift in noise space on all Can and Lift policies (Table 5 of the paper; 0.111 against 0.050 on Can e5000 in X25). Distilling such a critic into a
  Gaussian controller loses the difference. X24: with reuse of old rollouts the mean shift levels off at 83 to 86% on Can e5000.
- Decision: test the controller that keeps the whole critic. The frozen policy proposes 32 action chunks, and candidate i is executed with probability proportional to exp(sum of lam_k Q_k(s, a_i)).
- Reasons: (1) The step with the highest efficiency has the largest predicted gain. (2) Q(s, a) is learned by plain regression on all recorded decisions; no importance weights are needed, because neither robot nor frozen policy change.
  (3) The robot only executes actions that the pretrained policy proposes. (4) The efficiency law holds as before; the noise of a decision is the candidate set together with the choice.
- Price: 32 instead of one action chunk are computed per decision, in one batch.
- Related: choosing among samples of a diffusion policy with a Q-function is known (IDQL; V-GPS). New are the small steps with a predicted gain, and that the critic improves with the rollouts of the improving policy.
- Status: active

## D-069: the final algorithm, and its test on held-out policies (H16 to H19)

- Date: 2026-12-28, 02:34 UTC.
- **Final algorithm:** the variant `pull` of X47, chosen by the rule registered with X47 and X48 (criterion 1.947, stable on Hopper, Square td100 and Can e5000; `results/choice.json`). In short: 32 action candidates per decision, drawn around a
  learned mean and chosen by a critic; 64,000 simulator steps per iteration; the critic is three networks with the factors 0.5, 0.8 and 0.95 of the advantage estimate and learns from all rollouts; the efficiency of the direction of the step is
  measured decision by decision on left-out rollouts of the newest iteration; the budget of a step follows from it so that each nat must bring at least 1% of a standard deviation, also for the distance from the frozen policy; on tasks with a success
  rate no step is larger than the one that predicts certain success; a step that measurably lowers the score is undone. Less noise for the finished controller did not help (X45) and is not included.
- **Nothing is changed any more for the held-out policies.** All settings are the same for every robot. If something fails, it is reported as a failure.
- **Y14:** the nine held-out policies of Y7 (Lift e5000 and e8000, Can ph, Can mh, Can U-Net, Square td20, Square U-Net, Walker2d, HalfCheetah), seeds 430, 431 and 432, 1.0 million simulator steps for each run. PPO in the two variants of Y9
  (usual; large batches with a limit per episode) with the same number of steps and seeds. The final controllers are scored on 1,024 new initial states that no run has seen. Rules in `scripts/judge_y14.py`, written before any run:
  - **H16:** our final score minus that of the better PPO variant (chosen per policy, in favor of PPO), in standard deviations of the frozen outcome and averaged over the nine policies: the 95% interval over policies lies above zero. Expected: 85%.
  - **H17:** no policy ends below the frozen policy by more than two standard errors, and at least seven of nine end above it by more than two. Expected: 85%.
  - **H18:** over all steps, predicted and measured gains correlate at 0.6 or more, with a slope between 0.3 and 1.0. Expected: 70%. (Seen on the development policies, `law` and `pull` of X47, 23 steps: 0.75 and 0.49.)
  - **H19:** on at least eight of nine policies the mean of the last four iterations is within 5 points of success or 5% of return of the best four in a row. Expected: 75%.
- Known about these policies: the frozen scores, the results of version 1 (Y7: for example Can mh 78.2%, Walker2d 3,342), PPO with more steps on three of them (Y9), and the published curves of DSRL and DPPO for three of them. One
  design choice was informed by them: the critic on actions (D-068) was tried because its efficiency on rollouts of the frozen policy was higher than that of a mean shift on all Can and Lift policies, held-out ones included. That was a measurement on
  the frozen policies, not a steering result. Every later choice (step size, learner, averaging, undoing, pull) used the development policies only. The paper has to say this.
- Expected final scores: Lift e5000 99%, Lift e8000 99.5%, Can ph 96%, Can mh 88%, Can U-Net 80%, Square td20 50%, Square U-Net 40%, Walker2d 3,700, HalfCheetah 4,300. DSRL's published curves end higher on Walker2d (4,066) and HalfCheetah (4,664);
  we expect to stay below them there and to be level on Lift.
- The runs go in the order of the seeds, our algorithm and PPO side by side, so that an early end would still leave complete seeds.
- After Y14: ablations on the development policies, and the camera policies with the final algorithm.
- Status: active

## D-070: does the efficiency of the frozen policy tell how much steering will bring? (H20)

- Date: 2026-12-28, 02:49 UTC.
- Reason: the introduction of the paper starts from the sentence of the DSRL paper that there is no way "to quantify in advance how much improvement is possible with a given diffusion policy". H18 tests single steps. The question of a user is another one: is
  this policy worth training a controller for? Y14 can answer it without additional runs.
- **H20:** over the seven held-out manipulation policies, the efficiency measured on 3,072 rollouts of the frozen policy (Y2, `results/y2_law/`, the larger value of the critic on actions and the mean shift, because the final controller uses both) and the share of
  the failures removed by the final algorithm, (final - frozen) / (1 - frozen), averaged over the seeds and measured on the 1,024 new initial states, have a Spearman correlation of at least 0.7. (With seven policies, 0.71 is significant at 5%, one-sided.)
- The share of failures is used and not standard deviations, because the policies start between 31 and 93% and the best ones have little left to gain. Walker2d and HalfCheetah have no such limit and are reported beside it.
- The efficiencies, all known since 26 December: Lift e5000 0.210, Lift e8000 0.031, Can ph 0.026, Can mh 0.020, Can U-Net 0.0039, Square U-Net 0.0029, Square td20 0.0002; Walker2d 0.021, HalfCheetah 0.010.
- What was seen of Y14 before this entry: Lift e5000 with seed 430 up to 0.09 million steps (75.4, 95.3, 96.9%), nothing of the others. Version 1 on the same policies (Y7) removed 91, 94, 66, 49, 19, 0 and 7% of the failures in the order above, a rank correlation of
  0.93. So H20 asks whether a relation that was found with version 1 holds for the final algorithm with new seeds; it was not a hypothesis then. H3, the same question for PPO, failed.
- Expected: 85%.
- Status: active

## D-071: the camera policies with the final algorithm (H21, H22) instead of version 1 (H14, H15)

- Date: 2026-12-28, 03:05 UTC.
- Y13 was registered with version 1 of the algorithm (D-066). It never ran. The final algorithm is better in every respect that we measured, so testing version 1 on the camera policies would answer a question that nobody has any more. **Y13, H14 and H15 are withdrawn without a
  single rollout of a steered camera policy.**
- **Y15** replaces it: the final algorithm with exactly the settings of Y14 on the same three released image policies (Lift, Can, Square), seeds 440, 441, 442, 1.0 million simulator steps each; PPO in both variants with the same steps and seeds; all final controllers, the
  frozen policy and the frozen policy with noise scales 0.7 and 0.5 on 1,024 new initial states (seed 45000). The critic sees what the diffusion network of the policy sees, 128 visual features and the arm's own state, never the poses of objects.
- **H21:** our final score minus the frozen one, in standard deviations and averaged over the three policies, is larger than two standard errors, and so is the gain of at least two of the three. Expected: 90%.
- **H22:** over all steps, predicted and measured gains correlate at 0.6 or more with a slope between 0.3 and 1.0. Expected: 55%, because there are few steps and Square starts near 12%.
- The comparison with PPO is reported without a pass rule, because three policies are too few for an interval over policies.
- Known: the success of the frozen policies on 48 episodes (81, 88 and 12%), and that the program runs: a test with 32 rollouts per iteration on Lift made no step. The number of decisions per episode, which the KL limit of the second PPO variant needs, is measured first on 64 rollouts of
  the frozen policies (exploratory seed 357, `results/y15_lengths.json`).
- Expected scores: Lift 97%, Can 96%, Square 20%.
- Status: active

## D-072: the repetitions of version 1 are stopped (Y10, Y11, Y12); H12 and H13 stay undecided

- Date: 2026-12-28, 03:10 UTC. Known: two of the six repeated policies of Y10 are finished, Can ph 93.9% (seed 420: 92.5%) and Lift e5000 97.6% (97.9%); Can mh stopped in iteration 6 of 7. Y11 was stopped during its first runs. Y12 never started.
- Reason: Y10 to Y12 repeat version 1 of the algorithm with a second seed and add PPO runs with its large budgets (up to 12 million steps). The paper now proposes the final algorithm, and Y14 tests it with three seeds and with PPO at an equal budget on all nine
  policies. The remaining runs would take about two days on the four cores that Y14, Y15 and X49 need.
- **H12 and H13 are neither passed nor failed. The paper lists them as registered and stopped.** Nothing seen in the finished part speaks against them. The results that exist stay in `results/y10_repeat/`.
- H9, H10 and H11 stay as judged: they are statements about version 1, which moves to the appendix as the earlier version.
- Status: active

## D-073: the comparison with PPO uses the controller that our algorithm has after at most 1.0 million steps

- Date: 2026-12-28, 03:57 UTC. Known: one of the 27 runs of our algorithm in Y14 is finished (Lift e5000, seed 430, 99% success in its last iterations) and both PPO runs for the same policy and seed (their own evaluations at the end: 99.0% and 97.5%). No
  final controller has been scored on the reference states.
- Problem: D-069 promises 1.0 million steps for every run and PPO "with the same number of steps". A run of our algorithm checks its budget only between two iterations. It therefore trains on up to 64,000 steps more than PPO (1,046,273 in the finished run)
  and then collects one more iteration, which measures the last controller and may still undo the last step. PPO stops at 1.0 million.
- Decision: H16, H17, H20, H21 and the main table use the controller that our algorithm had chosen at the last iteration boundary before 1.0 million steps (`within` in `scripts/final.py`). This is what the algorithm would have returned with a strict budget.
  The controller at the very end of a run is scored on the same states as well (`ours_end`), and its average difference from the first one is reported.
- The change can only take data away from our method. The runs, the algorithm, the hypotheses, their rules and the scoring seeds stay the same. The same holds for Y15.
- Status: active

## D-074: a bootstrapped critic is tried on the development policies; Y14 waits, but it will be completed

- Date: 2026-12-28, 07:08 UTC. Known of Y14: seed 430 on Lift e5000 (99.6% at the end), Can ph (97.9%), Can mh (66.7%), Walker2d (3,487) and most of HalfCheetah (about 4,100 of 3,690 at the start), and PPO with seed 430 on the first four. Our algorithm is ahead of
  PPO on all of them, but DSRL's published curves end higher on Walker2d and HalfCheetah, and on Can mh ten steps were predicted to gain 3.3 standard deviations and gained nothing.
- What followed from it: X51 (is the measurement biased?) and X52 (does a bootstrapped critic predict more?), both on recorded rollouts of development policies. The answer of X52 so far is clear: the efficiency of a bootstrapped critic is several times as high.
- Decision: a version with this critic (X53) is developed on the development policies only. If it is chosen by the rule of X47, it gets a registered test of its own on the held-out policies, with new seeds, three seeds per policy and all baselines.
- **What the paper has to say about it:** the held-out policies are no longer untouched for the new version. The reason to look for a better critic came from comparing the results of Y14 with published curves on held-out policies, and the change of the time unit
  (discount and trace per simulator step instead of per decision) from the bad predictions on Can mh. No setting is tuned on them.
- **Y14 is not cancelled.** Its remaining runs of our algorithm go to the end of the queue and are completed before the paper is submitted, and H16 to H20 are judged as registered. The PPO runs of Y14 serve both versions and continue now. Y15 and X49 wait for the
  choice, because they are about the algorithm that the paper proposes.
- Status: active


## D-075: the final algorithm (version 5), and its test on all 14 held-out policies (Y16, H23 to H27)

- Date: 2026-12-28, 18:21 UTC.
- **Final algorithm:** the version of X56, chosen by the rule registered with X58: criterion 2.0325, stable on Hopper, Square td100 and Can e5000 (X53 2.001, version 4 1.947). X58, whose critic had won the benchmark, would have needed at least 2.0225. Its last
  two runs still had 0.07 and 0.11 million steps to go when this was written, and with a success rate of 100% from there on it would reach 2.0219 (Hopper 2.234, Square td100 at most 1.767, Can e5000 at most 2.065). The two runs finish and are reported. **My prediction that the winner of the
  benchmark would also win the complete runs (55%) was wrong.** One run per robot cannot separate the two: X58 is ahead on Hopper at the end (3,020 against 2,947) and behind on Square on the way. The benchmark does separate both from the critic of version 4 and from short training.
- In short: 32 action chunks per decision, drawn around a learned mean and chosen by a critic; 64,000 simulator steps per iteration; the critic is three networks, trained by temporal differences on all rollouts with next actions of the present
  controller; the efficiency of the direction Q - bL is measured on the newest rollouts before the critic learns from them; it sets the KL budget of the step (constant 5,000, never more than what already predicts certain success); a step that measurably
  lowers the score is undone. Discount and trace count simulator steps, not decisions.
- **Nothing is changed any more for the held-out policies.** All settings are the same for every robot. If something fails, it is reported as a failure.
- **Y16:** all 14 held-out policies, seeds 450, 451 and 452, 1.0 million simulator steps for each run (`configs/phase3/y16_ours.json`). PPO in the two variants of Y14 with the same number of steps: the runs of Y14 for its nine policies, and new ones for the other five
  (seeds 430 to 432, `configs/phase3/y16_ppo.json`). All final controllers, the frozen policy, the frozen policy with noise scales 0.7 and 0.5, and version 4 on its nine policies are scored on the same 1,024 new initial states (seed 46000,
  `configs/phase3/y16_final.json`). Rules in `scripts/judge_y14.py y16`, written before any run:
  - **H23:** our final score minus that of the better PPO variant (chosen per policy, in favor of PPO), in standard deviations of the frozen outcome and averaged over the 14 policies: the 95% interval over policies lies above zero. Expected: 93%.
  - **H24:** no policy ends below the frozen policy by more than two standard errors, and at least ten of 14 end above it by more than two. Expected: 80%.
  - **H25:** over all steps, predicted and measured gains correlate at 0.6 or more, with a slope between 0.6 and 1.4. Expected: 70%. (Seen on the development policies: 53 steps of X53, X56 and X58, correlation 0.70, slope 0.92.) The range is stricter than that of H18 (0.3 to 1.0), because the
    efficiency is now measured on rollouts from which the critic has not learned.
  - **H26:** on at least twelve of 14 policies the mean of the last four iterations is within 5 points of success or 5% of return of the best four in a row. Expected: 80%.
  - **H27:** over the twelve manipulation policies, the efficiency of the frozen policy as in H20 (Y2, the larger value of the critic on actions and the mean shift) and the share of the failures removed have a rank correlation of at least 0.503, the one-sided 5% value.
    Expected: 60%. The new critic finds more signal than the critics of Y2, so policies with a measured efficiency near zero, such as Lift U-Net and Square td20, may improve a lot.
- **What is known about these policies.** Nine of them are not new: the frozen scores, version 1 (Y7), and version 4 with seed 430 on five of them (Y14: Lift e5000 99.6%, Can ph 97.9%, Can mh 66.7%, Walker2d 3,487, HalfCheetah 4,225 at the end), PPO with seed 430 on
  Lift e5000, Lift e8000, Can ph, Can mh, Walker2d and HalfCheetah, and the published curves of DSRL and DPPO on three. The search for a better critic was motivated by these results (D-074). On the other five (Lift U-Net, Square mh, Square ph, Transport U-Net, Transport MLP) only the frozen policy and
  single small steps (Y2) and short PPO runs (0.2 million steps, all but Lift U-Net and Transport) were ever run. All settings of version 5 come from recordings and runs of the four development policies. The results are reported for all 14 policies and separately for the five.
- Expected final scores: Lift e5000 99.5%, Lift e8000 99.8%, Lift U-Net 99%, Can ph 98.5%, Can mh 90%, Can U-Net 94%, Square td20 60%, Square U-Net 60%, Square mh 40%, Square ph 20%, Transport U-Net 20%, Transport MLP 4%, Walker2d 3,900, HalfCheetah 4,500.
- The runs go in the order of the seeds, so that an early end would still leave complete seeds.
- **Y15 is amended before any run of our algorithm on a camera policy:** it uses version 5 with exactly the settings of Y16 instead of version 4. H21 and H22, the seeds (440 to 442), the scoring seed and the PPO runs stay as registered in D-071. H22 keeps its range of 0.3 to 1.0,
  although version 5 has a slope near one on the development policies; a slope above 1.0 would count as a failure of H22.
- **Y14** is completed as registered with version 4 at the end of the queue. **X49** (ablations of version 4) is dropped: one run had started (`no_undo` on Hopper) and was stopped unfinished; it has no result. The ablations of version 5 are X59.
- Status: active

## D-076: an undefined correlation counts as zero (a correction in Y16 before any Transport run)

- Date: 2026-12-28, 18:41 UTC. Known of Y16: nothing; Lift e5000 and Can mh (seed 450) are in their first iterations.
- Found in a trial with five rollouts on a camera policy (`tiny_img`, seed 399, deleted): if all rollouts that measure the efficiency end the same way, the outcome has no variance and the correlation is not defined. The code then divided by a tiny number.
  The step that followed had almost no nats, because the limit at certain success catches it, but the prediction written down for it was 100% success.
- Where it can happen: only in the first iteration, where half of the rollouts measure; later the variance of all rollouts is a factor of the budget and makes it zero. Transport MLP succeeds in 2% of its rollouts and has 128 of them in the first iteration, so the chance is
  about 27% per run. For Transport U-Net it is 0.2%, for all others below 0.01%.
- Second case, found the same way at 20:59 UTC: if none of the 128 first rollouts succeeds (Transport MLP, about 7% per run), the standard deviation of the frozen policy's outcome is zero, and the program divided by it and stopped. The standard deviation then comes from the first
  iteration with both outcomes, which still runs the frozen policy because no step was taken before (`frozen_sd`; the same in `scripts/judge_y14.py`).
- Correction (`defined` in `scripts/steer.py`): no variation, no measured efficiency, no step. **Nothing else changes, and no run in which the outcome varied is affected.** Runs that had already started may go on with either copy; they are not Transport runs.
- Also changed, without any effect on results: the rollouts of an unfinished iteration are kept, so that a run that is stopped at the two-hour limit does not repeat them (`saved`). A trial with an interruption gave the same history as one without and as the old copy.
- Status: active

## D-077: do the predictions hold for small steps? (H28, on seeds that have not started)

- Date: 2026-12-28, 22:32 UTC. Known of Y16: seed 450 on Lift e5000, Can mh, Walker2d and HalfCheetah (finished), seven iterations of Square U-Net, five of Square mh, one of Square td20. Nothing of seeds 451 and 452.
- What was seen: 29 steps so far. The 27 steps of at most 20 nats are predicted well (correlation 0.87, slope 0.83). The two others, 195 nats on Walker2d and 220 on HalfCheetah, were predicted to gain 3.9 and 7.2 standard deviations and gained 1.3 and 0.6. With them the slope is 0.15.
  **H25 will therefore probably fail its slope criterion. It stays as registered, and its outcome is reported whatever it is.**
- The law is a statement about small steps, and the paper says so. Whether that is the reason for the bad predictions can be tested on new data.
- **H28:** over all steps of at most 30 nats in Y16 with seeds 451 and 452, on all 14 policies, predicted and measured gains correlate at 0.6 or more, with a slope through zero between 0.6 and 1.4. The limit of 30 nats was chosen after seeing seed 450, where no step lies between 20 and 194 nats;
  seed 450 therefore does not count for H28. Code: `small` in `scripts/judge_y14.py`.
- Expected: 60%. On the development policies (X53, X56, X58) the 49 steps of at most 30 nats have a slope of 0.95 but only a correlation of 0.54, because most of these gains are smaller than the error of a measurement (0.07).
- The algorithm is not changed. An upper limit for a step would be an obvious idea after these two steps, but it would be a choice made on held-out policies.
- Status: active

## D-078: is the step size of the rule better than a fixed one on the held-out policies? (H29, H30, stage Y17)

- Date: 2026-12-30, 14:12 UTC, before any run of Y17.
- What was seen: in the ablations X59 (development policies, seed 351), steps of a fixed size of 12 nats made the robot significantly worse, so that they were undone, in 5 of 17 iterations on Can, 4 of 17 on Square and 2 of 16 on Hopper; full steps in 6, 5 and 1.
  With the rule none was undone, in both development seeds on these three policies. The final scores differ less: Can 91.2 against 96.8%, Square 88.1 against 91.6%, Hopper 3,071 against 2,947. In the 14 held-out runs of Y16 with seed 450, none of 241 iterations was undone.
- The paper says that the efficiency should set the size of a step. Three development policies are a weak basis for this. **Y17 repeats the algorithm with fixed steps of 12 nats once on all 14 held-out policies**, with seed 450, so that the first iteration is identical.
  12 nats is a fair opponent: it was the best of the tested sizes for the first step on Can (X60) and close to the best on Square.
- **H29:** on at least eight of the 14 policies the run with fixed steps has more undone iterations than the run with the rule, and on no policy fewer. **H30:** the score averaged over the whole run is higher with the rule (95% interval over the policies above zero).
  The final controllers are compared on the initial states of Y16 without a hypothesis.
- Expected: H29 85%, H30 40% (on the development policies the averages differ by only 0.03 standard deviations). No expectation of a clear difference in the final scores.
- Known weakness: a variant that takes a step in every iteration has more occasions to be undone by chance than one that takes about five steps in 16 iterations. H30 does not have this problem.
- Code: `scripts/stage_y17.py`, tests in `tests/luck/test_stage_y17.py`. One seed; no more seeds will be added, whatever comes out.
- Status: active

## D-079: does the efficiency rule do more than take smaller steps? (H31, H32, stage Y18)

- Date: 2027-01-02, 19:15 UTC, before any run of Y18.
- What was seen: all runs of our algorithm in Y16 and of the fixed steps in Y17. In Y16 the rule takes no step in 67% of the iterations and 5.1 nats on average over all iterations; the fixed steps of Y17 have 12 nats. H29 (26 of 237 iterations undone against none of 241) therefore does not separate two explanations: the rule uses the
  measured efficiency, or it only moves less.
- A first answer from the recorded runs of Y17 (post hoc, 19:14 UTC): 12 nats were used in every iteration there, whatever the measured efficiency. In the 39 iterations in which the rule would have moved, the step gained 0.055 standard deviations (standard error 0.024) and 3 steps (8%) were undone.
  In the 158 iterations in which the rule would not have moved, the gain was -0.005 (0.019) and 23 steps (15%) were undone. Per policy, the difference of the gains is 0.067, interval -0.012 to 0.156. The measurement seems to carry information, but this is not significant. Measurement error accounts for most of the variance of the
  measured correlations.
- **Y18 repeats the algorithm with fixed steps of 5 nats once on all 14 held-out policies**, seed 450, everything else as in Y17. This opponent knows the average step of the rule, which one could not know before.
- **H31:** on at least five of the 14 policies the run with steps of 5 nats has more undone iterations than the run with the rule, and on no policy fewer (probability 0.03 if both directions are equally likely). **H32:** the score averaged over the whole run is higher with the rule (95% interval over the policies above zero).
- Reported without a hypothesis: the final controllers on the initial states of Y16, and the split above for the steps of 5 nats.
- Expected: H31 50%, H32 20%.
- What follows: if H31 passes, the paper says that the efficiency makes training safer than equally large fixed steps. If H31 fails, the paper says that small steps are what makes training safe, and that the contribution of the rule is to give their size without tuning. The abstract and the introduction are changed accordingly. Neither outcome changes
  the algorithm.
- Code: `scripts/stage_y18.py`, tests in `tests/luck/test_stage_y18.py`. One seed; no more seeds will be added, whatever comes out. Cost: about 60 core hours, so the last results come about 15 hours later than planned.
- Status: active
