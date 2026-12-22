<!--
REFRAME redesign: binding research specification.
Given by the project owner on 2026-12-22. Everything below the line is the owner's text, verbatim.
Do not edit it. Later owner instructions and any interpretation of this text go in GOAL.md and DECISIONS.md.
-->

# REFRAME redesign: binding specification

---

You are taking over my existing robotics research project, REFRAME.

Repository: https://github.com/rishabht22/reframe

I am running Claude Code through the desktop application's cloud environment. I am not using the ICON Lab server for this new research phase.

Save the complete instructions below into a new root-level file named REFRAME_REDESIGN.md. This file will become the binding research specification for the new project direction.

Read and understand the instructions, inspect the repository, and prepare the persistent research documents. I will activate the persistent execution goal separately using /goal.

# 1. Overall objective

Completely redesign REFRAME into a novel, realistic, experimentally focused robotics research project.

You have permission to fundamentally change:

- The central research question.
- The proposed method and architecture.
- The research hypotheses.
- The mathematical framework.
- The experimental design.
- The manuscript.
- The repository structure.
- The intended publication venue.

The original REFRAME_Research_Proposal.pdf is now historical material. It is no longer the binding specification for new research.

This authorization supersedes previous project instructions that require preserving the original theoretical research direction.

Preserve historical results, failed experiments, research integrity records, and previous scientific decisions. Do not retroactively modify them.

# 2. My expectations as a researcher

I am an undergraduate EECS student at UC Berkeley.

I want a meaningful and original research paper that is realistic for someone at my stage of education.

It does not need to introduce a groundbreaking new mathematical theory or solve a fundamental problem in robotics.

A relatively simple, novel method supported by thorough and carefully controlled experiments is completely acceptable.

I want to understand, explain, present, and defend the entire project myself.

The current REFRAME project has become unnecessarily mathematical. I want it to become an experimental robotics and robot learning project.

Prioritize:

- A useful research question.
- A clear and manageable research contribution.
- Real robotic manipulation experiments in simulation.
- Strong baselines.
- Sample efficiency.
- Experimental depth.
- Reproducibility.
- Understandable methodology.
- High-quality robotics-oriented figures.
- Honest analysis.

Do not confuse mathematical complexity with scientific quality.

# 3. Existing project and its limitations

Inspect the live repository. The main branch snapshot previously reviewed was:

cc03e04dee8581d4a0f846f512da06341195354f

REFRAME originally investigated whether nonlinear Gaussian-preserving transformations of diffusion-policy noise could improve online reinforcement learning.

Its basic approach was:

1. Start with a pretrained, frozen diffusion policy.
2. Represent robot action generation using Gaussian noise.
3. Transform the noise space.
4. Train a small latent steering policy.
5. Compare the transformed interface against linear steering.

The project developed extensive theory around Gaussian-preserving transformations, local reward gradients, accessible energy, KL constraints, normal-score bounds, nonlinear representations, and synthetic counterexamples.

I no longer want these theoretical topics to dominate the project.

Important existing findings:

- On Can e5000, the trained nonlinear map achieved a held-out accessible-energy gain of -9.7%, with a 95% interval of [-22.0%, +4.9%], against the validation-selected linear basis.
- The corresponding matched-KL learning experiments did not establish that the nonlinear map improved adaptation.
- A synthetic fitting gate succeeded in only 5 of 60 datasets with a 30% ideal gain.
- Informed eight-dimensional steering performed similarly to full 28-dimensional steering in several experiments.
- Accessible energy did not consistently predict downstream learning performance.
- Square success remained approximately flat under the nominal 100,000-step training budget.
- Positive nonlinear results primarily came from synthetic rewards, bandits, and simplified closed-loop tracking systems.

The existing nonlinear method has not demonstrated a meaningful improvement in robotic manipulation.

Do not conceal these results. Use them to motivate a better research direction.

Important existing infrastructure:

- Robomimic and robosuite manipulation environments.
- MuJoCo simulation.
- Lift, Can, and Square tasks.
- Released DPPO and DSRL checkpoints.
- Frozen diffusion-policy inference.
- Observation and action normalization.
- Environment snapshot and restoration.
- Reward registries.
- Trajectory and source-state collection.
- Advantage estimation.
- Linear steering bases.
- PPO-based latent adaptation.
- Experiment and evaluation utilities.
- Statistical analysis tools.
- An existing LaTeX manuscript.
- Extensive tests.

Read the relevant documents:

- AGENTS.md
- GOAL.md
- RESEARCH_PLAN.md
- PROGRESS.md
- DECISIONS.md
- EXPERIMENTS.md
- CLAIM_AUDIT.md
- REVIEWER_CRITIQUE.md
- ICML_READINESS.md
- claim_manifest.json
- docs/handoff/
- docs/environment/
- docs/results/
- docs/literature/
- docs/phase2/
- paper/

Inspect the implementation in reframe/, configs/, scripts/, and tests/.

Reuse useful infrastructure. Do not rebuild everything unnecessarily.

# 4. New research direction

Reconsider the entire project around a practical robot learning question.

My preferred general direction is:

How can pretrained diffusion-based robot policies be efficiently adapted to new manipulation objectives without retraining the entire policy?

Possible research questions include:

- Can structured latent steering improve adaptation efficiency?
- Can a compact adaptation interface reuse knowledge from previous robot interactions?
- Can the physical stages of manipulation help determine where to steer a pretrained diffusion policy?
- Under what circumstances does restricting adaptation improve or harm learning?
- Can a learned adaptation interface transfer across related manipulation objectives?

Choose one narrow, meaningful research question.

The final paper should have one central contribution, supported by a cohesive experimental investigation.

You are not required to retain the original nonlinear transformation method.

# 5. Suggested research contribution: phase-conditioned steering

One potential starting direction is task-phase-aware adaptation of frozen diffusion policies.

Consider a robot picking up a can and placing it into a target region.

Its behavior consists of stages such as:

- Approaching.
- Grasping.
- Transporting.
- Placing.

The corrections useful during grasping may differ from those useful during placement.

A fixed low-dimensional steering interface may be unnecessarily restrictive when used throughout the episode.

A possible REFRAME redesign is a small phase-conditioned steering interface.

Instead of constructing one global steering basis, construct multiple compact steering bases associated with different manipulation stages.

At each step, use the robot's current observation or phase representation to choose the appropriate steering interface.

The pretrained diffusion decoder remains frozen.

A small adaptation actor learns how to steer that decoder toward a new objective.

Start with the simplest scientifically meaningful implementation.

For example:

- Identify phases using available robot observations.
- Construct a compact source-learned steering basis for each phase.
- Freeze the steering bases.
- Train the downstream adaptation actor.
- Compare with equally sized fixed global steering interfaces.

Avoid privileged simulator information unless it is clearly identified as an oracle or made equally available to competing methods.

This is only a proposed direction.

Verify whether it is novel. If prior work already covers it, or if a different research contribution is more promising, redesign the idea.

Alternative directions include:

- Reward-informed adaptive steering.
- Efficient transfer of latent adaptation interfaces.
- Source-data-efficient preparation of steering interfaces.
- Lightweight state-conditioned steering.
- Empirical investigation of adaptation capacity and task structure.

Do not attempt to combine all these ideas into one paper.

# 6. Literature review

Conduct a serious updated literature review before selecting the final contribution.

Investigate:

- Diffusion Policy.
- DPPO.
- DSRL.
- Principal Steering Subspaces.
- Low-rank noise steering.
- Residual reinforcement learning.
- Frozen robot-policy adaptation.
- Latent-space reinforcement learning.
- Hierarchical and phase-dependent manipulation.
- Task-conditioned policies.
- Skill learning.
- Transfer between robotic objectives.
- Recent diffusion and flow-based robotics methods.

Use primary research sources.

Verify actual paper titles, authors, contributions, publications, and methods.

Identify the closest existing work.

Explain:

- What problem remains insufficiently addressed.
- What REFRAME contributes.
- How it differs from previous work.
- Why the contribution is realistic.
- Which baselines are required.

Do not invent novelty through mathematical terminology.

A modest but meaningful contribution is acceptable.

# 7. Mathematics requirements

This must be an experimental robotics paper.

A short Background or Preliminaries section is appropriate.

Explain diffusion policies and latent noise steering using the equations necessary for readers to understand the method.

You may define:

- The frozen generative policy.
- Robot observations.
- Gaussian noise.
- The steering actor.
- The proposed adaptation interface.
- The reinforcement learning objective.

Do not derive established diffusion theory from scratch.

Remove unnecessary:

- Propositions.
- Theorems.
- Proof sequences.
- Abstract bounds.
- Hermite analysis.
- Normal-score formulations.
- Elaborate latent geometry.
- Synthetic mathematical constructions.

Retain a mathematical result only if it contributes directly to understanding, implementing, or validating the method.

Move necessary longer derivations into an appendix.

The main paper must be understandable to someone familiar with basic machine learning, reinforcement learning, and robotics.

I should be able to explain the proposed algorithm using a few equations, a method diagram, and the experimental results.

# 8. Experimental strategy

Conduct the research incrementally.

Stage A: Audit existing infrastructure.

- Verify environment dependencies.
- Verify pretrained checkpoints.
- Test diffusion inference.
- Validate normalization and robot action execution.
- Test simulator determinism.
- Audit PPO and evaluation code.
- Verify seed independence and interaction accounting.
- Identify viable manipulation environments.

Stage B: Implement the simplest viable redesigned method.

- Begin with one manipulation task.
- Use fresh development data.
- Verify the proposed mechanism.
- Compare against simple, strong baselines.
- Investigate implementation or training failures.

Stage C: Register the final experimental protocol.

Define:

- Tasks.
- Source objectives.
- Validation objectives.
- Held-out objectives.
- Checkpoints.
- Baselines.
- Adaptation budgets.
- Training seeds.
- Evaluation episodes.
- Primary metrics.
- Statistical methodology.
- Hyperparameter selection.
- Computational costs.

Stage D: Run the main robotic experiments.

Stage E: Run ablations, robustness experiments, and failure analysis.

Stage F: Analyze the evidence, rewrite the paper, and conduct scientific and reproducibility reviews.

Do not stop after any intermediate stage.

# 9. Robotic manipulation tasks

Prioritize the existing Can and Square environments.

Use Lift for sanity checks, simpler experiments, or additional evaluation when appropriate.

A thorough evaluation across two meaningful robotic manipulation tasks is preferable to a shallow evaluation across many tasks.

Investigate adaptation to practically meaningful objective changes, such as:

- More precise placement.
- Faster completion.
- Greater lifting height.
- Improved alignment.
- More efficient object transport.
- Reduced unnecessary movement.
- Different initial object configurations.

Use the existing reward registry where appropriate.

Verify that objectives are physically meaningful and achievable.

Preserve a standard benchmark success metric alongside modified rewards so the experiments can detect whether adaptation harms the original task.

Use naturally pretrained released policies.

Do not intentionally distort a pretrained policy to manufacture an advantage.

# 10. Baselines

Select baselines appropriate to the redesigned research question.

Consider:

1. Frozen pretrained diffusion policy.
2. Full-dimensional latent steering.
3. Fixed low-dimensional reward-informed steering.
4. PSS-style response-informed steering.
5. Random low-dimensional steering.
6. Direct action-space residual adaptation.
7. Faithful DSRL or diffusion-policy fine-tuning, where feasible.
8. Historical nonlinear REFRAME, when informative.

Prioritize the strongest relevant comparisons.

Do not claim superiority over methods that were not evaluated.

If a baseline is an approximation of a published method, identify it accurately.

# 11. Experimental fairness

Match relevant conditions:

- Pretrained checkpoints.
- Robot observations.
- Source-data budgets.
- Adaptation interaction budgets.
- Reward definitions.
- Initial environment conditions.
- Evaluation episodes.
- Seed schedules.
- Actor and critic capacity.
- Steering dimensionality.
- Hyperparameter tuning effort.
- Adaptation constraints.

For phase-conditioned methods, ensure improvements cannot be explained merely by additional observations or greater model capacity.

Account for all interface-preparation costs.

Report adaptation performance separately from total cost including source-data collection.

Do not use target-task information to secretly improve a source-trained interface.

Use fresh data and evaluation splits for the redesigned research phase.

Do not reopen previously sealed test splits.

# 12. Metrics

Prioritize practical robotics metrics:

- Task success rate.
- Environment interactions required for learning.
- Area under the success learning curve.
- Final success rate at a common budget.
- Episode return.

Where relevant, measure:

- Placement accuracy.
- Grasp success.
- Completion time.
- End-effector trajectory length.
- Alignment error.
- Original-task performance retention.
- Source-data requirements.
- Wall-clock cost.
- Inference overhead.
- Number of trainable parameters.

Avoid unnecessary custom mathematical metrics.

Accessible energy may be retained as a diagnostic if it explains an observed robotic result. It should not replace direct robotic performance evaluation.

# 13. Experimental depth

Conduct detailed investigations that directly test the contribution.

Possible experiments:

Sample efficiency:
Measure early learning, intermediate performance, and longer-budget performance.

Adaptation dimensionality:
Compare different steering dimensions, including unrestricted steering.

Source-data efficiency:
Measure how much source information the method requires.

Mechanism ablations:
Remove or replace the central proposed mechanism.

For a phase-conditioned method, compare:

- Fixed global steering.
- Phase-specific steering.
- Shuffled phase assignments.
- Random phase-specific steering.
- Different numbers of useful phases.

Transfer:
Evaluate adaptation to held-out objectives.

Robustness:
Test relevant initial object configurations, objective difficulties, checkpoint differences, observation noise, or limited source data.

Failure analysis:
Inspect grasping, transport, placement, alignment, phase identification, insufficient steering capacity, reward sparsity, and optimization stability.

Use focused experiments rather than an unnecessarily large collection of loosely related tests.

# 14. Statistical rigor

Start with small pilot experiments.

Determine the final experiment matrix using measured computational cost and result variability.

Aim for at least five independent training seeds in important final comparisons when resources permit.

Use evaluation episodes to measure a trained policy's performance, but do not treat them as substitutes for independent training seeds.

Report:

- Per-seed results.
- Aggregate results.
- Uncertainty.
- Paired differences where appropriate.
- Actual interaction counts.
- Failed or incomplete runs.
- Evaluation sample sizes.

Register confirmatory protocols before accessing held-out results.

Do not alter experimental thresholds after observing a failed result.

Do not selectively add seeds until a favorable result appears.

# 15. Cloud environment and computational resources

I am running Claude Code through the desktop application's cloud environment.

Do not assume access to:

- ICON Lab.
- SSH infrastructure.
- The old GPU server.
- The old Conda environment.
- /ICONAS/users/rishabh/reframe/
- Previous NAS checkpoints or raw experimental artifacts.

The old lab-specific execution rules are not applicable to this cloud research phase.

First inspect the actual cloud environment:

- Available CPU resources.
- Available RAM.
- GPU availability.
- Disk space.
- Python version.
- Network access.
- Supported dependency installation.
- Simulator compatibility.

Set up a reproducible environment for REFRAME.

Where necessary, obtain released pretrained checkpoints from their verified original public sources.

Do not claim that old raw data was independently verified if it is inaccessible.

Distinguish previous committed experimental summaries from newly verified results.

If no GPU is available, determine which experiments can feasibly run on CPU.

Use headless simulation when necessary.

Profile experiment costs before launching the full experimental matrix.

Do not assume unlimited cloud computing time.

Use resumable jobs whenever possible. Save configurations, results, and progress frequently so cloud session termination does not destroy the research state.

Do not commit large checkpoints, simulator datasets, secrets, or private credentials to GitHub.

Do not provision paid external compute or incur additional charges without my authorization.

If computational constraints genuinely prevent completing a particular experiment, document the blocker and continue other meaningful work. Never fabricate missing results.

# 16. Figures and robotics visual direction

The final paper must visually resemble a serious robotics research paper.

Prioritize figures that show robotic manipulation.

Figure 1: Research motivation and overview.

Use actual simulation images showing manipulation stages and explain the central research idea.

Figure 2: Method architecture.

Clearly show the robot observation, adaptation module, noise steering interface, frozen diffusion policy, and generated action sequence.

Distinguish frozen and trainable components.

Figure 3: Main robotic learning curves.

Display task success against environment interactions, comparing REFRAME and the relevant baselines.

Report variability across independent training seeds.

Figure 4: Performance across tasks and objectives.

Use understandable task labels and representative simulator images where appropriate.

Figure 5: Mechanism-specific ablations.

Show the experimental impact of the proposed contribution.

Figure 6: Qualitative robotic behavior.

Extract actual rollout frames, end-effector trajectories, object paths, and examples of successes and failures.

Do not fabricate simulation screenshots or experimental behavior.

Clearly distinguish illustrative episodes from aggregate evidence.

Use publication-quality vector diagrams and plots where appropriate.

All figures should remain readable at the final manuscript's column width.

Synthetic plots should only appear when they directly support a useful explanation.

# 17. Manuscript redesign

Rewrite the manuscript around the new research question.

Do not simply delete some math from the old paper and preserve the existing structure.

Suggested structure:

1. Introduction
2. Related Work
3. Background
4. Method
5. Experimental Setup
6. Results
7. Analysis and Ablations
8. Limitations
9. Conclusion

The introduction should begin with a practical robot learning problem.

The background should briefly introduce diffusion policies and noise steering.

The method should explain a clear algorithm with the necessary equations and an architecture figure.

The experimental setup should specify tasks, checkpoints, objectives, baselines, budgets, and metrics.

The results should focus primarily on manipulation performance.

The analysis should explain success and failure using ablations, trajectory evidence, and relevant diagnostics.

Keep theoretical material supplementary when possible.

Use clear, accessible academic writing.

Avoid exaggerated novelty claims and unnecessary terminology.

Potential venues include CoRL, ICRA, IROS, appropriate workshops, or other suitable robot learning venues.

Do not force the original ICML framing.

Choose a venue based on the actual contribution and evidence.

# 18. Repository redesign and reproducibility

Reuse functioning project infrastructure.

Refactor unnecessary complexity where justified.

Create or update:

- README.md
- GOAL.md
- RESEARCH_PLAN.md
- PROGRESS.md
- DECISIONS.md
- EXPERIMENTS.md
- claim_manifest.json
- A persistent continuation document.

README.md must explain the redesigned project and contain reproducible setup, training, evaluation, and analysis commands.

GOAL.md must record the active scientific objective.

RESEARCH_PLAN.md must describe the new research protocol.

PROGRESS.md must record facts about completed work and outstanding tasks.

DECISIONS.md must explain major changes and their justification.

EXPERIMENTS.md must identify registered experiments and results.

Save:

- Configurations.
- Code commits.
- Seeds.
- Checkpoint hashes.
- Environment versions.
- Raw metrics.
- Per-seed results.
- Logs.
- Experiment manifests.
- Analysis commands.

Generate tables and figures programmatically from actual results.

Every important manuscript claim must trace to actual experimental evidence.

Preserve historical work in version history or documented legacy directories.

Make frequent, meaningful Git commits.

Do not create empty or artificial commits.

# 19. Iterative scientific improvement

Continuously evaluate whether the project is becoming better.

After each experiment, determine:

- What was learned.
- Whether the central hypothesis remains plausible.
- Why the method succeeds or fails.
- Whether the comparison is fair.
- Which next experiment would be most informative.
- Whether the method can be simplified.
- Whether the research question should change.

If the initial method fails, investigate a limited number of scientifically justified alternatives.

Do not blindly run enormous experiment suites for ineffective methods.

Do not make the system increasingly complicated without a measured reason.

A strong paper with a modest contribution and careful experiments is the desired outcome.

Never force favorable results.

If the investigation establishes a meaningful negative or mixed result, evaluate whether it supports a credible empirical paper.

# 20. Quality control

Before completion, conduct multiple comprehensive review passes.

Scientific review:
Evaluate novelty, importance, baselines, experimental design, conclusions, limitations, and possible reviewer objections.

Engineering review:
Test the core implementation, dependencies, interfaces, environment behavior, and experiment runners.

Reproducibility review:
Verify reported numerical claims against saved artifacts.

Mathematical review:
Check technical correctness and remove unnecessary equations or proofs.

Writing review:
Ensure the paper is clear, concise, understandable, and natural.

Visual review:
Compile the manuscript, inspect every page and figure, and fix layout problems.

Address all meaningful issues that are feasible to resolve.

# 21. Completion criteria

The project is complete only when:

1. The redesigned research question is established and justified.
2. The contribution has been checked against relevant literature.
3. The method is fully implemented.
4. The relevant implementation tests pass.
5. Actual robotic manipulation experiments have been conducted.
6. Strong baselines have been evaluated.
7. Final comparisons use appropriate independent data and protocols.
8. Important findings include uncertainty and independent training-seed results.
9. Meaningful ablations and failure analyses are complete.
10. Resource requirements and limitations are documented.
11. Important numerical claims are reproducible.
12. The manuscript has been fundamentally rewritten.
13. The mathematics is limited to scientifically necessary material.
14. Robotics-focused figures and qualitative visualizations are complete.
15. The manuscript compiles successfully.
16. The repository has reproducible setup and experiment instructions.
17. A skeptical scientific review has been completed.
18. All reasonably resolvable issues have been addressed.

A failed experiment, preliminary prototype, initial manuscript, or completed pilot does not constitute project completion.

Do not require a positive result as a completion condition. Require a complete and honest investigation.

# 22. Persistent execution

The /goal command I will provide separately defines the ongoing execution objective.

When activated, work autonomously and continuously.

Do not stop after each milestone to ask me what to do next.

Maintain a persistent next-action record that survives context compaction and cloud session interruptions.

When usage limits are reached, preserve the current state and resume from the highest-priority unfinished task when execution becomes available again.

Do not repeat completed work.

Keep improving the project and manuscript through successive experimental, engineering, and scientific review cycles until the completion criteria are satisfied.

For now, save this complete specification to REFRAME_REDESIGN.md and confirm the file is ready for the persistent goal.
