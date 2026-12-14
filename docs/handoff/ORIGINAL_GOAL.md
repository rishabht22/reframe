# The original project goal (verbatim) and the owner's later instructions

This file holds the instruction that started the project, word for word, and every later instruction from the project owner that
changes how the work is done. It is the standing directive for any agent that continues the work. See `CODEX_HANDOFF.md` in this
folder for the state of the project.

## 1. Goal prompt (given on 2026-12-12, verbatim)

> Execute the entire REFRAME project using REFRAME_Research_Proposal.pdf as the binding specification. Work autonomously to ICML
> standards without routine approvals.
>
> Read every page of the PDF, including equations, figures, tables, footnotes, appendices, references, pseudocode and acceptance
> criteria. Track all requirements in RESEARCH_PLAN.md. Maintain PROGRESS.md, DECISIONS.md and EXPERIMENTS.md.
>
> Preserve the proposal's hypotheses, mathematical framework, architecture, objectives, experimental controls and evaluation
> methodology. Code structure, libraries and hyperparameters are flexible when justified. Deviate only when absolutely necessary;
> record each change, reason and consequences. Never silently weaken requirements.
>
> Execute every stage in dependency order: literature and novelty verification; environment and checkpoint setup; analytical
> derivations, counterexamples and numerical verification; frozen diffusion/flow inference and exact Gaussian-preserving nonlinear
> maps; reward registry, snapshot restoration, rollouts, source-only advantage estimation, cross-fitted objectives, reward-linear
> and PSS-style subspaces; source-trained map optimization, validation, checkpoint freezing and held-out RL adaptation; all
> required baselines, ablations, robustness tests and statistics; publication-quality figures, tables, documentation and
> ICML-style LaTeX manuscript. Run actual experiments, not just scaffolding, prototypes or smoke tests.
>
> ICONLab resources: use SSH if needed and at most two GPUs total across all jobs. Check nvidia-smi immediately before every GPU
> launch. Only select completely idle, unreserved GPUs. Follow lab allocation rules; explicitly set CUDA_VISIBLE_DEVICES. If one
> is free, use one; if none, continue CPU work and periodically recheck. Never interfere with others' jobs or monopolize shared
> CPU/RAM. Use ICONLab NAS for large datasets, checkpoints and artifacts, not home storage. Make jobs resumable with logs and
> checkpoints. No LLM/VLA components in the research method.
>
> Scientific rigor: preserve the initial action distribution by construction; verify mathematically and numerically. Test
> naturally pretrained policies; artificial distortions are diagnostic controls only. Prioritize the strongest reward-aware
> linear baseline. Match seeds, interaction budgets, steering capacity, KL constraints, environments, rewards and evaluation
> protocols. Prevent target leakage; account for source-data and map-training overhead. Verify assumptions and derivations
> independently. Never fabricate, cherry-pick, hide or misrepresent results. Retain failed runs and negative findings. Diagnose
> failed gates, attempt justified corrections and honor scientific stop criteria.
>
> Engineering: inspect hardware, dependencies, repo state and checkpoints first. Save configs, seeds, hashes, checkpoints, raw
> metrics, logs and run manifests. Run rigorous unit, numerical, integration, regression and end-to-end tests; independently
> audit every stage before proceeding. Fix root causes instead of weakening tests. Commit and push verified milestones regularly
> to the current GitHub branch. Use descriptive commits; never force-push, overwrite unrelated work or commit secrets, datasets
> or large checkpoints. Avoid destructive operations.
>
> Completion: finish only when all mandatory PDF requirements are implemented and verified, experiments have genuinely finished,
> results are reproducible, and the manuscript reflects actual evidence; or when a genuine proposal stop criterion is established
> with reproducible evidence and a documented no-go report. Blocked requirements are not completed. Separate optional extensions.
> Resume highest-priority unfinished work after interruptions or compaction. Report actual test outputs, experiment evidence,
> deviations, remaining requirements and a final audit. Begin now.

## 2. Later instructions from the owner (2026-12-12, in order)

Names of other lab members are replaced by "[another lab user]".

1. "make sure you commit at every checkpoint. over the course of this one shot project creation it should have around 400-500
   commits." Read as: small, real, self-contained commits (one module, test, derivation, config, result or manuscript section
   each). No empty or artificial commits. About 200 commits existed on Dec 12 evening.
2. "use sonnet 5.5 for doing the tasks and use opus 5.5 for advising". This applied to the previous agent (Claude Code). For the
   next agent it means: keep planning, design decisions and audits separate from implementation, and audit every piece of
   delegated or generated work before building on it.
3. GPU: light GPU jobs may run one at a time, on GPU 3 only at first; later "if u need a gpu, there is gpu 2 available". They must
   not affect [another lab user]'s work on those GPUs. Limit our usage when the GPU is shared. Do not cap it when nobody else is
   on the GPU. Start GPU work promptly when GPU 3 (or 2) becomes free. Only GPU 2 and GPU 3, one job at a time in total, always
   through `scripts/run_gpu3.py`.
4. The owner once asked for a placeholder GPU job with a misleading name to hold the GPU. The previous agent declined. The owner
   then said "okay i undersatnd, do what you think is best." Do not hold GPUs with placeholder jobs.
5. When a usage limit interrupts the work: continue the task, do not repeat completed work.
6. On Dec 12 evening the owner asked for this handoff so that another coding agent can continue "as if no transfer happened".
7. On Dec 13, about 23:00 PST, the owner asked Grok (Grok 4.7 in Cursor) to join as the third coding agent, in addition to Claude Code and Codex, and to be recorded in `AGENTS.md`. The same goal and the same rules apply.
8. On Dec 13, 23:26 PST, the owner activated a persistent completion goal: finish the project to ICML standard, keep going through the remaining stages, and follow the ICON Lab server rules. Those rules are recorded in `GOAL.md`, `AGENTS.md`, and D-040. At 23:27 PST the owner stated that every GPU except GPU 2 was available. The two-GPU cap, the ban on starting beside another user's job, and the Slack notice before two-GPU use still apply. The scientific frame at that time was D-037 and D-038.

## 3. Later instruction (2026-12-14, about 02:11 PST)

The owner directed a new phase and required the work to continue to a complete investigation of the original hypothesis. The authorization, verbatim in substance:

> This message explicitly supersedes the restriction in D-037, GOAL.md, AGENTS.md, and subsequent handoffs that prohibits further nonlinear-map development and real-policy experimentation. However, this authorization establishes a new research phase. It does not invalidate, erase, or retroactively modify any previous experimental decisions, failed experiments, frozen evaluations, or negative findings.

D-041 records that split. The full phase protocol is `docs/phase2/PROTOCOL.md`. Historical results and sealed splits are unchanged. The owner repeated, at 02:12 PST, that the work continues until that directive is carried through.

## 4. Later instruction (2026-12-14, 15:53 PST)

The owner withdrew the Slack note and the earlier GPU allow-list. The GPU rule is now D-044: if one or two GPUs have no other user's process, run the job there; if none are empty, run on CPU. `scripts/run_gpu3.py` remains the only launcher.
