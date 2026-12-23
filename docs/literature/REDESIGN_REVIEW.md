# Literature check for the redesign (2026-12-22)

Scope: work on adapting frozen diffusion or flow robot policies, and on deciding where in an episode to adapt. It extends
`REVIEW.md` (the first project's review). Papers marked (R) were read through a fetch tool that returns extracted facts from the
full text; (S) means only the search listing was seen. Where a page's authors or date were not shown, that is said.

## Steering the noise of a frozen policy

| Paper | What it does | Fixed or phase dependent |
|---|---|---|
| DSRL, Wagenmaker et al., arXiv 2506.15799, CoRL 2025 (read in `REVIEW.md`) | RL chooses the initial noise of a frozen policy | Full noise space, whole episode |
| PSS, Ni, Zhao, Song, arXiv 2609.33765 (R) | SAC controls the 8 noise directions the decoder responds to most | One fixed basis per task. Names state-adaptive bases as future work and does not test them. One training seed per condition |
| LoRN, arXiv 2611.23628 (R) | Fixed random low-rank projection of the noise | Fixed over states, whole episode |
| LP-DS, Simsir and Oguz, ICML 2026, arXiv 2606.01151 (read in `REVIEW.md`) | Learned noise perturbation with a constraint | Whole episode |
| TMRL, Hong et al., arXiv 2605.12236 (R) | RL chooses the noise seed and how strongly the policy sees its context | Context strength varies by state. No phases. Needs its own pretraining |
| Flow Reversal Steering, Tang et al., arXiv 2606.13675 (R) | Inverts a coarse action to noise | Per step, no phases |
| RFS, Su et al., arXiv 2602.01789 (R) | Noise steering plus an action residual | Whole episode |
| ZPRL, Yu et al., arXiv 2605.19919 (R) | Steers a bottleneck latent | Whole episode |

## Deciding where in the episode to adapt

| Paper | What it does | Difference from this project |
|---|---|---|
| Residual Learning Allocation, Enwerem et al., arXiv 2611.25320 (R) | Chooses the phase and action group where a residual is trained, from the gain an expert controller gives in each phase | Closest work. Action residual, needs an expert controller, point-mass and a custom assembly task. The authors list effects across phases as open |
| RouteRLT, Zhu et al., arXiv 2609.26467 (R) | Learned selector hands precision stages of a VLA to RL specialists | Action chunks, annotated stages. No comparison of steering in different phases |
| RL Token, arXiv 2604.23073 (R) | RL on a precision stage chosen by a human | Actions, human choice. No comparison with full-task RL |
| Not Where You Think, arXiv 2612.03212 (R; authors not shown) | Measures, on LIBERO, which phases are fragile and where a small residual can repair failures | A measurement study. Finds the approach matters more than the grasp. Does not study steering or sample efficiency |
| ARC, Singh et al., arXiv 2610.37547 (R) | Human corrections define when and in which 2 to 3 directions a residual acts | Action space, human corrections, one fixed basis |
| ResiP, Ankile et al., arXiv 2407.16677 (S) and DAWN, Ma et al., arXiv 2602.10539 (R) | Residual RL on frozen policies | Whole episode. DAWN: fill the buffer with base rollouts, use LayerNorm in the critic |

## Critical states outside noise steering (added later on 2026-12-22, abstracts read on arxiv.org)

| Paper | What it does | Relation |
|---|---|---|
| Lazy-MDPs, Jacq et al., 2022 (known from CODA's comparison) | The agent learns when to act and otherwise defers to a default policy | General idea of acting only where it matters |
| CODA, Dieckow and Murena, arXiv 2612.28610 | Critical states are those where a budgeted agent still overrides a fallback policy | Same general idea, grid worlds and continuous control |
| Critical-State RL, Chen et al., arXiv 2609.24985 | For tool-using language models: separates outcome variation caused by the current action from downstream randomness, then trains only at the selected call | Closest in method to the decision share. Different domain, needs nested sampling |
| AWLS, Tang et al., arXiv 2610.27736 | Offline noise shaping of a one-step policy, picks checkpoints by decoder sensitivity to noise | Decoder sensitivity is one of the simple phase predictors to compare with |
| DS-GRPO, Huang et al., arXiv 2612.30695 | Group-relative updates of the noise policy, scored against demonstrations in action space | Whole episode, no phases |

## Second search (2026-12-22, afternoon)

Queries: phase-aware noise steering, when to steer a pretrained policy, offline noise actors, which phase matters for RL fine-tuning, critical
decisions and noise selection, critical phase detection. Abstracts were read on arxiv.org. (R) means that a fetch tool extracted facts
from the full text.

| Paper | What it does | Relation |
|---|---|---|
| Probabilistic Chunk Masking, Bagaria et al., arXiv 2605.16154 (R) | GRPO fine-tuning (LoRA) of a VLA. Computes gradients mainly in phases where successful and failed rollouts differ in their actions. Five phases from a gripper rule. Training only the top phase reached 43% against 78% for random masking | Closest work on *where to learn*. Saves gradient compute, adapts weights, measures during training. Not about steering a frozen policy. Its signal is a further phase predictor to compare with |
| DreamAvoid, Fan et al., arXiv 2605.11750 (R) | A trigger trained on labelled onsets starts sampling and a learned world model in critical phases of a frozen VLA | Test-time selection, labels needed, no comparison with acting everywhere |
| Self-Supervised Critical Phase Detection, anonymous project page, 2026 (R) | Plans to learn a per-step criticality score from demonstrations and to concentrate RL there | No results yet on the page. Shows that the general question is active |
| ReGuide, Lin et al., arXiv 2606.28939 | Guided rollouts with phase-specific latent targets | Test-time guidance and self-training |
| CANDO, Gao et al., arXiv 2611.04543 | Noise-space and action-space residuals with gated execution | Whole episode, gate from a conservative value |
| Golden Ticket, Patil et al., arXiv 2603.15757 | One constant noise vector chosen per task | Whole episode |
| Noise-space attribution, Wang, arXiv 2603.11642 | Shows that the preferred noise direction can reverse between contexts of the same task | Supports looking at phases separately |
| SteerGenPO, Wang et al., arXiv 2606.16572 | A latent actor makes a generative policy deterministic | Whole episode |

## Gap

Noise steering is always applied over the whole episode with one interface. Work that selects phases does so for action residuals
or specialists, with an expert controller, annotations or human input. I found no study that asks, for noise steering of a frozen
diffusion policy, (a) in which manipulation phase steering helps, (b) whether that phase can be predicted from the pretrained
policy's own rollouts, or (c) whether each phase needs its own steering directions. PSS names (c) as future work.

This is a modest gap. The claim must stay "for noise steering of frozen diffusion policies on these tasks". The general idea that
some states or phases matter more is not new, and Enwerem et al., Probabilistic Chunk Masking and Critical-State RL must be cited as the
closest work.

Two rounds of searches were run on 2026-12-22.

## Third search (2026-12-23)

Question: does anybody improve a frozen diffusion policy by changing its noise without a learned actor? The search followed from the control with less noise (`DECISIONS.md`, R-017).

| Paper | What it does | Relation |
|---|---|---|
| Golden Ticket, Patil et al., arXiv 2603.15757 (full text read) | One constant noise vector per task, found by random search. On robomimic with the DPPO policies: 5000 vectors, 100 environments each. Can 42.8% to 80.8%, no vector beats the original policy on Square | Same policies for Can. Same pattern as our control: a large gain on Can without an actor, none on Square. No phases, and a much larger search budget. Cited |
| Two-Steps Diffusion Policy via Genetic Denoising, Clemente et al., NeurIPS 2025, arXiv 2510.21991 (R) | Fewer denoising steps, smaller injected noise during denoising, selection among samples | Gains on Adroit, small ones on robomimic. About the noise inside the denoiser, not about where in the episode. Cited |
| Much Ado About Noising, Pan et al., arXiv 2512.01809 (R) | Flow policies on Push-T, Kitchen and Tool-Hang work as well with zero noise as with random noise | Different from our two policies, which fail without noise. Not cited, a remark on another question |
