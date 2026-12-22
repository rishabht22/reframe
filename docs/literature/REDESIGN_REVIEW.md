# Literature position of the redesigned project

Started 2026-12-22. This file covers what the new question needs. The first phase's longer review is `REVIEW.md`.
"Read" means the paper's text was read for this review. "Searched" means its abstract was read and its full text was
searched for phase, stage, subspace, gating and critical-state terms. A search can miss a differently worded idea.

## Closest work

| Paper | Depth | What it does | What it leaves open for us |
|---|---|---|---|
| PSS, Ni, Zhao, Song, arXiv 2609.33765 (Sep 2026) | Read | SAC steers the 8 noise directions with the largest average effect on the action chunk. One fixed basis per task and checkpoint. RoboMimic Lift, Can, Square | One training seed per condition. Basis averaged over all states. The conclusion names multi-seed evaluation and "state-adaptive response bases" as future work |
| LoRN, Liu et al., arXiv 2611.23628 (Nov 2026) | Searched | A small actor steers through a fixed random projection; aimed at very high-dimensional noise | Fixed projection, no state or phase dependence found |
| LP-DS, Simsir, Oguz, ICML 2026, arXiv 2606.01151 | Searched | Learns a state-conditioned residual on the noise with a trust region | Steers all dimensions; no subspace |
| DSRL, Wagenmaker et al., CoRL 2025, arXiv 2506.15799 | Searched; methods read in the first phase | SAC over the full noise of a frozen policy | The full-dimensional baseline |
| LARBRID, Liang et al., arXiv 2611.07275 (Nov 2026) | Searched; read in the first phase | Better critic representation for noise steering | Orthogonal to the choice of directions |
| DLSRL, Zhang, Sun, Xiu, arXiv 2609.11270 (Sep 2026) | Searched | Steers the noise and hidden features of the generator | No subspace or phase structure |
| PEARS, Song et al., arXiv 2610.08784 (Oct 2026) | Searched | DSRL plus force control that switches by contact stage | Stage awareness is in the force controller, not in the noise steering |
| PhaForce, arXiv 2603.08342 (Mar 2026) | Searched | Imitation-learned force corrections, routed by a learned phase belief into "corrective subspaces" that are defined by hand as motion channels in action space | **Closest precedent for the premise** that different phases need different correction directions. No noise steering, no RL, and the directions are not measured from the frozen policy |
| Golden tickets, arXiv 2603.15757 (Mar 2026) | Abstract | Replaces the sampled noise by one well-chosen constant vector found by search; improves 46 of 51 tasks | One constant for all states. A cheap baseline that reviewers will ask about |
| Uncertainty-aware residual RL, Dodeja et al., RA-L, arXiv 2506.17564 | Searched | Residual exploration concentrated where the base policy is uncertain | Decides where to correct, by uncertainty, in action space |
| DICE-RL, Sun, Song, arXiv 2603.10263 (2026) | Searched | Residual off-policy fine-tuning; reports the largest value gains near contact | Supports the premise that some stages matter more; no phase-specific interface |

## Gap

Existing low-dimensional steering uses the same directions in every state. Whether the useful directions change during a
manipulation task, and whether following that change speeds up learning, has not been measured in any paper found so far.
The best evidence for the fixed basis comes from one training seed.

Phase-dependent correction directions are **not** new in themselves: PhaForce uses hand-defined ones for force control. We may
only claim the measured, noise-space version for a frozen diffusion policy, and must cite PhaForce next to the claim.

## Contribution we can claim if the evidence supports it

1. A measurement of how the influential noise directions of released diffusion policies change over the phases of a task.
2. A small change to PSS-style steering, one basis per phase, tested against the fixed basis at equal size.
3. A multi-seed comparison of these interfaces, which the closest paper lacks.

This is a modest contribution. If bases do not differ between phases, item 1 is a negative answer to an open question that
PSS raised, and item 3 is still useful.

## Required baselines

Fixed response-ranked basis (PSS-style), full noise (DSRL-style), random basis, residual actions, frozen policy. If affordable, a
constant-noise search (golden-ticket-style).

## Still to do

- Read LoRN, LP-DS and DLSRL in full. Check papers that cite PSS.
- Phase-structured residual and skill methods outside noise steering (hierarchical RL, stage-wise residuals): PhaForce found on
  2026-12-22; more searches needed.
- Verify the publication venue of every paper cited in the manuscript.
