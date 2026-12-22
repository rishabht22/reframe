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
| Golden tickets, Patil et al., arXiv 2603.15757 (Mar 2026) | Abstract and analysis section | Replaces the sampled noise by one well-chosen constant vector found by search; improves 46 of 51 tasks. **An ablation on one Can policy searches only the gripper noise dimensions**: it "rises very quickly but plateaus below" the full search | One constant for all states, one policy for the gripper ablation, no learned state-dependent controller and no comparison with arm directions. Must be cited next to our question |
| One-step VLA generation, arXiv 2606.05737 (Jun 2026) | Jacobian sections | Studies the noise-to-action Jacobian of flow VLA policies: mostly contractive, with rare spikes that mark phase boundaries and predict gripper actuation | **Already reports that sensitivity peaks at gripper switches.** Does not use it to choose steering directions or to adapt a policy |
| Uncertainty-aware residual RL, Dodeja et al., RA-L, arXiv 2506.17564 | Searched | Residual exploration concentrated where the base policy is uncertain | Decides where to correct, by uncertainty, in action space |
| DICE-RL, Sun, Song, arXiv 2603.10263 (2026) | Searched | Residual off-policy fine-tuning; reports the largest value gains near contact | Supports the premise that some stages matter more; no phase-specific interface |

## Gap (rewritten after D-049)

Response ranking (PSS) chooses steering directions by their average effect on the action chunk. No paper found so far notes that on
manipulation policies this rule mostly selects gripper directions, or tests whether that is good for adaptation. The best evidence
for the rule comes from one training seed per condition.

What is **not** new and must be credited: that noise sensitivity spikes at gripper switches (2606.05737); that gripper noise alone can
improve a Can policy quickly but only up to a point (2603.15757); that different phases need different corrections (2603.08342).

## Contribution we can claim if the evidence supports it

1. A measurement: raw response ranking of released RoboMimic policies is a gripper ranking (C1, three policies).
2. A one-line change, weighting every state equally, that gives the few steered directions to arm motion instead.
3. A multi-seed comparison of raw, balanced, arm-only, gripper-only, random and full steering, which shows which kind of
   correction these policies need. This is informative in either direction.

This is a modest contribution. Item 3 carries the paper; item 1 alone would not.

## Required baselines

Fixed response-ranked basis (PSS-style), full noise (DSRL-style), random basis, residual actions, frozen policy. If affordable, a
constant-noise search (golden-ticket-style).

## Still to do

- Read 2606.05737 in full. Read LoRN, LP-DS and DLSRL in full. Check papers that cite PSS.
- Phase-structured residual and skill methods outside noise steering (hierarchical RL, stage-wise residuals): PhaForce found on
  2026-12-22; more searches needed.
- Verify the publication venue of every paper cited in the manuscript.
