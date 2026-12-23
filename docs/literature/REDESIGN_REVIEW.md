# Literature position of the redesigned project

Started 2026-12-22. This file covers what the new question needs. The first phase's longer review is `REVIEW.md`.
"Read" means the paper's text was read for this review. "Searched" means its abstract was read and its full text was
searched for phase, stage, subspace, gating and critical-state terms. A search can miss a differently worded idea.

## Closest work

| Paper | Depth | What it does | What it leaves open for us |
|---|---|---|---|
| PSS, Ni, Zhao, Song, arXiv 2609.33765 (Sep 2026) | Read | SAC steers the 8 noise directions with the largest average effect on the action chunk. One fixed basis per task and checkpoint. RoboMimic Lift, Can, Square | One training seed per condition. Basis averaged over all states. The conclusion names multi-seed evaluation and "state-adaptive response bases" as future work |
| LoRN, Liu et al., arXiv 2611.23628 (Nov 2026) | Main text read | A small actor steers through a fixed random projection and keeps the size of the noise constant; aimed at very high-dimensional noise. On RoboMimic it steers all 28 directions | Its "PSS-related control" uses a random projection and, by its own words, not PSS's selection of directions. Nobody there asks what the selected directions do |
| LP-DS, Simsir, Oguz, ICML 2026, arXiv 2606.01151 | Method and main results read | Learns a shift that is added to the sampled noise, `w = eps + Delta(s, eps)`, and limits its average size. **Our controller has the same form, with the shift restricted to k directions; credit it** | Steers all dimensions; no subspace |
| DSRL, Wagenmaker et al., CoRL 2025, arXiv 2506.15799 | Searched; methods read in the first phase | SAC over the full noise of a frozen policy | The full-dimensional baseline |
| LARBRID, Liang et al., arXiv 2611.07275 (Nov 2026) | Searched; read in the first phase | Better critic representation for noise steering | Orthogonal to the choice of directions |
| DLSRL, Zhang, Sun, Xiu, arXiv 2609.11270 (Sep 2026) | Method read | Steers the noise and hidden features of the generator | No subspace or phase structure |
| PEARS, Song et al., arXiv 2610.08784 (Oct 2026) | Searched | DSRL plus force control that switches by contact stage | Stage awareness is in the force controller, not in the noise steering |
| PhaForce, arXiv 2603.08342 (Mar 2026) | Searched | Imitation-learned force corrections, routed by a learned phase belief into "corrective subspaces" that are defined by hand as motion channels in action space | **Closest precedent for the premise** that different phases need different correction directions. No noise steering, no RL, and the directions are not measured from the frozen policy |
| Golden tickets, Patil et al., arXiv 2603.15757 (Mar 2026) | Abstract and analysis section | Replaces the sampled noise by one well-chosen constant vector found by search; improves 46 of 51 tasks. **An ablation on one Can policy searches only the gripper noise dimensions**: it "rises very quickly but plateaus below" the full search | One constant for all states, one policy for the gripper ablation, no learned state-dependent controller and no comparison with arm directions. Must be cited next to our question |
| One-step VLA generation, Chen et al., arXiv 2606.05737 (Jun 2026) | Section 6 read | Studies the noise-to-action Jacobian of flow VLA policies. States that high-sensitivity state-noise pairs "cluster near gripper transitions", with low sensitivity almost everywhere else, and that pushing the noise along the leading direction shifts the switch step | **The effect behind our C1 is already reported there**, for other policies. It is not used to choose steering directions or to adapt a policy |
| AWLS, Tang et al., arXiv 2610.27736 (Oct 2026) | Searched | Offline advantage-weighted noise correction for one-step policies; uses the noise-to-action Jacobian to choose checkpoints | Steers all noise dimensions; no ranking of directions, no online learning |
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

## Outcome of the literature gate (2026-12-22)

Passed with a narrowed claim. Fifteen papers were downloaded and searched, and web searches were made in several wordings
(phase, stage, subspace, state-adaptive basis, gripper sensitivity, gripper against arm, citations of PSS). None tests which
channel response-ranked steering directions control, or compares gripper with arm directions for online adaptation. C1 must be
presented as a consequence of a known effect (2606.05737), not as its discovery. EquiBot (2407.01479, failure analysis read)
reports real-robot failures from opening the gripper too early or too late, which makes the opposite of H2 plausible.

## Acting without random noise in the steered directions (checked 2026-12-23, after C3 and C4b)

Question: has anyone reported that random noise in some directions helps a frozen policy (it triggers the grasp) and in others hurts it (it disturbs the arm), or that the choice of steering directions
decides whether a controller can act with its mean? Four web searches; the full texts of eight papers were searched for deterministic or mean evaluation, zero noise, variance and gripper terms.

- Not found. The search was short and can miss differently worded work.
- Golden tickets (2603.15757) replaces *all* random noise by one good constant vector. It shows that randomness is not needed when the vector is well chosen; it does not separate directions, apart from the
  gripper-only search already noted. **Must be cited here.**
- PSS (2609.33765, Sec. V) evaluates over "200 stochastic evaluation episodes" and does not say whether the actor is sampled or its mean is used. We cannot say which of our two ways of acting matches it.
- LoRN (2611.23628, App. B.4.2) evaluates some of its controllers with "deterministic actor outputs". So acting with the mean is in use for noise steering.
- LP-DS (2606.01151) specifies a deterministic shift added to sampled noise, which is our way of acting during training and in the primary comparison.
- Selected Diffusion Noise (2606.14084) chooses among sampled noise vectors at test time, without training. Related to the idea of improving a policy only through its noise; it steers no directions.

## Scaling all of the noise down (checked 2026-12-23, 14:15 UTC, after C5)

Question: has anyone multiplied the initial noise of a frozen robot policy by a number below 1? **Yes. C5 is a replication and must be written as one.**

- **DS-GRPO, Huang et al., arXiv 2612.30695 (18 Dec 2026), App. B.4 and Table 9 read.** A "training-free noise-temperature baseline": released DPPO policies (files not named), 8 DDIM steps, scales 1, 0.5 and 0.25. Can 41.5, 69.5, 47.5;
  Square 52.5, 51.5, 37.5; Lift falls from 75.5 to 12.5. Their learned steering stays above the best scale on every task shown, with demonstrations or an expert as supervision. The method learns a mean and a scale for all
  directions; its text has no subspace, no ranking and no comparison of directions.
- LoRN (2611.23628), Sec. 4, Fig. 2 and the discussion, read: scales the noise of four frozen policies; "every policy fails" far from 1; the RoboMimic policies "reach their highest success at smaller norms".
- Genetic denoising (2510.21991), Sec. 2.3 to 4 read: lowers the noise *injected during* denoising of a DDPM sampler, not the initial noise, and also gains success. Related, a different knob.
- Skill-adaptive noise scheduling (2611.30264), searched: during grasping the gripper dimension settles early in the denoising, positions later. About denoising time, not about directions of the initial noise.
- What is left for us: **which directions** the harmful and the needed noise lie in (C4), and what this means for a controller that steers only a few of them (C4b, E5). The search does not prove that nobody did this.

## Still to do

- Check papers that cite PSS again before submission.
- Training budgets in this literature are much larger than ours: DLSRL trains for 2 to 2.5 million steps on Lift, Can and Square, LoRN for about
  1.6 million on Can and 3.6 to 4 million on Square, both on GPUs. Our runs of about 100,000 steps show early adaptation only. The paper
  must say so.
- Phase-structured residual and skill methods outside noise steering (hierarchical RL, stage-wise residuals): PhaForce found on
  2026-12-22.
- Verify the publication venue of every paper cited in the manuscript.
