# Citation check, 2026-12-14

Checked against arXiv and, where noted, a proceedings page. This does not re-read every paper in the bibliography.

| Identifier | What it is | Manuscript use |
|---|---|---|
| arXiv:2506.15799 | Wagenmaker et al., Steering Your Diffusion Policy with Latent Space Reinforcement Learning. Submitted 2025-06-18. The bibliography's CoRL/PMLR entry is a separate venue record and was not re-fetched. | DSRL. Latent-noise RL on a frozen diffusion policy. REFRAME keeps the decoder fixed and adds an exactly Gaussian-preserving map before the mean shift. |
| arXiv:2609.33765 | Ni, Zhao, and Song, Principal Steering Subspaces for Online Adaptation of Frozen Generative Robot Policies. arXiv 2026-09-27. Builds a fixed basis from decoder response Jacobians and runs SAC in the leading coordinates. | The paper's PSS-style basis is this construction, not a claim that the published SAC agent was rerun. |
| arXiv:2611.07275 | Liang et al., Efficient Diffusion Policy Fine Tuning with Latent Noise Representation Bridging. Listed as a NeurIPS 2026 poster at neurips.cc/virtual/2026/loc/sydney/poster/148980. | Learns a latent representation that matches noise to actions. REFRAME does not learn that bridge. The bibliography note now records the poster listing. |
| arXiv:2209.10873 | Not the Diffusion Policy paper. The literature log already identifies it as Geodesic Gaussian Preserving Flows. Diffusion Policy is Chi et al., arXiv:2303.04137, RSS 2023 and IJRR. | No manuscript change. The proposal's list paired this identifier with diffusion policy; that pairing is wrong. |

DSRL steers a frozen decoder by changing the noise law. PSS chooses the linear coordinates of that steering. LARBRID learns a representation so that noise and action share a Q-function. None of the three states the constant-gradient horizon identity or the source-only sign-direction search.
