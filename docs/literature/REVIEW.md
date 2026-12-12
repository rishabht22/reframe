# Stage 0 literature and novelty review

Date accessed for every entry: **2026-12-12** unless stated. The proposal is `REFRAME_Research_Proposal.pdf` (12 Dec 2026). Companion files: `SEARCH_LOG.md` (queries and coverage gaps), `BASELINE_SPECS.md`, `VENUE.md`, `paper/references.bib`.

## What REFRAME claims (so the overlaps can be judged)

A frozen generator `a = f(s, x)`, `x ~ N(0, I)`. An invertible map `T` that preserves `N(0, I)` exactly by construction (pair rotations whose angle depends on the pair radius and the remaining coordinates, PDF p.7 Eq. 6) is inserted: `a = f(s, T(z))`. `T` is trained on source rewards to raise the first-order (mean-shift) energy inside a k-dimensional subspace `U`, then frozen. A small mean-shift PPO controller `z = U mu(s) + eps` is then trained on held-out rewards. The comparison that matters is against the best reward-aware linear subspace (PDF p.5, p.10).

Separable claims, used below to state effects:

- **C1** latent / noise steering of a frozen generator helps (PDF already concedes this is DSRL's).
- **C2** exact distributional preservation of the prior (PDF already concedes it is not a contribution).
- **C3** a learned nonlinear prior-preserving map as the interface ("practical architecture", contribution 2).
- **C4** training that map on source rewards and transferring to held-out rewards (the "primary novelty", PDF p.4).
- **C5** the matched comparison against the best reward-aware linear subspace `M = E[g g^T / v]` (PDF p.5).
- **C6** the first-order accessible-energy theory (Props. 1-2, PDF p.5).

Reading depth: FULL / PARTIAL / ABSTRACT / TITLE as defined in `SEARCH_LOG.md`. "Grepped" means I searched the full extracted text for `invertible`, `bijective`, `measure-preserving`, `Gaussian-preserving`, `normalizing flow`, `subspace`, `held-out`, `nonlinear` and read the hits.

| Paper | Depth |
|---|---|
| PSS 2609.33765 | FULL (the paper is 8 pages and has no appendix) |
| LARBRID 2611.07275 | Main text, Appendix H and I (experiments, hyperparameters) FULL. Theory appendices A-G: proof of Prop. 3 and Sec. G.1-G.2 read, the other proofs skimmed only. |
| DSRL 2506.15799 | Sections 3-5, Appendix A-C (online, offline, pi0 hyperparameter tables) read. Real-robot appendices skimmed. |
| LoRN 2611.23628 | First 330 lines (abstract to Section 5.1), appendix A.3, reference list, grepped the rest |
| LP-DS 2606.01151 | Lines 1-400 (abstract, related work, method, Algorithm 1, first experiments), grepped the rest |
| DLSRL 2609.11270 | Abstract, introduction, figure 1, grepped the rest |
| SteerGenPO 2606.16572 | Abstract, introduction, preliminaries paragraph on invertibility, grepped the rest |
| 2609.24317 (social navigation) | Abstract, introduction, grepped |
| PDP 2606.00336 | Abstract, introduction, Figure 1, grepped |
| Posterior BC 2512.16911 | Abstract, Section 3 on posterior noise, grepped |
| DPPO 2409.00588 | Downloaded, grepped only (0 hits for any relevant term); NOT read |
| Locatello 1811.12359 | Theorem 1 statement and its Appendix A proof read, rest grepped |
| Kakade 2001 | Abstract and introduction only |
| Others (below) | as stated per entry |

---

# A. The papers the proposal depends on

## A1. PSS: Principal Steering Subspaces (Ni, Zhao, Song), arXiv 2609.33765, 27 Sep 2026
URL: https://arxiv.org/abs/2609.33765 . Depth: FULL. Code: none found (see `BASELINE_SPECS.md`).

**Overlap.** Same setting (frozen diffusion or flow policy, RL over initial noise, `D = 28` for RoboMimic Lift/Can/Square, `H = 4`). Same idea of a low-dimensional controlled subspace `U` with the complement left at the Gaussian prior (Sec. III-B, Eq. 5: `w = V_k z + V_perp eps`, fresh `eps ~ N(0, I_{D-k})` at every query). Same `k = 8`. The Ky Fan variational statement (Eq. 6) is the geometry-only analogue of the REFRAME `U` selection.

**What differs.**
- The basis is the top eigenvectors of a **decoder-response Gram matrix** (finite differences of `f`), not of a reward advantage matrix. It is reward-free. PSS itself says response is "not a reward-optimality guarantee" (Sec. III-B, "a low-energy direction can still matter for contact").
- The basis is **linear and fixed**. There is no nonlinear map, no source-reward training, no transfer across rewards. The limitations paragraph asks for "state-adaptive response bases" as future work.
- **Prior preservation is only partial.** Sec. III-B (a) says the orthogonal reconstruction is exactly Gaussian only if `z ~ N(0, I_k)` independent of `eps`, and "the learned SAC actor is bounded and non-Gaussian, so only the complement has this exact prior property". PSS therefore does **not** run a Gaussian mean-shift controller and does not claim end-to-end exact preservation. The PDF table (p.4) says "orthogonal Gaussian reconstruction preserves the prior under Gaussian coordinates". That is accurate but easy to over-read.
- Learner is SAC with a squashed actor, not PPO.
- Evidence is thin: **one training seed per simulation condition** (Sec. V-A, limitations), ablations only on Diffusion-Square (basis ablation Table III: top-8 0.838, random-8 0.346, least-8 0.498; k sweep non-monotone with k=16 at 0.129 and k=28 at 0.445 for a single seed). The hardware result is 2/10 vs 6/10 trials.

**Decision.** KEEP as the geometry baseline ("PSS-style linear-k"). I could not find code, so it must be re-implemented from Sec. III-B (about 20 lines; spec in `BASELINE_SPECS.md`). Do not label a re-implementation "PSS" unless it uses SAC and the squashed actor; label it "PSS-style linear-k, mean-shift PPO" otherwise (the PDF p.8 already says this).

**Effect on claims.** C5: confirms PSS is the right comparator and also that it is not reward-aware, so a reward-aware linear control (`M`) is indeed needed. Its single-seed Square result means the "response concentration helps" premise is itself weakly evidenced; REFRAME should not lean on it as established. Its one-seed result also means any REFRAME-vs-PSS numbers will need their own seeds. No effect on C3/C4.

## A2. LARBRID (Liang, Yang, He, Kurniawati), arXiv 2611.07275, 5 Nov 2026
URL: https://arxiv.org/abs/2611.07275 . Code: https://github.com/Maincode-Research/LARBRID (MIT). Depth: see table above.

**Overlap.** Frozen DDIM / flow policy, RL on initial noise (built on DSRL code), `noise aliasing` as the learning bottleneck. It is the "critic representation is the bottleneck" alternative explanation the PDF names.

**What differs.** It never changes the noise coordinates. It learns a shared feature map `phi` (diffusion spectral representation, Eq. 3) for actions and a pulled-back `psi(s, w) ≈ phi(s, Phi(s, w))`, and conditions the Q-function on it (the "Bridge Equation", Eq. 2). Noise at initialization is `w ~ N(0, I)` for the warm-up rollouts (Def. 3), then a Gaussian SAC actor (tanh-bounded in code, `action_magnitude` 1.5 for most tasks, config `larbrid_can.yaml`). There is no prior-preserving construction. The theorem (Thm. 1) is an FTPedel reduction that **assumes a known linear-MDP feature map**; Appendix G.2 explicitly says there is no guarantee for the end-to-end learned-feature plus SAC pipeline. Evidence: 4 seeds, RoboMimic Lift/Can/Square/Transport and Gym Hopper/Walker/HalfCheetah, plus offline OGBench and pi0.

**Decision.** KEEP as an external baseline and as the competing explanation. Reproducibility is good (public code, DSRL-derived, DPPO checkpoints reused).

**Effect on claims.** C3/C4 untouched. It matters for the failure analysis: if the advantage of REFRAME disappears when the critic input is a learned representation (LARBRID-style), the "geometry of the interface" claim must be narrowed (PDF p.15, "Critic is bottleneck"). A fair control: give the REFRAME and linear-k critics the same representation, or run LARBRID with a mean-shift PPO actor (not tested by its authors).

## A3. DSRL (Wagenmaker et al.), arXiv 2506.15799, CoRL 2025 (PMLR 305:258-282)
URL: https://arxiv.org/abs/2506.15799 ; proceedings https://proceedings.mlr.press/v305/wagenmaker25a.html . Code: https://github.com/ajwagen/dsrl (**no license file**). Depth: PARTIAL, see table.

**Overlap.** Establishes C1. It also notes (Sec. 4 and App. B, "Action magnitude") that only noise likely under `N(0, I)` is in-distribution, and constrains the actor to a box `[-b_W, b_W]^d` with `b_W` in `[1, 3]` online. So the **DSRL steered noise is not Gaussian-preserving even at initialization**: it is a squashed actor. DSRL fills the replay buffer with warm-up rollouts using `w ~ N(0, I)` (App. C.1, "Initial rollouts"), but the paper does not say that the untrained actor's output distribution equals `N(0, I)`.

**What differs.** No state or noise reparameterization, no subspace, no transfer. DSRL-NA (Algorithm 1, p.6) trains a noise critic `Q^W` by distilling an action critic; this is the noise-aliasing mechanism LARBRID builds on.

**Decision.** KEEP as the external published baseline and as the code base to build on, but note that the repository has no license (all rights reserved by default) and its checkpoints are in a Google Drive folder with no stated license (see `BASELINE_SPECS.md`).

**Effect on claims.** None negative. It means the PDF's phrase "reproduce DSRL/PSS with their intended interface separately" requires a bounded-box SAC actor, not a Gaussian mean-shift one, so the DSRL initial action distribution equals the base only during the warm-up rollouts, not for the untrained actor.
