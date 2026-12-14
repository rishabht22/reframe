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
| LARBRID 2611.07275 | Main text, Appendices A-G (linear-MDP example, diffusion spectral representation, proofs of Props. 1-3, Thm. 1, FTPedel, theory-to-practice gap) and Appendix H (experiments, hyperparameters): FULL, re-read in the second pass. |
| DSRL 2506.15799 | Read: Sec. 3, Sec. 4 (4.1-4.2, Algorithm 1), Sec. 5.1-5.4 and 5.6, Appendix A (ablations), B, C.1-C.2 (online and offline hyperparameters). Grepped only: Sec. 5.5 (pi0), C.3-C.5 (real robot and pi0 tables). |
| LoRN 2611.23628 | First 330 lines (abstract to Section 5.1), appendix A.3, reference list, grepped the rest |
| LP-DS 2606.01151 | Sections 1-5 (method, Algorithm 1, experiments) and Appendices A-C read; Appendices D-F and the pi0 and Franka parts grepped only. |
| DLSRL 2609.11270 | Abstract, introduction, Sec. III (problem formulation, dual-latent actor, Algorithm 1; read), grepped the rest. Its noise latent `z_t` is a plain noise-space actor output; the extra latent injects into hidden states of a frozen transformer, so it is not a noise-map precedent. |
| SteerGenPO 2606.16572 | Abstract, introduction, preliminaries paragraph on invertibility, grepped the rest |
| 2609.24317 (social navigation) | Abstract, introduction, grepped |
| PDP 2606.00336 | Abstract, introduction, Figure 1, and the method (Sec. 3 to 4.2: behaviour manifold, parameterised diffusion policy) read; experiments and appendices grepped only. |
| Posterior BC 2512.16911 | Abstract, the posterior-noise sections (lines about 320-600) and the DSRL discussion read; the theory proofs and experiments grepped only. |
| DPPO 2409.00588 | Introduction and Sec. 4.1 (the two-layer Diffusion Policy MDP) read in the second pass; algorithm details, experiments and appendices NOT read. |
| Locatello 1811.12359 | Theorem 1 statement and its Appendix A proof read, rest grepped |
| Kakade 2001 | Abstract and introduction only |
| Section C papers (below) | as stated in each entry; second-pass upgrades are noted there |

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

---

# B. Neighbours named in the task, plus the foundations

## B1. LoRN: Low-Rank Noise Steering (Liu, Anwar et al., NVIDIA), arXiv 2611.23628, 17 Nov 2026
URL: https://arxiv.org/abs/2611.23628 . Depth: PARTIAL (abstract to Sec. 5.1, appendix A.3, references).

**Overlap.** Low-dimensional control inside a frozen policy's noise space (the actor outputs `r` numbers, lifted by a fixed matrix `P`, QR of a Gaussian matrix). It also treats "stay at the typical Gaussian norm" as a design requirement (Eq. 2: `z = sqrt(1 - s^2) eps + s sqrt(N) d`, which preserves the **expected squared norm**, not the distribution). Its theorem (random rank-`r` subspace misses the high-advantage noise with probability at most `(1-p)^r`) is a statement about linear subspaces.

**What differs.** Fixed **random** linear subspace, reward-free; there is no learned map, no source training, no transfer. It uses a reward-free probe to choose which noise input (video vs action) to steer. It cites PSS as [17].

**Decision.** KEEP as a related-work citation and as a cheap control ("random-k" in the PDF's table is the same idea). Not a baseline that must be reproduced.

**Effect on claims.** Strengthens the point that noise-norm and prior-typicality matter for steering large policies; REFRAME's exact preservation is a cleaner version of that, but LoRN does not need it (norm preservation was enough for them). Supports C5's "dimension reduction control".

## B2. LP-DS: Lagrangian Perturbation Diffusion Steering (Simsir, Oguz), ICML 2026 (PMLR 306:113360-113374), arXiv 2606.01151
URL: https://proceedings.mlr.press/v306/simsir26a.html ; https://arxiv.org/abs/2606.01151 . Depth: PARTIAL.

**Overlap (the closest structural neighbour to C3).** It learns a **state- and noise-conditioned nonlinear map of the noise**: `w = eps + Delta_theta(s, eps)`, `eps ~ N(0, I)` (Eq. 4, Alg. 1). "When `Delta = 0`, the policy recovers the original behavior cloning distribution exactly" (Sec. 4.1). It keeps the Gaussian prior as a reference and limits the KL to it with a Lagrangian trust region (`E||Delta||^2 <= delta`, `delta = 0.35` in most experiments; Eqs. 5-10). It evaluates on the same RoboMimic / Gym DSRL checkpoints, 6 seeds, and compares with DSRL and DPPO.

**What differs.** (i) The map is trained **online on the target reward**, not on source rewards then frozen; there is no transfer or held-out objective. (ii) The steered distribution is `w = eps + Delta(s, eps)` and is **not prior-preserving**: it is allowed to leave `N(0, I)` and is only penalised for doing so. (iii) No low-dimensional mean-shift controller and no subspace. The "state- and noise-conditioned residual" is the controller.

**Decision.** KEEP, as an essential related work and as a baseline (it has public project page; code was not checked). It answers the obvious reviewer question "why not just a learned nonlinear noise map".

**Effect on claims.** C3 is **not novel as "a learned nonlinear noise map with exact equality to the base at initialization"**. The remaining difference is exact preservation after training of the interface, source training, and held-out transfer (C4). LP-DS also shows that a sufficiently expressive state-and-noise-conditioned controller already subsumes `T` followed by mean shift (consistent with the PDF's own invariance caveat, p.6), so REFRAME must beat LP-DS-style controllers or restrict its claim to the restricted-family question.

## B3. DLSRL: Dual-Latent Space RL (Zhang, Sun, Xiu), arXiv 2609.11270, 10 Sep 2026
URL: https://arxiv.org/abs/2609.11270 ; code https://github.com/xianchaoxiu/DLSRL (not checked). Depth: PARTIAL.

**Overlap.** Frozen policy, RL on noise latent plus a second latent. **Differs:** the second latent is mapped to adapter features injected into hidden states of the generator through residual connections, which changes the function `f`; it does not preserve the base distribution, uses no invertible map, no source training.

**Decision.** DROP from the baseline list; cite only as "other interface changes". **Effect:** none on C1-C6.

## B4. SteerGenPO (Wang, Ding, Hu et al.), arXiv 2606.16572, 15 Jun 2026
URL: https://arxiv.org/abs/2606.16572 . Depth: PARTIAL.

**Overlap.** Latent-space RL on a trained generative policy. **Differs:** replaces stochastic latent sampling by a deterministic state-dependent latent actor to get a deterministic controller (Isaac Lab, 5 seeds); the invertibility discussion in Sec. 2 concerns invertible *generative policies* used for likelihoods (GenPO), not a map of the noise. No subspace, no preservation, no transfer.

**Decision.** DROP (cite as latent steering for control). **Effect:** none.

## B5. Performance-Preserving Online Adaptation in Social Navigation via Diffusion Steering (Nagahisa et al.), arXiv 2609.24317, 21 Sep 2026
URL: https://arxiv.org/abs/2609.24317 . Depth: PARTIAL (abstract, intro).

DSRL applied to social navigation with multi-seed base policies. No new interface. **Decision:** DROP (cite as an application of DSRL). **Effect:** none.

## B6. PDP: From Noise to Control: Parameterized Diffusion Policies (Zhang et al.), ICML 2026 (PMLR 306:155532-155559), arXiv 2606.00336
URL: https://proceedings.mlr.press/v306/zhang26az.html . Depth: PARTIAL.

**Overlap.** Argues that steering through raw noise is ill-conditioned (Fig. 1, "Delta epsilon does not track Delta tau") and replaces it with a learned behavior manifold whose geometry follows trajectory similarity. This is the "interface geometry matters" premise. **Differs:** PDP changes the generator (denoiser conditioned on a learned latent via an encoder, geometry loss), so the policy at initialization is a different model; adaptation is gradient-based latent fitting to a target demonstration, not RL on reward. It is the opposite design choice from REFRAME (REFRAME freezes the generator).

**Decision.** KEEP as related work (PDF already does). **Effect:** supports motivation for C3; confirms the comparison must not mix different pretrained checkpoints.

## B7. Posterior BC (Wagenmaker, Dong, Tsao, Finn, Levine), ICML 2026 (PMLR 306:124171-124204), arXiv 2512.16911
URL: https://proceedings.mlr.press/v306/wagenmaker26a.html . Depth: PARTIAL.

**Overlap.** Pretraining that improves the downstream RL finetuning (including noise-space steering by DSRL as one finetuner). **Differs:** changes the BC pretraining objective (posterior noise on actions); not an interface change on a fixed checkpoint. **Decision:** KEEP as related work only. **Effect:** none beyond the PDF's remark.

## B8. DPPO (Ren, Lidard et al.), arXiv 2409.00588
URL: https://arxiv.org/abs/2409.00588 . Depth: NOT READ (downloaded; grep found none of the relevant terms). It supplies the DDPM/DDIM RoboMimic and Gym checkpoints used by DSRL, LARBRID and PSS. **Decision:** KEEP as optional full-fine-tuning reference and as checkpoint source. The PDF calls it a "2024 preprint". PSS cites it as ICLR 2025, which I could not verify first-hand (OpenReview blocked); `references.bib` uses an arXiv `@misc` with a note.

## B9. Locatello et al., ICML 2019 (PMLR 97:4114-4124), arXiv 1811.12359
URL: https://proceedings.mlr.press/v97/locatello19a.html . Depth: Theorem 1 and its proof read.

Theorem 1 constructs, for any factorised prior, bijections that preserve the marginal and entangle all coordinates. The construction for a Gaussian prior is a **fixed orthogonal matrix (Householder) applied in Gaussianised coordinates**; it is linear for `N(0, I)`. It is therefore not the radius-dependent twist `T_kappa` of PDF Sec. 5 and does not contain a nonlinear Gaussian-preserving map. **Decision:** KEEP for the non-identifiability remark. **Effect:** the PDF's statement "preservation and non-identifiability are not new" is right; the twist counterexample is not in Locatello and should be presented as an elementary calculation, not attributed.

## B10. Kakade 2001 (NeurIPS 14)
URL: https://proceedings.neurips.cc/paper_files/paper/2001/hash/4b86abe48d358ecf194c56c69108433e-Abstract.html . Depth: abstract and introduction. Standard natural-gradient reference for the optimizer-coordinate control. **Decision:** KEEP. **Effect:** none.

---

# C. Works found by the search that the proposal does not cite

Ordered by how much they threaten the claims.

## C1. Noise Hypernetworks: Amortizing Test-Time Compute in Diffusion Models (Eyring et al.), arXiv 2508.09968, NeurIPS 2025
URL: https://arxiv.org/abs/2508.09968 . Depth: Sec. 1-3.1 (HyperNoise formulation, KL derivation, Theorem 1) and Appendix A.1-A.4 (Assumption 1, Lemma 5, proof of the bound) read; experiments grepped only.

**Overlap.** A **learned nonlinear residual map of the initial noise of a frozen generator**, `T_phi(x0) = x0 + f_phi(x0)`, trained to maximise a reward with a KL-to-Gaussian penalty derived by change of variables. Invertibility is an **assumption** of the analysis (Assumption 1, global diffeomorphism), with `L < 1` Lipschitz continuity of `f_phi` given as a sufficient condition (Lemma 5, Appendix); the practical objective replaces the log-determinant by an L2 penalty on `f_phi`, justified when `L` is small (main text Sec. 3.1, Thm. 1). I did not find an architectural guarantee of invertibility or of preservation. It is trained on a set of prompts and **generalizes to unseen prompts** (Tab. 8), i.e. an amortised, source-trained noise map used on held-out inputs for the same reward family.

**What differs.** Text-to-image, distilled one-step generators, a single reward model at a time, soft KL regularisation (the pushforward is not equal to the prior), no mean-shift controller, no linear-subspace comparison.

**Decision.** KEEP as the closest published precedent for "learned, reward-trained noise map that is assumed invertible and transfers to unseen inputs". **Effect:** C3 and the amortisation half of C4 are not new in generative modelling. What remains new is exact preservation **by construction** (Noise Hypernetworks only penalises and assumes it), the policy/RL setting with held-out *rewards*, and the matched linear-subspace comparison.

## C2. Noise Policy Optimization (Shin et al.), arXiv 2610.21125, Oct 2026
URL: https://arxiv.org/abs/2610.21125 . Depth: ABSTRACT plus grep (no invertibility or subspace hits).

An amortised **flow policy over the noise space** of a frozen few-step generator whose pushforward is the reward-tilted output distribution. Learned nonlinear noise transport, trained on one reward, not prior-preserving. **Decision:** cite. **Effect:** same as C1 (learned noise transports for frozen generators exist; none is preserving by construction or evaluated across rewards).

## C3. CANDO / CNDO (Gao et al.), arXiv 2611.04543, 3 Nov 2026
URL: https://arxiv.org/abs/2611.04543 . Depth: abstract, introduction, related work, Sec. III-A (Eq. 2, the Gaussian-anchored residual) read; experiments and tables grepped only.

CNDO learns "state- and noise-conditioned directions around Gaussian latent samples" for a frozen policy, uses a soft conservative constraint instead of a fixed latent feasible region, and compares noise-space regularisers (DSRL tanh squash, LPS hypersphere projection, LP-DS). Same status as LP-DS: a learned noise-conditioned residual map, trained online on the target, not preserving. **Decision:** cite with LP-DS; baseline optional. **Effect:** reinforces B2.

## C4. Reward-Tilted Noise, RTN (Pechler, Curvo et al.), arXiv 2612.03730, 2 Dec 2026
URL: https://arxiv.org/abs/2612.03730 . Depth: abstract, introduction, Fig. 1 and the shared-actor passages read; method derivation and appendices grepped only.

Learns an observation-conditioned **Gaussian** noise actor for a frozen policy with KL regularisation toward the prior, trained from an action-space critic. It also reports a **shared** noise actor across LIBERO-10 tasks (46.8%), i.e. a limited multi-task transfer. Gaussian family, no invertible map, no subspace. **Decision:** cite. **Effect:** a shared noise actor across tasks is a weaker precedent for C4.

## C5. Expert-Inversion Priors, EIP (Jia et al.), arXiv 2612.14764, 9 Dec 2026
URL: https://arxiv.org/abs/2612.14764 . Depth: ABSTRACT plus grep.

Learned observation-conditioned **conditional Flow priors** over starting points inverted from expert actions, for frozen flow-matching policies (EIP-Flow, +25.8 points on FM-UNet). A learned nonlinear starting-point distribution, not preserving. **Decision:** cite. **Effect:** another learned nonlinear noise distribution for frozen policies; none is prior-preserving or reward-transfer trained.

## C6. Noise Space Learning for VLA Adaptation, NSL (Lu et al.), arXiv 2610.13943, 9 Oct 2026
URL: https://arxiv.org/abs/2610.13943 . Depth: abstract, introduction, Sec. 3.1-3.3 including Propositions 1-2 read; experiments and appendices grepped only.

Context-conditioned noise distribution for flow VLAs with an information-theoretic efficiency analysis; instantiated with PPO, SAC and AWR. Closest in spirit to the "restricted policy family" language and to having PPO as a learner. No map, no subspace. **Decision:** cite; check its theory before claiming C6 is new. **Effect:** C6 (the first-order energy statement) is a standard score-function identity (PDF says so); NSL's information-theoretic angle is different.

## C7. Learning Where to Steer / ASNS (Lu, Singh, Ma, Wang), arXiv 2609.38920, 30 Sep 2026
URL: https://arxiv.org/abs/2609.38920 . Depth: Algorithm 1, Sec. 3.1-3.3 (RFM and AGOP estimator, active subspace, Theorem 1, Proposition 1), Appendix A.3 and B.2.5 read; proofs in Appendix C and the experiments grepped only.

Offline multi-objective optimisation with flow models. Finds that objective functions of the noise are sensitive to a few directions, estimates them once per task through the **average gradient outer product** (Recursive Feature Machine), and steers the initial noise in that **linear reward-aware active subspace**, with a proof that the active subspace is optimal among rank-`r` subspaces for expected squared gradient capture. **This is prior art for the PDF's best reward-linear comparator `M`** (top eigenvectors of an expected outer product), though it uses pathwise gradients of a proxy, not the mean-shift (Hermite-1) coefficient `E[z b]`.

**Decision.** KEEP: cite as the source of the reward-aware linear subspace baseline and implement `M` with both the score-function estimator (PDF) and an AGOP estimator. **Effect:** C5's comparator is established; C5 is not novel, but the PDF never claimed it was. It also means "the best linear subspace" must be taken seriously (ASNS shows it is already effective).

## C8. Parrot: Data-Driven Behavioral Priors for RL (Singh et al.), arXiv 2011.10024 (2020; published venue not verified by me)
URL: https://arxiv.org/abs/2011.10024 . Depth: introduction, Sec. 3 (invertible mapping, real NVP, base-distribution initialisation) and the architecture appendix read; experiments grepped only.

Learns a **real NVP invertible mapping `f_phi(z; s)` from Gaussian noise to actions** from successful demonstrations of a range of tasks, then runs RL **in the noise space of the mapping on new tasks** (the RL agent keeps full control because the map is invertible). This is the nearest structural precursor to "learn an invertible nonlinear noise map from source data; run low-dimensional RL in its Gaussian base on new tasks".

**What differs.** The map **is** the generator (trained by maximum likelihood), it is not a prior-preserving automorphism inserted before a frozen pretrained generator, it is trained on demonstrations not rewards, and there is no comparison with a best linear subspace. Equivalence at initialization is a design property of Parrot's prior (the prior's samples are the demonstrations), not an exact reparameterisation of an existing policy.

**Decision.** KEEP and cite prominently; consider a Parrot-style baseline only if cheap. **Effect:** C4's structure (source-trained invertible map, new-task RL in the base space) is a known pattern. This reduces novelty of the *framing*; the reward-sensitivity objective and exact automorphism construction are what remain.

## C9. INNSteer (Nguyen, Le), arXiv 2606.08454, NeurIPS 2026; Curveball Steering, arXiv 2603.09313
URL: https://arxiv.org/abs/2606.08454 ; https://arxiv.org/abs/2603.09313 . Depth: ABSTRACT only (arXiv API).

LLM activation steering: INNSteer learns an invertible network `phi`, steers linearly in its latent space, and maps back by `phi^-1`; it reports gains over linear baselines. Curveball uses kernel PCA. Different domain (activations, no prior to preserve, no RL, no frozen noise). **Decision:** cite as the analogous "invertible nonlinear map then linear steering beats linear steering" evidence. **Effect:** weakens the claim that "nonlinear beats linear steering" is a new idea; it is new for noise-space RL only. A reviewer will cite INNSteer against RQ2.

## C10. The pair-rotation primitive: Latent Angular Watermarking (LAW, arXiv 2607.22386) and Geodesic Gaussian Preserving Flows (Morel et al., TMLR 2023, arXiv 2209.10873)
Depth (second pass): LAW Sec. 1, 3.1-3.3 (embedding, extraction, LAW-M), Property 2 statement read, proofs skimmed. GPF Sec. 3 (Proposition 1, Eq. 3-8, Lemma 2) and Appendix B.1.1-B.1.2 read; Sec. 4 (Euler geodesics) and experiments grepped only. TMLR is from the paper's own header ("Published in Transactions on Machine Learning Research (03/2023)").

**The REFRAME construction** (PDF Eq. 6): for a coordinate pair `(x_i, x_j)` with radius `r = ||(x_i, x_j)||`, rotate that pair by an angle `theta(r, x_rest)` that depends on the radius and on the coordinates left untouched. Because the pair's angle is uniform and independent of `r` and `x_rest`, a rotation by any function of `(r, x_rest)` preserves `N(0, I)` exactly, and is invertible (apply `-theta`).

**LAW.** Splits the noise into disjoint 2-D "encoding" pairs `x_i` and "reference" pairs `r_i`, and **replaces** the angle of `x_i` by `phi_r + pi/2` or `phi_r - pi/2` according to a watermark bit, keeping its radius (Eq. 1-3). So the output angle is a function of the reference pair and the bit, the radius is preserved, and the reference pair is untouched; in that structural sense it is a pair rotation whose angle depends on the untouched coordinates, but with two differences. (a) The rotation angle does not depend on the radius, and it is not a smooth learned function; it is a fixed, bit-dependent rule. (b) The paper itself states it **breaks the i.i.d. condition**: it derives "the closed-form autocorrelation matrix of the watermarked latent" and proves the induced correlations are "confined to a sparse, structured set of off-diagonal elements" (Property 2). It preserves **marginal** Gaussianity of the pairs (for an unbiased random bit) but not joint `N(0, I)`, and it is not used with a frozen policy or for reward. REFRAME's primitive differs in being exactly measure-preserving jointly (angle independent of the rotated pair's own angle) and parametrised for learning. LAW-M additionally sorts pairs by magnitude using a secret key, which makes the map data-dependent in the permutation. **Effect:** LAW is precedent for "rotate noise pairs relative to other pairs and call it Gaussianity-preserving"; it is not precedent for a learned, jointly exact, radius-dependent rotation. Cite it as related and state the difference.

**Geodesic Gaussian Preserving Flows (GPF).** Different construction. Proposition 1: a map `s` is Gaussian preserving iff `s(x) = sqrt(2) erf^{-1}( phi( erf(x / sqrt(2)) ) )` for some volume-preserving map `phi` of the cube `(-1, 1)^d` (their `erf` is the Gaussian distribution function, as the paper defines it), i.e. conjugation of a volume-preserving map by the coordinatewise Gaussian CDF. They obtain `phi` as the time-`T` flow of a divergence-free velocity field built from antisymmetric potentials `psi_{ji}` with boundary factors `(x_i^2 - 1)(x_j^2 - 1)` (Lemma 2, Prop. 2), and use it to compute an optimal-transport (Monge) map between a normalising-flow density and a Gaussian for disentanglement (Locatello-style latent). **Differences:** it works in the cube after a CDF transform, not by rotating pairs in Gaussian coordinates; it is a parametrised family of measure-preserving flows (a superset of what REFRAME needs), but trained for OT cost, not for reward or RL; its approximation caveats near the boundary are stated (Sec. 3.1). **Effect:** GPF proves the general principle (exactly Gaussian-preserving learned nonlinear maps are constructible); REFRAME's pair-rotation is a cheaper, closed-form special case. **Contribution 2 (the construction) is therefore known in principle and must be presented as an architecture choice, not a discovery.**

## C11. Other noise-steering papers opened (grouped)

| Paper | Depth | Relation | Decision |
|---|---|---|---|
| Golden Ticket, 2603.15757 (single fixed noise vector found by derivative-free search; abstract reports improvement on 46 of 51 tasks) | ABSTRACT plus grep | constant reward-trained noise, not a learned map. A search summary mentioned cross-task generalisation; I did not verify it in the text | cite |
| UniSteer 2605.10821, Flow Reversal Steering 2606.13675, Unlocking Hidden Skills 2611.39249, FlowDAgger 2607.08877 | ABSTRACT plus grep | steering by inversion of the decoder or by human data; change the noise distribution; none prior-preserving by construction | cite selectively |
| Flow-Reversed Action Anchors 2610.22852 | ABSTRACT plus grep | policy improvement through anchor noise | cite |
| OGPO 2605.03065 | grep only | full fine-tuning method that also uses a DSRL+ variant (per search summary) | cite |
| LeaP 2606.17408 (learnable state-conditioned diagonal Gaussian source prior used in policy training, per abstract), WarmPrior 2605.13959, The Gaussian Is Enough 2609.27070 (non-Gaussian priors do not help fine-tuning of LBMs) | ABSTRACT | change the source distribution **at pretraining**, not on a frozen checkpoint; 2609.27070 is cautionary evidence that source-distribution changes may give no downstream benefit | cite; 2609.27070 is a useful warning |
| Spectral Steering 2611.19572 | ABSTRACT plus grep | inverse-Jacobian-corrected guidance for output requests; geometry argument | cite optionally |
| RiDEx 2611.22052 (cites PSS; images) | ABSTRACT plus grep | reward-informed exploration subspaces of the denoising velocity field, a second example of reward-aware linear subspaces | cite |
| TACT 2612.14276, Active Noise Maps 2612.08215, AWLS 2610.27736 (text extraction failed), Safe Real-Time Steering 2609.21220, Bottleneck Latent RL 2605.19919, Latent Policy Steering 2603.05296 | ABSTRACT or TITLE | task-specific noise axes, LPS hypersphere projection, learned bottlenecks | cite where space allows; none constructs a prior-preserving nonlinear map |

## C11b. MAESN: Meta-Reinforcement Learning of Structured Exploration Strategies (Gupta, Mendonca, Liu, Abbeel, Levine), arXiv 1802.07245
URL: https://arxiv.org/abs/1802.07245 . Depth: ABSTRACT only (arXiv API). Venue not verified by me (the bib entry is a misc entry).

Found by the checklist query "meta-learned policy adaptation". It meta-learns, on source tasks, a **latent exploration space that injects structured stochasticity into a policy**, so that fast adaptation on new tasks uses prior experience. This is precedent for the "learn an interface on source tasks, adapt on held-out tasks" framing of C4. **Differs:** no frozen pretrained generator, no preservation of a base distribution, the policy parameters are meta-trained jointly, MDP tasks rather than reward changes of a fixed generator. **Decision:** cite. **Effect:** reduces the novelty of the transfer framing, not of the specific construction.

## C12. Seen only as titles or poster summaries (cannot be cleared)

- **Rotations on Latent Hyperspheres: a Geometry-Aware Guiding Framework for Diffusion Models** (Sacchetto, Diepold; NeurIPS 2026 poster 149879, https://neurips.cc/virtual/2026/poster/149879). Re-fetched 2026-12-12: the poster page shows only the abstract (plug-and-play RL that optimises the initial noise of frozen diffusion models, using "a rotation-matrix-based exploration scheme" motivated by the near-spherical geometry of high-dimensional Gaussians; tested on a Darcy-flow PDE model, a synthetic structured model and a text-conditioned model; "rotation-based exploration outperforms unconstrained exploration") and no PDF, arXiv or code link. Searches for a public copy: WebSearch on the exact title (only the poster page), arXiv API for the title phrase and for the author pair (no match), GitHub repository search (no match). `openreview.net/pdf?id=...` for the two OpenReview ids I had from the earlier search returns the same 403 challenge page; I did not try to bypass it. **Status: unread beyond the abstract; the page does not say whether the rotations are sample-dependent exploration moves or a learned, state- or reward-conditioned reparameterisation.** If the rotations are exploration moves (the abstract's wording "exploration scheme" suggests this), it does not overlap with a learned preserving map; this is an inference from one sentence, not a verified fact. A person with a browser should open the poster page and the OpenReview forum by hand and check the method section; this is the top unresolved residual risk.
- **Moment-Constrained Latent Steering for Flow Policy (MCFS)**, NeurIPS 2026 poster 154706: a statistical-budget (moment) constraint on the steering distribution instead of hard support. Abstract only.
- **Typicality Constrained Latent RL for Generative Policies** (ICLR 2027 submission cIlGZca87F) and **DS-GRPO** (ICLR 2027 submission fYjpvbs2cX): titles only (OpenReview blocked). Typicality constraints are in the same family as LoRN / LP-DS.
- Unread citations of DSRL (about 250) as listed in `SEARCH_LOG.md`.

## C13. Transfer of a learned interface to held-out tasks: shared actors and a shared editor
These bear on the "train on source rewards, evaluate on held-out rewards" part of C4.

- **RTN (C4 above)** trains one noise actor shared across tasks ("generalist") and reports it improves the frozen policy on LIBERO-10 (46.8% vs 45.2% DSRL-SAC and 42.6% base) and across MetaWorld's 50 tasks. Depth: abstract and shared-actor passages (see C4). A multi-task noise actor is therefore prior art for cross-task use of a noise-space interface; I did not verify whether any evaluation task is held out from actor training.
- **Sharing Corrections across Tasks: A Study of Generalizable Action Editing for Pretrained Robot Policies** (Huang, Lin, Liu et al.), arXiv 2611.38517, 28 Nov 2026. Depth: abstract, Fig. 1 and the grep of the full text (453 KB, 17 font warnings); method sections not read. A single shared **action-space** editor, trained by online RL on 112 source tasks, raises mean success on 18 editor-held-out LIBERO-130 tasks from 23.3% to 50.0-57.6% with no update on those tasks; rescue grows and harm falls with source breadth, and "the source-task ranking of six 16-task recipes does not carry over to held-out tasks". It is the closest protocol precedent (train an interface on source tasks, evaluate on held-out tasks, frozen base), in action space rather than noise space, with no preservation constraint. **Decision:** cite; it also warns that source-task rankings may not predict held-out rankings, which REFRAME's RQ should expect. **Effect:** the held-out-reward transfer protocol is not new for frozen-policy interfaces; what is untested is whether an exactly preserving noise map transfers better than the best linear subspace.
- **MAESN** (C11b above) is the older meta-RL precedent.
- **The Gaussian Is Enough: Flow-Matching Priors Do Not Help When Fine-Tuning Large Behavior Models** (arXiv 2609.27070). Depth: abstract. Finds that replacing the Gaussian prior by a closer non-Gaussian one, which helps from scratch, does not help when fine-tuning pretrained LBMs. Relevant as a caution that moving the noise distribution away from the pretraining prior may not matter for fine-tuning; it supports including a non-preserving ablation.

---

# D. Statements in the proposal to correct or soften

1. PDF p.4, PSS row: "orthogonal Gaussian reconstruction preserves the prior under Gaussian coordinates". True only for the uncontrolled complement. PSS Sec. III-B (a) states that the learned actor is bounded and non-Gaussian, so exact preservation does not hold for the deployed method. PSS is not a prior-preserving baseline.
2. PDF p.4, LARBRID row: "guarantees under a structured MDP". The guarantee assumes a known linear-MDP feature map and does not cover the learned-feature plus SAC pipeline (LARBRID App. G.2).
3. PDF p.18, DPPO "2024 preprint": PSS's reference list gives ICLR 2025; I could not confirm this first-hand.
4. PDF p.10: "Original DSRL/PSS [1,2]: Published SAC steering, if reproducible". PSS code does not exist publicly as far as I could find, and PSS's flow-matching checkpoints are author-trained and not released, so "original PSS" is a re-implementation by anyone but its authors.
5. PDF p.6 twist example: it is an elementary calculation. It is not in Locatello Theorem 1, whose Gaussian construction is a fixed orthogonal matrix.
6. PDF p.2 contribution 2, "a practical architecture for source-trained nonlinear Gaussian-preserving maps": the pair-rotation building block has direct precedent (LAW watermarking, Geodesic Gaussian Preserving Flows; Sec. C10). The contribution is the reward-sensitive training objective plus the held-out evaluation, not the architecture.

---

# E. Novelty verdict

**I found no work that does what REFRAME proposes, so the claim is not killed. It is thin, and every ingredient is already published.**

Nothing found combines all of: (i) a nonlinear map of a frozen generator's noise that preserves `N(0, I)` exactly by construction, (ii) trained on source rewards with a first-order mean-shift objective then frozen, (iii) used with a small low-dimensional mean-shift controller on held-out rewards, (iv) compared with the best reward-aware linear subspace. None of the six checklist phrases is used by any paper I could reach. Coverage limits (no Google Scholar, no OpenReview forum text, no Semantic Scholar, arXiv search not full-text, about 250 DSRL citers triaged only by title) are in `SEARCH_LOG.md`; I cannot rule out a paper I could not see.

What is **already known** and must not be claimed as new:

| Ingredient | Where it exists |
|---|---|
| RL on the noise of a frozen policy | DSRL 2506.15799 |
| Low-dimensional controlled subspace with Gaussian complement | PSS, LoRN |
| Reward-aware linear noise subspace from a gradient outer product | ASNS 2609.38920 (RiDEx for images) |
| Learned residual noise map of a frozen generator, assumed invertible (Lipschitz `L < 1`), reward-trained with a KL penalty, evaluated on unseen prompts | Noise Hypernetworks 2508.09968 |
| Learned nonlinear noise-conditioned map equal to the prior at initialization | LP-DS (ICML 2026), CNDO |
| Learned noise transports / flow priors for frozen generators | NPO 2610.21125, EIP-Flow 2612.14764 |
| Source-trained invertible noise-to-action map, then low-dimensional RL in its Gaussian base on new tasks | Parrot 2011.10024 |
| Invertible nonlinear map followed by linear steering beats linear steering | INNSteer 2606.08454 (LLM activations) |
| Gaussian-preserving pair rotations of initial noise (marginal only) and exactly Gaussian-preserving learned flows (CDF-conjugated, volume-preserving) | LAW 2607.22386, Geodesic Gaussian Preserving Flows 2209.10873 (TMLR 2023) |
| Training a shared noise or action interface on many tasks and testing on others | RTN 2612.03730 (shared noise actor), Sharing Corrections 2611.38517 (shared action editor, held-out tasks), MAESN 1802.07245, Parrot |
| Preservation and latent non-identifiability | Locatello 2019 and the PDF's own remarks |
| Score-function identity behind Props. 1-2 | standard, as the PDF says |

What is **plausibly new**, and therefore the only thing the paper can claim: the combination of exact prior preservation by construction **and** training on a first-order accessible-energy objective over source rewards **and** held-out-reward evaluation against the best reward-aware linear subspace at matched controller capacity. The paper's value is an empirical answer (RQ2) plus an honest account of when it fails (RQ4), not a new method class. It supports the **General** contribution type only if RQ2 is answered positively with several seeds; the theory (Props. 1-2, Sec. 5) is a standard identity plus a toy counterexample and does not justify the **Theory** type. If the answer is negative and the evidence is strong, **Negative Results** is the honest type (see `VENUE.md`).

## Revision after the second pass (2026-12-12)

**The verdict is unchanged: not killed, thin. It is narrower than before.** What the second pass changed:
1. The pair-rotation primitive is now checked against the full text. LAW preserves marginal Gaussianity only and explicitly creates correlations; GPF is a different (CDF-conjugated volume-preserving flow) construction. Neither is the learned, jointly exact, radius-dependent pair rotation. But GPF establishes that exactly Gaussian-preserving learned nonlinear maps are constructible, so contribution 2 is an architecture choice, not a new principle.
2. The held-out-reward transfer protocol is not new: RTN trains a shared (generalist) noise actor over tasks, 2611.38517 trains a shared action editor on 112 source tasks and tests on 18 held-out tasks, and MAESN and Parrot are older precedents. What is untested is exact preservation by construction trained on a first-order energy objective, against the best linear subspace.
3. CNDO is, by its own statement, "the same general form as LP-DS"; ASNS's AGOP is a second moment of the objective gradient `E[grad H grad H^T]`, which differs from the PDF's `M = E[g g^T / v]` built from mean-shift score-function gradients, so both are legitimate, different linear comparators.
4. LARBRID's Proposition 2 needs Assumption 3 (an optimal policy is realisable through the decoder from some latent policy) and Assumption 2 (deterministic decoder); its theorem holds only for a known linear-MDP feature map. A low-dimensional subspace controller is outside that guarantee.
5. A searchable earlier manuscript of "Rotations on Latent Hyperspheres" resolves the original uncertainty about its method. Section 3 and Appendix A.2 describe PPO choosing rotations as actions on the current noise, trained on each generation reward. The NeurIPS camera-ready remains inaccessible. Keep as related work on rotation-based exploration and check the camera-ready before submission. [Earlier manuscript](https://openreview.net/pdf?id=paIBfCuocO#page=17), [NeurIPS record](https://neurips.cc/virtual/2026/poster/149879)

## Strongest objection a reviewer will raise

> "Learned nonlinear noise maps that equal the prior at initialization already exist (LP-DS, CNDO, Noise Hypernetworks), reward-trained noise maps, assumed invertible, transfer to unseen inputs (Noise Hypernetworks), and invertible-map-then-linear-steering is known (Parrot, INNSteer). Exact preservation is not shown to matter: a zero-initialised residual map is equal to the base distribution at step zero too. The paper constrains the map to preserve the Gaussian and the controller to a k-dimensional mean shift, and then shows a gain only inside that restriction. A state-and-noise-conditioned controller (LP-DS) or a richer actor (the PDF's own invariance paragraph, p.6) already contains `T` followed by mean shift. If the gain comes from nonlinearity and amortised source training rather than from preservation, the preservation constraint is an unneeded restriction. If the gain comes only from the restriction, it is an artefact of the weak controller. Show it against LP-DS-style controllers and a non-preserving nonlinear map with identical training, at matched capacity, on several seeds and held-out rewards."

This objection is partly answered by the PDF's own risk table (p.15, "Natural gradient / rich actor wins", "Artificially created effect"), but the plan does not yet include the baselines that would answer it.

## Changes to the experiment plan that follow from this review

1. Add an ablation: the **same** `T` architecture and source training but without exact preservation (e.g. a residual map with the same capacity and a KL / norm penalty), to separate "nonlinear amortised source training" from "preserving".
2. Add an **LP-DS-style** (and optionally Noise-Hypernetwork-style) learned noise map as a controller baseline at matched parameter count. A matched mean-shift-only controller alone leaves the objection above open.
3. Implement the linear comparator `M` with both the score-function estimator and an **AGOP** estimator (ASNS), and cite ASNS.
4. Give every method the same critic input; run at least one condition with a LARBRID-style representation to test "critic is the bottleneck" (PDF p.15).
5. Use at least 3 seeds for every claim. PSS has 1 seed per condition in simulation, LARBRID 4 and DSRL 5, so the published baselines are themselves under-powered.
6. Check the NeurIPS camera-ready of **Rotations on Latent Hyperspheres** and the title-only items in Sec. C12 before submission. The earlier RLSO manuscript studies task-specific rotations of noise; REFRAME's comparison holds the source-trained reparameterization fixed and learns mean shifts under matched KL. [Earlier manuscript](https://openreview.net/pdf?id=paIBfCuocO#page=17)
7. Disclose AI assistance used for this literature work in the ICML AI Disclosure Statement (`VENUE.md`).

---

# F. Triage of the DSRL citers (OpenAlex, 2026-12-12)

Source: OpenAlex `cites:W4415164172` returned 309 works (the first-pass list had 307); 307 have an abstract in OpenAlex. I scanned title plus abstract for: invertible, bijective, measure/Gaussian/volume-preserving, reparameteriz, subspace, transfer, meta, normalizing flow, noise space, latent noise, initial noise, prior-preserving, pushforward, diffeomorphism. 67 matched at least one term; most "transfer" hits are sim-to-real or skill transfer and "initial noise" hits are noise-steering applications. **Abstract triage only**; the OpenAlex abstracts are publisher-supplied and I did not fetch the full text of any item below unless stated. Items are not exhaustive evidence of absence (OpenAlex coverage of recent arXiv papers is incomplete, and terms like "Gaussian-preserving" can be missing from abstracts).

Read further (abstract here, plus full text where stated in its own entry): PSS, LARBRID, LoRN, LP-DS, DLSRL, SteerGenPO, Noise Hypernetworks, NPO (2610.21125), CNDO/CANDO, RTN, NSL, EIP, Golden Ticket, UniSteer 2605.10821, Flow Reversal Steering 2606.13675, Hidden Skills 2611.39249, "The Gaussian Is Enough" 2609.27070 (abstract), "Sharing Corrections across Tasks" 2611.38517 (grepped). Among the 67 term-matched items (title and abstract inspected where listed below) and the titles of the rest, I found none describing a measure-preserving or invertible reparameterisation of the noise of a frozen generator; the unmatched items were not read.

Abstract-only, judged not overlapping (they use DSRL or steer noise, but with no learned preserving map or transfer of a noise interface): RFS 2602.01789 (residual flow steering), RLMM-Flow 2607.26460, GoldenStart 2603.14245, TACT 2612.14276 (a fixed force axis in the noise), RecallFlow 2611.23731 (a memory-dependent source distribution), Source-Lifted Flow Matching 2607.10206 (the source endpoint as a handle; trains the policy), Steering Policies with Emergent Registers 2612.01958 (steers through VLM attention, not noise), PEARS 2610.08784, GUARD 2611.10343, ABI 2611.30636, Safe Real-Time Policy Steering 2609.21220, AWLS 2610.27736 and Flow-Reversed Action Anchors 2610.22852 (titles and abstracts only; text extraction of 2610.27736 was blank), RL^2-VLA 2607.26991 (an RL-adaptive latent compositional steering of the VLA, "latent compositional" is not a noise map), The Low-Rank Structure of VLA RL 2609.34599 (low-rank parameter updates, not noise), Noise-Space Attribution of Chunk-Boundary Artifact 2603.11642 (analysis of noise effect on artifacts), ExpertGen 2603.15956, Steertuning 2610.18711, plus about 60 further matched items whose titles show no relation (VLA surveys, world models, reward models, benchmarks).

Not triaged beyond title and the term scan: the remaining about 240 citers with no term match. Two OpenAlex entries have no abstract.
