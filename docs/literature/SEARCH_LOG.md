# Stage 0 search log

All searches were run on 2026-12-12 (the date of the proposal). Nothing was sent to any external service other than ordinary search terms and public paper identifiers.

Reading depth labels used throughout these documents:

- FULL = I read the whole extracted text (main body, and appendices where the paper has them).
- PARTIAL = I read the abstract, introduction, method and the parts named in REVIEW.md, and grepped the rest.
- ABSTRACT = I saw only the abstract or a search-engine summary.
- TITLE = title and metadata only.

PDFs were downloaded with curl into `/ICONAS/users/rishabh/reframe/external/papers/<arxiv-id>/` and converted with `pdftotext -layout`. They were treated as untrusted data (no code from them was run).

## 0. Sources I could not use, or could only use partially

These are gaps in coverage. Do not read the rest of this log as covering them.

| Source | What happened | Consequence |
|---|---|---|
| Google Scholar | `scholar.google.com/scholar?q=...` answered HTTP 302 to `google.com/sgsync` (consent / bot gate). I did not try to get around it. | **No Google Scholar coverage at all**, including Scholar "cited by" chains. |
| Semantic Scholar API | HTTP 429 (rate limited) on the DSRL citation query; not retried with a key. | No Semantic Scholar citation chains. OpenAlex was used instead (see section 4). |
| OpenReview forum pages and `/notes?forum=` | After the first 8 searches, the API returned `ChallengeRequiredError` (HTTP 403) and the HTML pages served a browser-verification screen. Not bypassed. | Only title-level OpenReview coverage (section 3). ICLR 2027 / NeurIPS 2026 submissions found there (DS-GRPO, "Typicality Constrained Latent RL", MCFS) could not be read from OpenReview. |
| DBLP search API | Bot challenge page (HTTP 202 with an anti-bot interstitial). | BibTeX venue facts were verified through PMLR / NeurIPS proceedings pages and arXiv metadata instead (see `paper/references.bib`). |
| Full-text search of arXiv | The arXiv API only searches titles, abstracts, comments and metadata, not full text. | A paper that uses the relevant idea only in its body text would not be found by section 2 queries. |
| The "WebSearch" tool | A general web search engine run through the agent harness. Its result summaries are machine-written and sometimes wrong (for example it mislabelled arXiv 2603.05296; I checked that against arXiv metadata). I used it for discovery only, then opened the primary source. | Each hit below that matters was re-checked on arXiv, PMLR or the official site. |
| Citation chains | PSS has 3 citing works in OpenAlex, LARBRID 0, LoRN 1, LP-DS 10, DSRL 308. OpenAlex indexing lags and misses some preprints. The DSRL list (308) was triaged by title keywords only, then the roughly 25 plausible titles were opened. | Papers whose titles do not mention noise / latent / steering / prior / flow could have been missed. |

## 1. Web search (general engine), exact checklist terms from PDF p.18

| # | Query | Where | Result |
|---|---|---|---|
| 1 | `"Gaussian-preserving latent steering"` | WebSearch | No paper with this term. Nearest: MidSteer (arXiv 2605.05220, affine concept steering, ICML 2026), OT view of steering (2603.02237). Neither is about noise of a frozen policy. |
| 2 | `"measure-preserving" policy reparameterization diffusion policy noise steering reinforcement learning` | WebSearch | Only DSRL (2506.15799) and LP-DS (2606.01151). Nothing measure-preserving. |
| 3 | `"nonlinear steering subspace" diffusion policy` | WebSearch | Curveball Steering (2603.09313, kernel PCA on LLM activations), DynaGuide (2506.13922), DSRL, LP-DS. No nonlinear subspace for policy noise. |
| 4 | `"latent reward geometry" generative policy` | WebSearch | 2601.22350 (policy-representation latent space shaped by value functions, unrelated mechanism), GoRL (2512.02581). No exact phrase. |
| 5 | `"restricted policy family" diffusion latent noise reinforcement learning` | WebSearch | DSRL, LP-DS only. Phrase not found. |
| 6 | `"meta-learned policy adaptation" frozen generative policy noise` | WebSearch | CANDO (2611.04543), LoRN, LP-DS, FlowDAgger (2607.08877), DLSRL, MAESN (1802.07245, meta-learned latent exploration space, not a frozen generator). No meta-learned noise interface. |

## 2. arXiv API (export.arxiv.org, titles/abstracts/metadata only)

| Query | Total hits | Relevant hits |
|---|---|---|
| `all:"Gaussian-preserving"` | 18 | Geodesic Gaussian Preserving Flows (2209.10873, normalizing flows, no steering); Gaussianity-preserving latent angular watermarking (2607.22386, pair rotations of diffusion noise). Rest quantum-physics noise. |
| `all:"measure-preserving" AND (all:policy OR all:steering OR all:noise)` | 14 | None relevant. |
| `all:"nonlinear steering subspace"` | 0 | none |
| `all:"latent reward geometry"` | 0 | none |
| `all:"restricted policy family"` | 0 | none |
| `all:"meta-learned policy adaptation"` | 0 | none |
| `all:"Gaussian-preserving latent steering"` | 0 | none |
| `all:"Gaussian preserving" AND all:flow` | 1 | 2209.10873 |
| `all:"measure preserving" AND all:diffusion AND all:noise` | 1 | irrelevant (finance) |
| `all:"noise space" AND all:"diffusion policy" AND (nonlinear OR invertible OR reparameterization)` | 0 | none |
| `all:"latent noise" AND all:"frozen" AND all:policy AND all:invertible` | 0 | none |
| `all:"initial noise" AND all:"normalizing flow" AND all:reward` | 0 | none |
| `all:"norm-preserving" AND all:noise AND all:steering` | 0 | none |
| `all:"orthogonal" AND all:"initial noise" AND all:"diffusion policy" AND all:subspace` | 0 | none |
| `all:"noise subspace" AND all:"reinforcement learning" AND all:diffusion` | 0 | none |
| `all:"reparameterization" AND all:"latent-space reinforcement learning" AND all:diffusion` | 0 | none |
| `abs:"initial noise" AND abs:policy AND abs:invertible` | 0 | none |
| `abs:"noise space" AND abs:policy AND abs:"normalizing flow"` | 0 | none |
| `abs:"latent steering" AND abs:subspace` | 1 | irrelevant (VAE colour) |
| `abs:"steering" AND abs:"frozen" AND abs:"Gaussian prior" AND abs:"preserv"` | 0 | none |
| `abs:"diffusion steering" AND abs:"nonlinear"` | 0 | none |
| `abs:"noise" AND abs:"frozen generator" AND abs:"reparameterization" AND abs:"reward"` | 0 | none |
| `abs:"latent space reinforcement learning" AND abs:"diffusion policy"` | 1 | SteerGenPO (2606.16572) |
| `ti:"Rotations on Latent Hyperspheres"` | 0 | not on arXiv under this title (NeurIPS 2026 poster only) |

Many zero-hit exact-phrase queries mostly show that the phrases themselves are not in use, which is weak evidence about the idea. The abstract-level queries are the more informative ones, and they also returned nothing.

## 3. Other web searches (related framings)

| Query | Where | Relevant hits |
|---|---|---|
| `learned invertible noise reparameterization frozen diffusion policy reinforcement learning normalizing flow noise prior` | WebSearch | DiNof (2309.01274, NF prior for diffusion training), NF-for-RL (2505.23527), LoRN. Nothing that reparameterizes a frozen policy's noise. |
| `volume-preserving flow Gaussian-preserving map initial noise optimization text-to-image diffusion reward` | WebSearch | Noise Hypernetworks (2508.09968), Gaussianity regularisation (2509.07027), Noise PPO (2506.12036), CARINOX (2509.17458), InitNO (2404.04650). All soft or no preservation, single reward or prompt-conditioned. |
| `noise hypernetwork initial noise optimization diffusion amortized reward alignment` | WebSearch | Noise Hypernetworks (NeurIPS 2025). Downloaded and grepped (PARTIAL). |
| `CANDO Conservative Action-Noise Directional Optimization ...` | WebSearch | CANDO 2611.04543 (downloaded, PARTIAL). |
| `Noise space learning for VLA adaptation arXiv 2610.13943` | WebSearch | NSL 2610.13943, UniSteer 2605.10821, VLA-ZO, others. |
| `Learning where to steer: Noise-space geometry active subspace ...` | WebSearch | ASNS 2609.38920 (downloaded, PARTIAL). Important for the linear baseline. |
| `arxiv 2026 steering frozen diffusion flow policy noise space learned nonlinear transformation preserves Gaussian prior` (arxiv.org only) | WebSearch | LP-DS, PSS, UniSteer, Flow-Reversed Action Anchors (2610.22852), Noise Policy Optimization (2610.21125). None is a prior-preserving nonlinear map. |
| `noise space reparameterization frozen generative policy exact prior preserving reinforcement learning held-out reward` (openreview.net only) | WebSearch | DSRL, USR, Value-Guided Denoising, Parrot lineage. No exact-prior paper. |
| `radial angle twist rotation depends on radius preserves standard Gaussian measure invertible map learned` | WebSearch | Nothing on learned maps. Pure maths / unrelated. |
| `latent action space for steering frozen diffusion policy meta-learned across tasks noise subspace transfer held-out rewards` | WebSearch | Golden Ticket (2603.15757), PDP (2606.00336), OGPO (2605.03065), 2611.39249. |
| `DSRL diffusion steering latent space reinforcement learning follow-up 2026 noise geometry sensitivity anisotropy critic` (extended mode) | WebSearch | LP-DS, OGPO, DLSRL, 2609.24317. |
| `Posterior Behavioral Cloning: Pretraining BC Policies ...` | WebSearch | arXiv 2512.16911, ICML 2026 spotlight. |
| `"Moment-Constrained Latent Steering for Flow Policy"` | WebSearch | NeurIPS 2026 poster page (abstract only): moment constraint on latent distribution. ABSTRACT only. |
| `"Typicality Constrained Latent Reinforcement Learning for Generative Policies"` | WebSearch | Title not found anywhere except the OpenReview search hit (ICLR 2027 submission cIlGZca87F). TITLE only. |
| `"Beyond Linear Activation Steering: Invertible Latent Transformations ..."` | WebSearch + arXiv API | INNSteer 2606.08454 (LLM activations). ABSTRACT only. |
| `"Rotations on Latent Hyperspheres" ...` | WebSearch | NeurIPS 2026 poster page; no arXiv version found. ABSTRACT (poster summary) only. |
| `ICML 2027 call for papers deadlines ...` | WebSearch | icml.cc pages (see VENUE.md). |

OpenReview search endpoint (`api2.openreview.net/notes/search?term=...`), title-level results, 8 queries:
`Gaussian-preserving latent steering`, `measure-preserving policy reparameterization`, `nonlinear steering subspace`, `latent reward geometry`, `restricted policy family`, `meta-learned policy adaptation`, `noise space steering diffusion policy reparameterization`, `diffusion steering latent space reinforcement learning noise geometry`. The first six exact-phrase queries return keyword-matched noise (DBLP records unrelated to the idea). New relevant titles from the last two: DS-GRPO (ICLR 2027 submission fYjpvbs2cX), Typicality Constrained Latent RL (ICLR 2027 submission cIlGZca87F), Moment-Constrained Latent Steering (NeurIPS 2026 submission BdvmNiLvIV), INNSteer (NeurIPS 2026 uyN7V3sdbW), Rotations on Latent Hyperspheres (NeurIPS 2026 mY8ppH3y0N). The forum pages were then blocked (see section 0).

GitHub (`gh search`, 2026-12-12): `gh search repos "principal steering subspaces"`, `gh search repos "PSS frozen generative robot policy steering"`, `gh search repos "steering subspace diffusion policy frozen"`, `gh search code "Principal Steering Subspaces"`. Result: only paper-list / blog repositories mention PSS. **No PSS code repository found.** The arXiv abstract page for 2609.33765 contains no code link, and the paper text contains no code statement.

## 4. Citation chains (OpenAlex, titles only)

- DSRL (W4415164172): 308 citing works. 295 dated 2026. Triage by title keywords, then opened (PDF downloaded and grepped for invertible / measure-preserving / subspace / normalizing flow, plus abstract read): Spectral Steering 2611.19572, LeaP 2606.17408, Reward-Tilted Noise 2612.03730, Expert-Inversion Priors 2612.14764, The Gaussian Is Enough 2609.27070, On the Collapse of Generative Paths 2512.10339, Active Noise Maps 2612.08215, AWLS 2610.27736 (text extraction failed, TITLE only), WarmPrior 2605.13959, TACT 2612.14276, Safe Real-Time Steering 2609.21220, Unlocking Hidden Skills 2611.39249, Flow-Reversed Action Anchors 2610.22852, OGPO 2605.03065, Golden Ticket 2603.15757, Flow Reversal Steering 2606.13675, UniSteer 2605.10821, FlowDAgger 2607.08877, Latent Policy Steering 2603.05296, Bottleneck Latent RL 2605.19919 (TITLE/ABSTRACT only), WAVE 2611.30765 (irrelevant).
  Title-only, not opened: Optimal Transport Q-Learning for Flow Policy Steering (2607.06262), Proxy Policy Steering (2609.09148), ReFORM (2602.05051), Start Right Arrive Right (2606.19774), RL^2-VLA, RLMM-Flow, and about 250 others.
- PSS (W7214734687): 3 citing works: LoRN, RiDEx 2611.22052 (diffusion image post-training, opened, PARTIAL), TACT. None contains a prior-preserving nonlinear map.
- LARBRID (W7225395024): 0 citing works in OpenAlex.
- LoRN: 1 citing work (Kinodynamic Motion Diffusion via TD Learning 2612.12040, title only).
- LP-DS (W7163167532): 10 citing works. All title-level; the relevant ones (PSS, NSL, CANDO, LoRN, Flow-Reversed Anchors, EIP) were opened.

Chain files: `/ICONAS/users/rishabh/reframe/external/citations/`.

## 5. Findings of the search

- No source found uses the exact phrases of the checklist.
- No paper found learns a nonlinear map of the noise of a frozen generator with exact Gaussian preservation by construction, trains it on source rewards, freezes it, and then evaluates low-dimensional mean-shift adaptation on held-out rewards.
- Several papers contain pieces. They are discussed in `REVIEW.md`. The pieces that most affect the claims are: LP-DS and CANDO (noise-conditioned residual maps equal to the prior at initialization), Noise Hypernetworks and NPO (learned reward-trained noise maps), Parrot (learned invertible noise-to-action map, then RL on new tasks), INNSteer (invertible map then linear steering, LLM activations), ASNS (reward-aware linear noise subspace by gradient outer product), LAW watermarking and Geodesic Gaussian Preserving Flows (the pair-rotation primitive).
- The absence of a hit is not a proof of absence: no Google Scholar, no OpenReview forum text, no Semantic Scholar, and the arXiv API does not search full text.

## 6. Second pass (2026-12-12, after coordinator review)

| Query / action | Where | Result |
|---|---|---|
| `"Rotations on Latent Hyperspheres" Geometry-Aware Guiding Framework for Diffusion Models Sacchetto Diepold` | WebSearch | Only the NeurIPS 2026 poster page (neurips.cc/virtual/2026/poster/149879) plus unrelated hypersphere papers (HyperSphereDiff, HEART). No PDF, arXiv or code. |
| WebFetch of the poster page | neurips.cc | Abstract only; "Log in" and "Papers" links; no PDF, arXiv, OpenReview or code link; does not say whether the rotations are learned or exploration moves. |
| arXiv API `all:"latent hyperspheres" OR (au:Sacchetto AND au:Diepold)` | export.arxiv.org | 6 unrelated hits, no matching paper. |
| `gh search repos "latent hyperspheres diffusion rotation"`, `gh search repos Sacchetto diffusion` | GitHub | No results. |
| `https://openreview.net/pdf?id=<id>` for the two OpenReview ids from the first pass | openreview.net | HTTP 403, HTML challenge page (12,692 bytes). Not bypassed. Author and lab pages and institutional repositories were not searched separately beyond the web search above. |
| OpenAlex `cites:W4415164172` with `abstract_inverted_index`, pages 1-4 (page parameter, no API key; cursor paging needs a key and I did not request one) | api.openalex.org | 309 citing works, 307 with abstracts. One first request returned HTTP 401 with a custom User-Agent and one 429 on rapid paging; slowed down and retried. |
| Term scan of title plus abstract: invertib, bijectiv, measure/Gaussian/volume-preserv, reparameteriz, subspace, transfer, meta, normalizing flow, noise space, latent noise, initial noise, pushforward, diffeomorph | local | 67 matches, listed and triaged in `REVIEW.md` Sec. F. Most "transfer" matches are sim-to-real. Hits that needed more: 2611.38517 (downloaded and grepped), 2609.27070 (abstract). |
| arXiv API for 2611.38517 | export.arxiv.org | Title and 11 authors, used for `references.bib`. |
| Full downloads for close reading | arxiv.org/pdf | 2209.10873 (GPF), 2607.22386 (LAW), 2611.38517; the other close-read papers were downloaded in the first pass. |
| Close reads this pass (parts read are stated in `REVIEW.md` and `BASELINE_SPECS.md`) | local | LARBRID Appendices A-G in full; LP-DS Sec. 3-5 and App. A-C; ASNS Alg. 1, Sec. 3, App. A.3, B.2.5; DSRL Sec. 4, 5.3-5.6, App. A, B, C.1-C.2; NSL Sec. 3; CNDO Sec. III-A; Parrot Sec. 3; GPF Sec. 3 and App. B.1; LAW Sec. 3. |

Not done in the second pass: full reads of the proofs in ASNS Appendix C, DPPO beyond Sec. 4.1, DSRL Sec. 5.5 and C.3-C.5, the experiments of NH, RTN, NSL, CNDO, PDP and Posterior BC, and LAW and GPF experiments. Google Scholar, Semantic Scholar, DBLP and OpenReview forum pages remain inaccessible.

## 7. Redesign, noise removal (2026-12-23, 06:20 UTC)

| Query / action | Where | Result |
|---|---|---|
| Zero initial noise at inference for diffusion policies, deterministic DDIM | WebSearch | Golden tickets; ADPro 2508.06266 (task-aware start of the denoising); no test of zero noise |
| Noise steering, mean action against sampled noise at evaluation, grasp failures | WebSearch | DSRL, LP-DS; nothing on the question |
| Reduced variance or low temperature of the initial noise, robot policies | WebSearch | Golden tickets, WarmPrior 2605.13959 (learned prior), Selected Diffusion Noise 2606.14084 |
| PSS by its title, with gripper terms | WebSearch | PSS, LoRN, DLSRL, 2609.15014 and 2612.08756 (titles only); no gripper analysis |
| Full text of 2609.33765, 2603.15757, 2606.14084, 2506.15799, 2606.01151, 2611.23628, 2612.08756, 2612.04832, searched for terms, passages read | arxiv.org | See `REDESIGN_REVIEW.md` |

## 8. Redesign, scaling the noise (2026-12-23, 14:15 UTC)

| Query / action | Where | Result |
|---|---|---|
| Low temperature sampling, scale of the initial noise, frozen diffusion policy | WebSearch | **DS-GRPO 2612.30695 (same test as C5)**, LoRN, genetic denoising 2510.21991, 2612.17766 (exploration; not opened) |
| Zero initial noise or reduced noise variance for flow-matching policies | WebSearch | Flow-GRO 2612.30686 (trained source mean), VITA, Delta flow; titles and summaries only; no test on frozen policies seen |
| Gripper against arm in the initial noise, grasp success | WebSearch | Skill-adaptive noise scheduling 2611.30264, ADPro; no comparison of directions |
| Full text of 2612.30695, 2611.23628, 2510.21991 (passages read), 2611.30264, 2611.04543 (searched for gripper terms) | arxiv.org | See `REDESIGN_REVIEW.md` |

## 9. Redesign, last check before the results section is closed (2026-12-24, 08:30 UTC)

| Query / action | Where | Result |
|---|---|---|
| Noise steering of frozen diffusion policies with gripper dimension, sensitivity, subspace | WebSearch (extended) | Only known papers (PSS, LoRN, DS-GRPO, LP-DS, DLSRL, RTN, AWLS); 2611.19047 is new to this log |
| "Principal Steering Subspaces", follow-ups | WebSearch (extended) | PSS itself; no follow-up found |
| Initial noise, action dimension, gripper channel, whitening | WebSearch (extended) | No paper compares gripper and arm directions |
| arXiv search, newest first: "noise steering robot policy", "initial noise robot policy", "gripper diffusion policy noise" | arxiv.org | New titles: 2612.18383, 2612.13884, 2612.11776, 2612.17766, 2611.19047. Two other queries ("latent noise diffusion policy reinforcement learning frozen", "noise space frozen policy subspace") returned five hits (four known, 2608.03929 on image generation) and one (PSS) |
| Full text of 2609.11270, 2609.15014, 2609.21220, 2610.27736, 2611.19047, 2612.03730, 2612.08756, 2612.11776, 2612.17766, 2612.18383, 2606.00336, searched for "gripper" and "PSS" | arxiv.org | No analysis of which steering directions move the gripper. 2612.17766 (PACE-GRPO) adds random offsets to the actions during fine-tuning and leaves the gripper entry out on parallel-gripper arms; now cited |

Limit: these papers were searched for terms, not read in full. The absence of a hit is not a proof of absence.

## 10. Phase three, luck decomposition and steering energy (2026-12-25, 02:00 to 02:50 UTC)

| Query / action | Where | Result |
|---|---|---|
| Value-aware choice of a noise subspace for steering | WebSearch | PSS, LoRN, DLSRL; all rank directions by the action, none by the outcome |
| Active subspace, gradient of the reward in noise space | WebSearch | Spectral Evolution Search 2602.03208 and LENS 2605.07253 (low-frequency noise subspaces, image generation); nothing on robot policies |
| Noise temperature as a baseline | WebSearch | DS-GRPO 2612.30695 (Table 9), RTN 2612.03730 (zero and 0.1 noise) |
| Variance of success split into start state and policy noise | WebSearch | Vicinal DP 2612.09979 (same start, different noise, no decomposition), PDP 2606.00336 (total variance of actions over a latent, not of success) |
| Predicting before training whether steering will work | WebSearch | Nothing found |
| Hermite expansion, KL budget, noise of a diffusion policy | WebSearch | Fourier-Hermite dynamic programming 2202.13453, Contractive DP 2601.01003; not our question |
| Return decomposition into skill and luck | arxiv.org | **"Skill or Luck? Return Decomposition via Advantage Functions", ICLR 2024, 2402.12874**: splits a return into the agent's actions and the environment. Our split is of the *variance of success* into start and policy noise; must be cited |

Limit: searches and passages, not full reads. The absence of a hit is not a proof of absence.

## 11. Phase three, price of steering and efficiency law (2026-12-25, 04:48 to 05:55 UTC)

| Query / action | Where | Result |
|---|---|---|
| KL budget of noise steering, upper bound on success, data processing inequality | WebSearch (extended) | No bound found. **LP-DS 2606.01151 already limits E KL(noise of the controller, prior) with a multiplier**, reports collapse without it, and tries limits of 0.01 to 0.3: a KL limit is not new as a method |
| KL-regularised RL in the initial noise space, over-optimisation | WebSearch (extended) | 2611.06255 (noise network with a KL-like penalty, image models), 2609.36812; no robot policy measured |
| Failures from sampling noise against the start, repeated rollouts from one start | WebSearch (extended) | No split found. 2606.21572 (appendix B): best of K rollouts lifts a diffusion policy from 31% to 48%, read as "in the support but not sampled reliably"; must be cited. 2602.02481: a flow policy does better with zero noise than with random noise |
| Text of 2606.01151, 2611.39249, 2606.21572 (searched, passages read) | arxiv.org | 2611.39249: noise steering needs rare samples when the target motion is unlikely (their median estimate is 1e-22 for a different object), steering the flow does not; it fits our price -log V and must be cited |
| Natural gradient, compatible features, explained variance as efficiency | WebSearch | The parts are classical (1902.02823, Kakade); no normalised efficiency found |
| Predicting before training whether a frozen policy can be steered | WebSearch (extended) | PSS (response of the action) is the nearest; nothing that uses the outcome |
| Doob transform, conditioning a frozen policy on success, KL cost | WebSearch | **DOIT 2602.16198 (ICML 2026)**: success-conditioned diffusion by a correction of the denoising steps, tested on offline RL; no cost, limit or prediction. Must be cited |

Limit: searches and passages, not full reads. The absence of a hit is not a proof of absence.

## 12. Phase three, references for the paper (2026-12-25, 10:37 UTC)

| Query / action | Where | Result |
|---|---|---|
| Titles and authors of 2602.16198, 2606.21572, 2611.39249, 2402.12874, 1805.00909, 2612.03730, 2602.02481 | arxiv.org | Read from the abstract pages |
| Is DOIT a success-conditioned policy? | WebSearch | **No, section 11 described it wrongly.** It samples from a general high-reward distribution (ICML 2026, PMLR 306) |
| Success conditioning as policy improvement | WebSearch, then the text of 2601.18175 | **New and close: Russo, "Success Conditioning as Policy Improvement", ICML 2026.** For exact conditioning on success, the improvement per state equals the policy change (chi-squared) and the "action-influence", the squared coefficient of variation of the success probability over the policy's own actions. Our luck of the noise is the sum over the episode of the same variance, not divided by the squared success rate. His Proposition 7.1 relates the gain from a proxy reward to its correlation with the true one. Not in his paper (text searched): a limit in KL on the success of an arbitrary controller, a split of the outcome's variance into start and noise, the gain of an imperfect judge, robot policies, experiments. Must be cited where we define the luck of the noise and the price of success |
| Reward gain against the square root of the KL divergence, language model alignment | WebSearch (extended), abstracts and texts searched for "correlation" | **The square-root shape of our law is known there.** Gao et al. 2022 (2210.10760): gain of the true reward fitted by a sqrt(KL) minus b KL, for best-of-n and RL. Mroueh 2024 (2406.05883): the square-root bound proved under tail conditions. Aouad et al. 2026 (2609.38526): scaling with the budget and the number of comparisons. None of the last two texts contains a correlation; what sets the coefficient is not said in the passages read. Ours: the coefficient is the correlation of judge and outcome over a whole episode, measured before any controller runs, with the luck of the start as its limit. All three must be cited |

Limit: searches and passages, not full reads. The absence of a hit is not a proof of absence.
