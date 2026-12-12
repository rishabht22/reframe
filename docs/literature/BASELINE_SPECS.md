# Baseline implementation specifications: PSS, LARBRID, DSRL

Compiled 2026-12-12 from the papers (PDF pages are the PDF page numbers of the arXiv versions: PSS v1, LARBRID v1, DSRL v2 as downloaded) and from the public LARBRID and DSRL repositories (cloned shallowly, never executed). Everything marked "not stated" was not in the text I read. Reproducibility notes at the end of each section are my own assessment, not from the papers.

Shared context: all three work on the same RoboMimic / DPPO low-dimensional diffusion policies (`D = H * A = 4 * 7 = 28`, action chunk `H = 4`, executed prefix = full chunk), use DDIM so that `f(s, x)` is deterministic given `x`, and treat the initial noise `x` as the RL action.

Local copies: `/ICONAS/users/rishabh/reframe/external/papers/<arxiv-id>/` (PDF + text), `/ICONAS/users/rishabh/reframe/external/code/LARBRID/` (commit `6ada51b`, 2026-11-17).

---

## 1. PSS (Ni, Zhao, Song), arXiv 2609.33765 (8 pages, no appendix)

### Code and licence
- **No public code found.** Searches: arXiv abstract page (no link), the paper text (no code statement), `gh search repos` (3 queries) and `gh search code` (1 query) on 2026-12-12, which return only paper-list repositories. Authors are affiliated with XPENG Robotics / U. Michigan. A direct request to the authors is the only route I can see.
- Must be re-implemented. The method needs only forward evaluations of `f`.
- Flow-matching checkpoints used in the paper were trained by the authors (Sec. V-A, Table I) and are not stated to be released. The diffusion checkpoints are "released DDPM epsilon-prediction checkpoints" from the DPPO pipeline (p.4).

### Algorithm (Sec. III-B, p.3; Eqs. 3-7)
1. Before RL: roll out the frozen policy with i.i.d. `N(0, I_D)` initial noise to collect `N` states `s_j`. For each, draw one base noise `w_j ~ N(0, I_D)`.
2. For every coordinate `i` form the forward difference `R_j[i, :] = (f(s_j, w_j + delta e_i) - f(s_j, w_j)) / delta` (Eq. 3). `f` is the **normalised, decoder-clipped action chunk before environment unnormalisation** (p.3). Cost `N (D + 1)` policy evaluations (64 x 29 = 1856 for RoboMimic).
3. Response Gram matrix `C = (1/N) sum_j R_j R_j^T` (Eq. 4), uncentered. Eigendecompose `C = V diag(lambda) V^T`, sort descending.
4. `V_k` = first `k` eigenvectors, `V_perp` = the rest. One basis per task and per frozen checkpoint, **fixed during adaptation**.
5. Online: the SAC actor outputs `z_t in R^k` (squashed Gaussian). At every query the complement is resampled, `eps_t ~ N(0, I_{D-k})`, and the generator receives `w_t = V_k z_t + V_perp eps_t` (Eq. 5). The replay buffer stores `(s_t, z_t, r_t, s_{t+1}, d_t)`; the SAC target and actor loss (Eqs. 1-2) are evaluated in `z`-space; the complement is treated as environment stochasticity.
6. Response energy `E(k) = sum_{i<=k} lambda_i / sum_i lambda_i` (Eq. 7) is the diagnostic for choosing `k`. Ky Fan: `V_k` maximises `tr(U^T C U)` over orthonormal `U` (Eq. 6).

### Hyperparameters (Table I, p.4; Sec. V)
| Item | Value |
|---|---|
| Probe | `N = 64` states, `delta = 0.05` |
| Controlled dimension | `k = 8` primary (D = 28); sweep k in {2, 4, 8, 16, 28} on Diffusion-Square only |
| SAC | twin critics, automatic entropy tuning; lr 3e-4 for actor, critics and temperature; batch 256; target rate 0.005 |
| Discount | 0.99 (Square 0.999), applied once per query |
| Updates per transition | 30 (Lift), 20 (Can, Square) |
| Parallel training envs | 4 |
| Noise bounds of the controllable coordinates | `[-1, 1]` for Flow-Square PSS and `[-1.5, 1.5]` for Flow-Square full-latent; **not stated for the other tasks** |
| Action chunk | `H = 4`, `A = 7`, `D = M = 28` |
| Environment | RoboMimic low-dim multi-human datasets (300 demos, 6 operators), robosuite / MuJoCo; reward per DPPO pipeline |
| Observation dim | 19 (Lift), 23 (Can), 23 (Square) |
| Diffusion backbone | DDPM eps-prediction, DDIM sampling, 8 function evaluations; train denoising steps 20 / 20 / 100; MLP 512x3 / 512x3 / 1024x3 plus conditioning MLP [512, 64] (Square) |
| Flow backbone | same DiffusionMLP; linear path `x_tau = (1 - tau) w + tau a`, velocity `a - w`; AdamW lr 1e-4, wd 1e-6, batch 256, 3000 epochs, cosine decay after 100 warm-up steps, EMA 0.995; flow-time `t = (0.999 - u) / 0.999`, `u ~ Beta(1.5, 1)`; checkpoints at epoch 2500 (Lift, Square) and 3000 (Can); fixed-step Euler, 8 NFE |

### Tasks, budgets, seeds, evaluation
- Tasks: RoboMimic Lift, Can, Square with diffusion and flow generators (Table II lists six task-generator pairs; the text refers to "five matched pairs", presumably because Flow-Square uses different noise bounds for PSS ([-1, 1]) and full-latent ([-1.5, 1.5]) and so is not matched); one humanoid VLA study (closed-source 3B flow VLA, 10 trials per condition, 6/10 vs 2/10, no matched full-latent baseline).
- Evaluation: every **48,000** low-level actions (Lift, Can) or **64,000** (Square), 200 stochastic episodes per checkpoint, unsmoothed curves, summary = mean of the last five evaluations (Flow-Lift: last five at or before 2e6 steps of a ~4e6 run).
- Training length (figure axes, Figs. 5-7): about 0.6e6 low-level steps (diffusion Lift), 2e6 reporting horizon for flow Lift, and 4e6 for Can and Square.
- **Seeds: one training seed per simulation condition** (Sec. V-A and limitations, p.8). Ablations (basis and k) only on Diffusion-Square.
- Results to sanity-check a re-implementation against (Table II, final-window success, full-latent -> PSS): Diffusion Lift 0.981 -> 0.981; Can 0.831 -> 0.884; Square 0.716 -> 0.878; Flow Lift 0.773 -> 0.999; Can 0.302 -> 0.914; Square 0.362 -> 0.459. Table III (Diffusion-Square, k = 8): top 0.838, random 0.346, least 0.498; k sweep 2/4/8/16/28 = 0.519/0.714/0.838/0.129/0.445. With one seed these numbers are not reliable targets.
- Spectra (Fig. 4): at `k = 8` diffusion policies retain at least 97.9% of response, flow policies 84.2-98.1%, isotropic reference 28.6%.

### Initial noise distribution
Probe: i.i.d. `N(0, I_D)`. During RL the first `k` coordinates come from a **bounded, non-Gaussian** SAC actor; only the complement is exactly Gaussian (Sec. III-B (a), p.3). So PSS does not start from the exact base distribution in the controlled coordinates.

### Notes for re-implementation
- `C` is an uncentered average of Jacobian outer products, not a covariance; no mean-subtraction.
- With `k = D` PSS reduces to full control in a rotated bounded box, not identical to DSRL (p.3).
- For REFRAME's matched variant (mean-shift PPO on `U = V_k`) the SAC actor and squashing are dropped; label it "PSS-style linear-k", not PSS (PDF p.8).

---

## 2. LARBRID (Liang, Yang, He, Kurniawati), arXiv 2611.07275 (34 pages)

### Code and licence
- Repository: `https://github.com/Maincode-Research/LARBRID` (README clone line points to `YC-Liang/LARBRID`; the Maincode URL resolves). Created 2026-11-03, last push 2026-11-16, HEAD `6ada51b` "update read me", 0 stars.
- **Licence: MIT**, "Copyright (c) 2026 Maincode" (repository `LICENSE`).
- Contents: `online/` (PyTorch; vendored copies of DPPO and Stable-Baselines3, both with their own LICENSE files; DPPO repo is MIT) and `offline/` (JAX; built on FQL). The online `train.py` / `utils.py` are derived from the **DSRL repository, which has no licence file**, so the MIT grant of the LARBRID repo may not cover that lineage. Treat as research-use only until clarified with the authors.
- pi0 code is in a separate repository `Maincode-Research/LARBRID-Pi0` (MIT per GitHub metadata, last push 2026-11-16); not inspected.
- Checkpoints: the README points to the **same Google Drive folder as DSRL** (`drive.google.com/drive/folders/1kzC49RRFOE7aTnJh_7OvJ1K5XaDmtuh1`), to be placed in `online/dppo/log`. I did not open the Drive folder; its licence is not stated.
- Entry points: `python train.py --config-path=cfg/robomimic --config-name=larbrid_can.yaml` (or `larbrid_{lift,square}.yaml`, `larbrid_psi_transport.yaml`; Gym: `cfg/gym/larbrid_{hopper,walker,halfcheetah}.yaml`). DSRL configs `dsrl_*.yaml` are in the same folders.

### Algorithm (Sec. 4, Algorithm 1, p.5; Sec. 4.1 Eqs. 1-4)
Per environment step: (3) sample a batch; (4) update the action feature `phi_theta1(s, a)` by diffusion spectral representation score matching (Eq. 3, noise schedule beta, VP schedule, 50 DDPM steps); (5) update the noise feature `psi_theta2(s, w)` by MSE to `phi_theta1(s, Phi(s, w))`; (6) update `Q_zeta` by TD (Eq. 4, `Q = zeta2^T sigma(zeta1^T phi)`), target Polyak 0.005, a slowly moving target copy of `phi`; (7) update the Gaussian noise policy `pi_dp,rho(w | s)` by minimising `alpha log pi - Q(psi(s, w))` (SAC); (8) update `alpha`. Warm-up: roll out the frozen policy with `w ~ N(0, I)`. Variants: **psi-only** (skip line 5; used for Transport and pi0, needs noises stored in the buffer), **phi-only** (LARBRID-I, offline, FQL-based). The "Bridge Equation" is `Q(s, Phi(s, w)) = <phi, zeta> = Q~(s, w)` (Eq. 2). The separate-critic ablation is `LARBRID-SC`.
- Theory (Props. 1-3, Thm. 1, pp.4-7; App. C-G): linear-MDP assumption with a **known** feature map; Thm. 1 is FTPedel's near-optimal online-episode bound with the frozen policy as a virtual offline dataset. App. G.2 states no end-to-end guarantee for learned features plus SAC.

### Hyperparameters (Table 4, p.27; App. H, pp.23-26; code configs)
| Item | Paper value | Code value (`online/cfg/...`) |
|---|---|---|
| Representation lr | 1e-4 | `ddpm_lr 1e-4` |
| Other lr | 3e-4 | `actor_lr 3e-4` |
| Target rate tau | 5e-3 | `tau 0.005` |
| Target entropy (online) | 0 | `target_ent 0.0` |
| Actor / critic hidden layers | 2 | `actor_num_layers 2`, `critic_num_layers 2`, `num_layers 2` |
| Actor / critic width | **512 (Table 4)** but **1024 in App. H.1 text** | 1024 (RoboMimic Can/Lift/Square), 512 (Gym, Transport psi-only). The paper is internally inconsistent; the code matches H.1 for RoboMimic. |
| Feature dim `d`, `phi`, `psi` | 512, 2 hidden layers of 512 | `feature_dim 512`, `phi_hidden_dims [512]` |
| Critics | 2 online, 10 for pi0 | `n_critics 2`, `critic_backup_combine_type min` |
| Batch size | 256 | `batch_size 256` |
| DDPM steps for representation | 50 | `sample_steps 50` |
| Action chunk | 4 (8 for Transport) | `act_steps 4` |
| Gradient steps per update (UTD) | 20 | `utd 20` |
| Discount | 0.99 online, 0.999 pi0 | `discount 0.99` |
| Noise action bound | not in Table 4 | `action_magnitude 1.5` (Lift, Can, Square, Gym), `1` (Transport); the SAC action space is a box of that half-width (`env_utils.py:191`) |
| Warm-up rollout steps | "1500 samples" (App. H.1) | `init_rollout_steps` 1501 (Lift, Can), 2001 (Square, Gym), 20001 (Transport) |
| Parallel envs | not stated | `n_envs 2` in `larbrid_can.yaml` (comment says 4), 4 in the Gym configs |
| Backbone sampling | DDIM | `ddim_steps 8`, `denoising_steps 20`, `use_ddim True`, `randn_clip_value 3`, `denoised_clip_value 1.0` |
| Evaluation | not stated in text | `eval_interval 3000`, `num_evals 200`, `n_eval_envs 10` |

### Checkpoints (all from DPPO / DSRL; paths in the configs)
- RoboMimic Lift: `lift_pre_diffusion_mlp_ta4_td20/2024-06-28_14-47-58/.../state_5000.pt`; Can: `can_pre_diffusion_mlp_ta4_td20/2024-06-28_13-29-54/.../state_5000.pt`.
- Square: `square_pre_diffusion_mlp_ta4_td100_ddim-100steps/2025-04-11_19-13-26_44/.../state_3000.pt` (the 100-step Square policy trained for DSRL, identical to `dsrl_square.yaml`); Transport: `transport_pre_diffusion_mlp_ta8_td100_ddim-100steps_size2048/2025-04-21_08-40-08_47/.../state_3000.pt`.
- Gym: `{hopper,walker2d,halfcheetah}-medium-v2_pre_diffusion_mlp_ta4_td20/2024-06-12_*/.../state_3000.pt`.
- pi0: `s3://openpi-assets/checkpoints/pi0_libero` and `pi0_aloha_sim` (App. H.4, p.26).

### Tasks, budgets, seeds
- Online (Sec. 6.1, pp.7-8): RoboMimic Lift, Can, Square, Transport; Gym Hopper, Walker2D, HalfCheetah; baselines DSRL, DPPO, IDQL, same checkpoints and public code. Transport uses the psi-only simplification for all methods (DSRL-SAC).
- Training length read off the figure axes (Figs. 2-3, p.8): Gym 1.5e6 steps; Lift, Can, Square 1.6e6; Transport about 5e6. The text gives no step counts; the code's `total_timesteps` defaults to 2e7 unless overridden (only HalfCheetah sets 1.5e6).
- **Seeds: 4** (Sec. 6.1, p.8; checklist, p.30), mean and standard error. Offline OGBench 4 seeds, 1M steps (500K visual); pi0 tasks AlohaTransferCube, Libero turn-on-stove and open-drawer (Fig. 4).
- Headline claims: at least 21% more reward on HalfCheetah, about 70% better than DSRL on Transport; up to 2-3x gains.

### Initial noise distribution
Warm-up rollouts `w ~ N(0, I)` (Def. 3). The learned `pi_dp,rho` is a SAC Gaussian actor with a tanh-bounded box (`action_magnitude`). In `collect_rollouts` the warm-up noise is **clipped to the box for the SAC-type variants** (`dsrl_sac`) but not for `dsrl_na` / `larbrid` (`utils.py`, lines 184-188 of the LARBRID copy), so the warm-up distribution differs between variants. In the DPPO `DiffusionModel` `controllable_noise: True` passes the noise through unchanged; with DDIM the per-step `std` is zero so the `randn_clip_value` clip does not alter the initial noise (`diffusion.py`, lines 284 and 300-315). Native initial noise is therefore an unclipped `N(0, I)`.

### Notes
- Theory appendices A-G read in full (second pass). Props. 1-2 need Assumption 1 (the base MDP is a linear MDP with a known feature `phi*`), Assumption 2 (deterministic decoder) and Assumption 3 (an optimal policy is realisable as the pushforward of some latent policy through the decoder); Prop. 3 shows the warm-up rollouts are a valid offline dataset with covariance concentration `O(sqrt(N d log(dH/delta)))`; Thm. 1 is the FTPedel minimax bound on that latent linear MDP; App. G (Prop. 4, Cor. 1-2) bounds the learned-feature error `<= 2 L_match + 2 L_act` in distribution, and G.2 states that no end-to-end guarantee covers learned features plus SAC. Assumption 3 requires the **full** noise space, so a restricted subspace controller (PSS, REFRAME) is outside it.
- LARBRID needs the DSRL stack (Python 3.10, DPPO fork with robomimic and gym extras, SB3 fork). A GPU is required; I did not run anything.
- LARBRID has not been independently replicated; OpenAlex lists no citing work (2026-12-12).

---

## 3. DSRL (Wagenmaker et al.), arXiv 2506.15799, CoRL 2025 (PMLR 305:258-282)

### Code and licence
- Repository `https://github.com/ajwagen/dsrl` ("Official implementation ... CoRL 2025"), last push 2025-08-05, 248 stars. **No LICENSE file** in the repository root (GitHub reports `license: null`), so by default all rights are reserved; confirm with the authors before redistributing or modifying beyond private research use. It vendors forks of DPPO (MIT upstream) and Stable-Baselines3 (MIT).
- Checkpoints: Google Drive folder (same URL as above), licence not stated. Not opened by me.
- Entry point `train_dsrl.py` with `cfg/` configs (`dsrl_{lift,can,square,transport}.yaml`, Gym).

### Algorithms
- **DSRL-NA** (noise-aliased, Algorithm 1, p.6): action-space critic `Q^A` trained by TD on `(s, a, r, s')`; noise-space critic `Q^W(s, w)` fitted to `Q^A(s, f(s, w))` (distillation); actor `pi^W(s)` updated against `Q^W` with an entropy penalty identical to SAC; replay stores the executed action, so any `w` can be relabeled.
- **DSRL-SAC**: standard SAC with the noise as the action. Used for Robomimic Transport and the pi0 and real-robot experiments.
- Latent action bound (App. B, p.19): the actor output is restricted to a box `[-b_W, b_W]^d`; `b_W` in `[1, 3]` online, `[0.5, 1.5]` offline.
- Best practices (App. B): UTD at least 20, layer norm on actor and critics, wide MLPs (up to 2048), action-magnitude bound.

### Hyperparameters (App. C.1, Tables 3-5, pp.20-21)
- Common (Table 3): lr 3e-4; batch 256; Tanh activation; target entropy 0; target rate 0.005; 3 actor and critic layers; 2 critics; 4 environments.
- RoboMimic (Table 4), Lift / Can / Square / Transport: chunk 4/4/4/8; hidden 2048/2048/2048/128; gradient steps per update 30/20/20/20; `Q^W` update steps 10/10/10/-; discount 0.99/0.99/0.999/0.99; **`b_W` 1.5/1.5/1.5/1**; initial warm-up steps 24,000/24,000/32,000/320,000; `pi_dp` train denoising steps 20/20/100/100; inference steps 8/8/8/100.
- Gym (Table 5), Hopper / Walker2D / HalfCheetah: chunk 4; hidden 2048/2048/1024; 20 gradient steps per update; `Q^W` steps 10; discount 0.99; `b_W` 1.5/2.5/1.5; initial steps 32,000; denoising 20 train, 5 inference.
- Offline (Tables 6-7) and pi0 / real-robot tables (Tables 8-11, App. C) not summarised here. pi0 uses 10 critics and noise tiling across the chunk.
- Baselines (DPPO, IDQL, DQL, DIPO, QSM) use the DPPO implementations and hyperparameters; for each baseline both a with-noise and a no-noise DDIM variant were run and the better reported (C.1).

### Tasks, budgets, seeds
- Online (Sec. 5.1, p.7, Figs. 3-4): Robomimic Lift, Can, Square, Transport and Gym Hopper, Walker2D, HalfCheetah, **5 seeds**, mean and one standard error. DSRL-NA everywhere except Transport (DSRL-SAC). Axis extents read from the figures: Lift and Can about 1e6 steps, Square about 2e6, Transport about 1e7, Gym 2e6-5e6. Offline OGBench: 10 tasks, **4 seeds**, 1M gradient steps, 10 critics (Sec. 5.2, Table 1). pi0: **3 seeds** (Fig. 8, Sec. 5.3, p.10). Real-robot experiments (Franka, WidowX) are described in App. C; I did not extract their seed counts.
- Checkpoints: Lift, Can and Gym from DPPO (identical to DPPO's fine-tuning experiments); Square and Transport newly trained with 100 denoising steps instead of 20 (p.7). pi0: `pi0_libero`, `pi0_aloha_sim`; DROID checkpoint for the real-robot pi0 experiment (App. C.5).
- Compute: one NVIDIA A5000 for the online experiments (C.1).

### Initial noise distribution
Warm-up: rollouts of `pi_dp` with `w ~ N(0, I)` fill the buffer ("Initial rollouts", C.1). The deployed actor is a bounded actor on the box above; no statement that it starts as `N(0, I)`. In the released `utils.py`, warm-up noise is `randn` and is clipped to `+-action_magnitude` **only** for `dsrl_sac` (lines 166-171 of the cloned copy).

### Notes
- DSRL-NA and DSRL-SAC are different algorithms with different critics. The PDF's "DSRL" baseline must name which one.
- A Gaussian mean-shift controller is not DSRL; for strict preservation comparisons run mean-shift variants (PDF p.8) and report both.

---

## 4. Reproduction checklist for the Stage 1 build

1. Fetch the shared checkpoint folder (needs a licence check; if only the Drive link exists, record the commit and file hashes locally).
2. Re-implement PSS (about 20 lines for the probe plus the actor wrapper); there is no public code.
3. Run DSRL-NA with the LARBRID/DSRL configs unchanged for Can, Square, Lift as a sanity run before any REFRAME comparison; expected final success near 1.0 for Lift and Can, high for Square (DSRL Fig. 4).
4. Report the number of seeds actually run. The published baselines have 1 (PSS), 4 (LARBRID) and 5 (DSRL online) seeds, so they cannot be treated as reference distributions.

---

## 4. LP-DS (Simsir, Oguz), ICML 2026, PMLR 306:113360-113374, arXiv 2606.01151: implementation spec for an "LP-DS-style" controller

Read in full: Sec. 3-5 and Appendices A-C (the code is not linked in the paper; I did not find a repository). It is built on the DSRL-NA codebase ("Implementation given by DSRL is used", App. A.1). It is the nearest published learned noise-conditioned map, so a matched-capacity version is the main controller baseline.

### Policy and objective
- Frozen deterministic decoder `Phi(s, w)` (DDIM or flow ODE). Draw `eps ~ N(0, I_d)`, query `w = eps + Delta_theta(s, eps)` (Eq. 4, Alg. 1 line 4). `Delta_theta : S x W -> W` is a state- and noise-conditioned network; `Delta_theta = 0` recovers the base policy exactly.
- Trust-region constraint: `E_{s, eps} ||Delta_theta(s, eps)||^2 <= delta` (Eq. 7), a surrogate for `E_s KL(q_theta(.|s) || N(0, I))` using the small-Jacobian approximation `KL ~ (1/2) E ||Delta||^2` (Eq. 6, from Noise Hypernetworks). Lagrangian `L(theta, alpha) = E[ Q^W(s, eps + Delta_theta(s, eps)) - alpha (||Delta_theta||^2 - delta) ]` (Eq. 8); saddle `min_{alpha >= 0} max_theta L` (Eq. 9).
- Per environment step (Alg. 1): (1) collect with the steered policy and store `(s, a, r, s')` (**actions**, not noises); (2) action critic TD update `y = r + gamma * Qbar^A(s', Phi(w'; s'))` with `w' = eps' + Delta_theta'(s', eps')` using the target actor; (3) distillation `L_phi = E_{s, eps~N(0,I)} (Q^W_phi(s, eps) - Q^A_psi(s, Phi(eps; s)))^2` (the DSRL-NA step, on base-prior noise); (4) actor ascent `theta <- theta + eta_theta grad L`; (5) dual update `alpha <- [alpha + eta_alpha * E ||Delta_theta(s, eps)||^2 - delta]_+` (Eq. 10, projected gradient ascent on the multiplier); (6) target updates.
- Note the actor is evaluated through `Q^W(s, w)` on `w = eps + Delta`, but `Q^W` is distilled only at `w = eps ~ N(0, I)`, so it is queried off its training distribution whenever `Delta != 0`; the trust region is what keeps this tolerable.

### Hyperparameters stated
- `delta` (single new hyperparameter): 0.35 for RoboMimic Square, Can, Walker2D, HalfCheetah, Adroit Pen/Door/Relocate; 0.10 for Lift and Adroit Hammer; 0.50 for Hopper (Table 2). Toy study: delta in {0.01, 0.05, 0.1}; sensitivity: values above 0.1 behave similarly (0.35, 0.5, 0.66).
- All other settings "inherited unchanged from the DSRL configuration" (App. A.1, A.3): for RoboMimic and Gym, DSRL App. C.1 values (see Sec. 3 above: lr 3e-4, batch 256, `b_W` 1.5 etc., 2048-wide critics for RoboMimic).
- Adroit (Table 1): hidden size 256, UTD 10, `Q^W` update steps 10, gamma 0.99, action-magnitude bound 2.5, initial environment steps 2,000, ODE backbone, 3 actor/critic layers, 2 critics, target entropy 0 for DSRL. Hard clip `b_W` 2.5 on Adroit; the toy task uses 1.5 for DSRL.
- Seeds: 6 for the main benchmarks (Fig. 3), 3 for entropy analyses and ablations (App. A.4); same seeds across methods. Evaluation is deterministic decoding (DDIM or ODE).
- Ablations: removing the Lagrangian term destabilises learning and collapses entropy; removing only the hard noise clip does not (Sec. 5.3); an action-space residual variant LP-DS-A is worse (Sec. 5.5).

### NOT stated in the paper (must be chosen and reported by us)
- The architecture of `Delta_theta` (depth, width, input concatenation, output activation; Adroit says only 3 layers of width 256 for the actor/critic family), its **parameter count**, `eta_theta`, `eta_alpha`, the initial `alpha`, how `Delta_theta = 0` is achieved at initialisation (the algorithm lists `Delta_theta ~ 0` in line 1; I assume a zero or near-zero final layer), the dual-update batch (expectation over the replay batch assumed), whether `Delta_theta` shares the DSRL actor's tanh squashing, and any code release.
- Whether the hard clip `||w|| <= 100` of Fig. 2 applies to LP-DS in the main runs (the ablation says LP-DS without hard clipping "remains competitive").

### How to build the matched-capacity "LP-DS-style" baseline
1. Same decoder, same warm-up, same critic code as the DSRL-NA baseline in Sec. 3 so that only the actor family differs.
2. `Delta_theta`: MLP on `[s, eps]` (input `obs_dim + D`, output `D`), hidden width and depth chosen so that `#params(Delta_theta)` equals `#params` of the REFRAME controller plus the map `T` (the REFRAME controller is `mu(s)` of output dimension `k`, plus the frozen `T`); report both numbers. Zero-initialise the last layer. Parameter count of a plain MLP: `(in + 1) h + (L - 1)(h + 1) h + (h + 1) D`.
3. Lagrangian: `delta` from Table 2 of the paper for the task (or a sweep over {0.1, 0.35, 0.5}); `alpha` initial 1.0 (our choice, state it), `eta_alpha` equal to the actor learning rate (our choice, state it); log `E||Delta||^2` against `delta`.
4. Report it as "LP-DS-style (our re-implementation from the paper)", not "LP-DS", because the paper omits the items above.
5. Keep a mean-shift-only variant (`Delta` independent of `eps`) as a control; the paper's `Delta(s, eps)` depends on the noise, which gives it a nonlinear pushforward that REFRAME's controller does not have.

---

## 5. ASNS estimator (Lu, Singh, Ma, Wang), arXiv 2609.38920: exact reward-aware linear comparator

Read: Algorithm 1, Sec. 3.1-3.3 (Eq. 7-10, Theorem 1, Proposition 1), Appendix A.3 (Table 4) and B.2.5. Proofs (Appendix C) not read. Setting: offline multi-objective optimisation with a flow model `Phi_theta`, objectives `f_a`, weights `w`; scalar `H_w = sum_a w_a g_a` where `g_a(z) = f_a(Phi_theta(z))`. No public code was checked (not looked for in this pass).

### Estimator (once per task, independent of the trade-off weight `w`)
1. Draw `z_1..z_n ~ N(0, I_D)`, decode `x_i = Phi(z_i)`, score `y_i = f_hat(x_i)` (proxy values).
2. For each objective `a`, fit a **Recursive Feature Machine** on `{(z_i, y_{i,a})}`: kernel ridge regression with a Laplace kernel under a Mahalanobis metric `M_a`, initialised `M_a^(0) = I_D`, iterated `T` times by `M_a^(q+1) = (1/n) sum_i grad phi_a^(q)(z_i) grad phi_a^(q)(z_i)^T` (Eq. 7), where `phi_a^(q)` is the kernel ridge fit under `M_a^(q)`. Kernel-machine gradients are closed-form. Keep the final surrogate gradients.
3. Cache `C_ab = (1/n) sum_i grad phi_a(z_i) grad phi_b(z_i)^T` (D x D blocks).
4. Per weight: `M_hat_w = sum_{a,b} w_a w_b C_ab` (Eq. 8), eigendecompose `M_hat_w = sum_j lambda_j u_j u_j^T`, retain the top `k_eff(w) = min{ r : sum_{j>r} lambda_j < eps_rank sum_j lambda_j }` directions (Eq. 9), or soft weights `beta_j = (lambda_j / lambda_1)^alpha`.
5. Orientation: `sigma_j = sign(corr( <z_i, u_j>, w^T y_i ))` over the cache (Stein's identity gives the sign of the mean derivative).
6. Steering (Eq. 10): `z_w = z + gamma sum_j beta_j sigma_j u_j`, then decode `Phi(z_w)`. This is a **mean shift** of the Gaussian noise, so like REFRAME's controller it leaves the prior only by a shift.

The single-objective case, which is what an RL reward needs, is `m = 1`: `M_hat = C_11`, the AGOP of the fitted surrogate. The AGOP is the second moment `E[grad H grad H^T]` of the objective's gradient, not the PDF's `M = E[g g^T / v]` built from score-function mean-shift gradients; the paper's Proposition 1 shows its top-`r` eigenspace captures the largest expected squared gradient among all `r`-dimensional subspaces, and `lambda_j = E[(u_j^T grad H)^2]`. For RL the "objective" would be the (return of the) rollout from state `s` and noise `z`; ASNS itself has no RL, no state conditioning and no held-out reward (it computes one basis per task offline), so the adaptation to our setting is ours and must be labelled "ASNS-style".

### Hyperparameters (Table 4, same for all tasks)
Laplace kernel, bandwidth `ell = 20`, ridge `lambda = 1e-3` (equivalently `lambda_stat = 1e-7` with `lambda = n * lambda_stat`), samples `n = 10,000` (5,000 for MORL), AGOP iterations `T = 7` (4 for MORL), retained directions `D` with soft weights (100 for MORL), steering strength `gamma = 10`, soft exponent `alpha = 0.3`, 256 weights x 2 draws, 1,000 Euler steps, 5 seeds (0-4). Sensitivity grids: `n in {5000, 10000, 20000}`, `T in {4, 7, 11}`, `ell in {10, 20, 40}` (App. B.2.5). Proxy and flow architectures: Table 4 (flow: 4 residual blocks, width 512; proxy: 2 hidden layers of 2048).

### Using it as the second linear comparator
- Estimator input: `n` rollouts per source task from the frozen generator with `z ~ N(0, I)` and return as the scalar; output: the top-`k` eigenvectors of `C_11`, used as a **fixed** basis `U` (matching PSS's frozen basis and the PDF's `M`). For a state-conditioned version, include `s` in the RFM input. Report the eigenspectrum and the principal angles between the AGOP basis, PSS's response basis and the PDF's `M` basis.
- Cost: RFM fitting is `O(n^2 D)` memory for the kernel matrix; at `n = 10,000`, `D = 28` it is cheap.

---

## 6. Additions to the DSRL section (second pass)

- Offline (App. C.2, Tables 6-7): flow policy from FQL (Park et al.) trained 1M steps; DSRL uses **10 critics** (mean aggregation), hidden 512, 4 actor/critic layers, GELU, lr 3e-4, batch 256, tau 0.005, 10 flow steps, no clipped double Q; per-task `b_W` (0.5 to 1.25 in the rows I saw) and discount; baselines' numbers copied from FQL.
- Online ablations (Sec. 5.6, App. A), all on Robomimic Can with 5 seeds: DSRL-NA needs about half the samples of DSRL-SAC on Square (Fig. 10); policy width 128 to 2048, data quality (Better / Okay / Worse splits), training epochs 3000/6000/9000, and denoising steps 5 to 100 have little effect, so steering is robust to the base policy (Fig. 11-15).
- Real robot (Sec. 5.4): single-task pick-and-place, base policy 2/10, RLPD 0/10, RLPD+interventions 0/10, DSRL 9/10 (Table 2); DSRL-SAC with a replay buffer initialised from 10 (single-task) or 20 (multi-task) base rollouts; one training run per condition as far as the text says.
- Offline-to-online (Sec. 5.3, Fig. 5): adding the demonstration data speeds DSRL by about 2x; RLPD and Cal-QL fail to learn on Can and Square.
- Sec. 5.5 (pi0) and C.3-C.5 (real-robot hyperparameters) were not read in this pass.

---

## 7. DPPO sampling check (done in the second pass)

`DiffusionEval` (`model/diffusion/diffusion_eval.py`) is present in the original DPPO repository, the DSRL fork and the LARBRID copy, and subclasses `DiffusionModel` (`diffusion.py`). Our parity tests run it from the first two. `DiffusionModel.forward` (diffusion.py lines 267-315) draws the initial `x = torch.randn(...)` with no clipping (line 285), or takes `cond["noise_action"]` when `controllable_noise` is true (line 287); `randn_clip_value` (default 10 in the class, 3 in the configs) is applied only to the per-step noise `torch.randn_like(x).clamp_` at lines 312-313, which is scaled by a zero std under DDIM. So the native initial noise is an unclipped `N(0, I)`, and a steered `noise_action` enters unchanged.
